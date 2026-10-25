# DeepGEMM 调研

> 调研日期：2026-10-24。信息来源：DeepGEMM GitHub 官方仓库（main 分支 README、`docs/scaling-factor-format.md`、tags、提交历史）+ arXiv 竞品论文。**无官方论文**——README 的 citation 就是 GitHub 仓库本身（网上流传的 arXiv:2504.19410 是无关的数学论文）。姊妹篇：[deep_ep_v1_v2.md](deep_ep_v1_v2.md)、[gpu-comm-stack.md](gpu-comm-stack.md)。

## 1. 定位与演化

**2025-02**（DeepSeek 开源周）发布时定位很窄：FP8 GEMM + MoE grouped GEMM 的 Hopper 专用 kernel 库，卖点是"干净"（核心 kernel 极少，刻意作为学习 GPU kernel 优化的教材级代码）。**现在已扩展为统一的 tensor core kernel 库**：GEMM（FP8/FP4/BF16）、Mega MoE（通信+计算融合）、V3.2 lightning indexer 的 MQA 打分 kernel、HyperConnection。9.1k stars，最新 tag v2.1.1，另有 nv_dev 系列 NVIDIA 协作分支和 DeepGEMM-Ascend（2026-09）。

| 日期 | 里程碑 |
|---|---|
| 2025-04 | H800 上 **1550 TFLOPS** |
| 2025-05 | dense/MoE backward 权重梯度 kernel |
| 2025-07 | SM90+SM100 双支持，低 CPU 开销 JIT C++ 模块重构 |
| 2025-09 | V3.2 lightning indexer 的 weighted ReLU MQA 打分 kernel |
| 2026-04 | **Mega MoE**、FP8xFP4 GEMM、FP4 indexer、PDL |
| 2026-09 | Sparse Indexer、Mega Gate、Mega mHC、locality domain |

## 2. 解决什么问题：旧世界对照

一句话：**硬件有了 FP8 tensor core，但"细粒度缩放 + MoE 分组"这两个需求叠加后，通用 GEMM 库没有一个能跑得快**。三个具体痛点：

1. **细粒度 scaling 的 FP8 GEMM 无高性能实现**。tensor core 原生 FP8 乘加只支持 per-tensor scale（cuBLASLt 的 `scale_a/scale_b` 是标量）；而 DeepSeek-V3 配方是块级细粒度（激活 1×128 tile、权重 128×128 block）。块级缩放意味着累加过程每过一个 K 块边界就要对 FP32 部分和乘不同 scale——朴素实现会让 tensor core 停下来做缩放，吞吐掉一半。**为什么必须细粒度**：FP8 E4M3 动态范围只有 ±448，per-tensor 时一个 outlier 会把 scale 拉大、其余小值全部下溢；小块缩放则每块自适应。
2. **MoE grouped GEMM 形态特殊**：M 维又小又动态（decode 时每专家可能只有几行 token，且每 step 变化），但 N/K 固定（专家同形状）——通用库按大矩阵优化，此形状下利用率崩塌；且 decode 走 CUDA graph，CPU 不应知道每专家 token 数。
3. **CPU 开销**：通用库每次调用的 heuristic 选 kernel、逐组构建参数的开销，在 decode 每 step N 层的调用频率下吃掉延迟预算。

**旧世界的方案与问题**：

| 场景 | 之前的方案 | 存在的问题 |
|---|---|---|
| 训练 FP8 | ① BF16 硬扛；② TransformerEngine 的 per-tensor + delayed scaling（历史幅值猜 scale）| ① 显存/带宽/速度全翻倍；② per-tensor 遇 outlier 溢出或精度崩，delayed scaling 有一步滞后——支撑不了 V3 的精度配方 |
| 训练细粒度 FP8 | DeepSeek 内部自研 kernel（未开源） | 外界无法复现 V3 的 FP8 训练效率 |
| 推理 MoE | vLLM/SGLang 的 Triton fused_moe：token 按专家排序 + 权重沿 N 拼接 + grouped Triton GEMM | Triton 不及 CUTLASS 级手写 CUDA（新架构跟进慢）；早期无块级 FP8；小 M padding 浪费 |
| 通用 grouped GEMM | CUTLASS grouped GEMM | 为任意形状设计，不利用"专家同形状"；CPU 逐组构建参数开销大；静态形状假设与 decode 动态 M 冲突 |
| 推理 FP8 GEMM | cuBLASLt / TensorRT-LLM | 只支持 per-tensor scale |

**DeepGEMM 的逐点回应**：

| 旧问题 | DeepGEMM 的设计 |
|---|---|
| 块级缩放打断 tensor core | SF recipe + **SF 必须 2 的幂**（乘法退化为指数加/移位，缩放几乎免费）+ SM100 packed UE8M0 |
| 专家同形状没人利用 | **只分组 M 轴**的专用 grouped GEMM（N/K 编译期特化）|
| prefill/训练动态 M | contiguous 布局 + 段对齐 |
| decode + CUDA graph 动态 M | **masked 布局**：mask 在 GPU 上，CPU 全程不知道 token 分布 |
| backward | K-grouped 布局（沿 K 归约权重梯度）|
| CPU 开销 | 极少核心 kernel + DeepJIT 形状特化 + SF 预变换（零额外 launch）+ PDL |

**与 DeepEP 的配套**：旧世界 fused_moe 的"排序+拼接"前处理被拆掉——per-expert token 布局由 DeepEP 的通信 kernel 顺手完成（dispatch 按 expert 拼段），GEMM 只认这个布局：**通信库和计算库的 buffer 契约是配套设计的**，这就是两库同在开源周发布的原因（见 §4、[deep_ep_v1_v2.md](deep_ep_v1_v2.md) §3.5）。

## 3. 核心设计：细粒度 scaling factor（SF）

FP8 GEMM 的灵魂在 SF 格式（详见官方 `docs/scaling-factor-format.md`）：

- `recipe = (gran_m, gran_n, gran_k)` 描述 SF **存储**粒度（一个 SF 值覆盖多大的块，非计算粒度）；
- **SM90 要求 FP32 格式 SF，SM100 要求 packed UE8M0**（4 个指数 pack 进一个 `int32`）；`gran_k` 支持值：SM100 为 32/128，SM90 仅 128；
- **每个 SF 值必须是 2 的精确幂**——bit 级断言（尾数和符号为零），设备端直接 trap；量化 kernel 产出 SF 时传 `round_sf=True` 保证；
- 两条供给路径：**未变换**（每次 GEMM 多 launch 一个 transform kernel，适合调试）vs **预变换**（int32 packed UE8M0，生产用；权重变换一次永久缓存，激活直接在量化 kernel 里产出目标布局，零额外 launch）；
- 布局支持：SM90 仅 NT，SM100 全布局（NT/TN/NN/TT）；LHS 的 SF 需要 TMA 对齐的转置布局；
- 转置、FP8 cast 等不做——留给用户融合进前一个 kernel（库只专注 GEMM 本身）。

## 4. 三种 grouped GEMM 布局——精确对应 MoE 的三种场景

**只分组 M 轴（N/K 固定）**——因为 MoE 专家同形状：

| 布局 | 场景 | 机制 |
|---|---|---|
| **contiguous** | 训练 forward / prefill | 各专家的 token 拼接成单 tensor，段间对齐到 `get_mk_alignment_for_contiguous_layout()` |
| **masked** | decode + CUDA graph | CPU 不知道每专家收多少 token（图捕获时静态），传 mask tensor，kernel 只算有效部分。**README 明说：输入直接用 DeepEP 低延迟 kernel 的输出** |
| **K-grouped** | MoE 权重 backward | 沿 K 轴分组（M/N 固定） |

**与 DeepEP 的配套设计**：DeepEP dispatch "按 expert 拼段"的 buffer 布局就是 DeepGEMM 想要的输入布局——dispatch 写完即可喂 grouped GEMM，省一次重排（见 [deep_ep_v1_v2.md](deep_ep_v1_v2.md) §3.5）。

## 5. Mega MoE：通信-计算融合的极致形态（2026-04）

把 **EP dispatch + linear1 + linear2 + SwiGLU + EP combine 融合进单个 mega-kernel**，NVLink 通信与 tensor core 计算重叠：

- 需要多进程 + 对称内存 buffer（`get_symm_buffer_for_mega_moe`，PyTorch ≥ 2.9）；
- 权重先 `transform_weights_for_mega_moe` 变换布局（FP4/FP8 + UE8M0），可选 `localize` 进 locality domain；
- `fp8_fp4_mega_moe(y, l1, l2, buffer)` 一个调用完成整个 MoE 层。

这是把 DeepEP 的 dispatch/combine **内嵌进 GEMM kernel**——比"通信 kernel 与计算 kernel 用 stream 重叠"更进一步，tile 级融合。方向上与 mKernel 论文（arXiv:2609.13585）思想相同，但 DeepGEMM 是产品化的。若成熟，DeepEP 单独 dispatch/combine kernel 的开销（我们 dep16 profile 里约 28.4 ms/step）会被吸收进 GEMM。

## 6. DeepJIT：DeepSeek 开源体系的公共地基

全部 kernel 运行时 DeepJIT 编译，**与 DeepEP V2 共享同一套基础设施**：`DG_JIT_*` 未设时回退全局 `DJ_JIT_*`，缓存同在 `$HOME/.dj`。体系收敛为：

```
DeepJIT（编译层）+ NCCL Gin（通信层）+ DeepEP（EP 通信）+ DeepGEMM（计算）
     └────────────── 上层：vLLM / SGLang / InferEngine ──────────────┘
```

## 7. 竞品动态（DeepGEMM 已是学术 baseline）

- **SonicMoE**（Stoica/Tri Dao 组，arXiv:2512.14080）：IO 与 tile 感知优化 + "token rounding"减少 grouped GEMM padding 浪费；Hopper 上比 ScatterMoE 快 1.86x，Blackwell 上 forward/backward 比 DeepGEMM 快 25%/15%；
- **RaMP**（arXiv:2604.26039）：routing-aware 的 kernel 配置选择（按运行时专家负载直方图，四参数 wave cost model），vLLM serving 比 DeepGEMM 快 1.41x。

两篇共同指向 grouped GEMM 的公认可改进点：**padding 浪费**与**配置选择**。

## 8. 与本集群/工作的关联

1. **SM103 支持需要验证**：官方 README 写 "SM90 or SM100"，本集群 B300 是 sm_103。DeepJIT 运行时按实际 GPU 编译，理论上可行，但官方支持列表未写——vLLM 里 `--moe-backend deep_gemm` 那条路值得单独冒烟（目前默认走 flashinfer_trtllm）。
2. **masked layout ↔ DeepEP 联动**：若换 deep_gemm 后端，DeepEP 低延迟输出直接喂 GEMM，省一次重排——可能改善 dep16 中 DeepEP vs AgRs 的差距。
3. **Mega MoE 与 vLLM**：目前是裸 API（多进程 + 对称内存），vLLM 未集成。

## 9. 修正的二手资料错误（spheron 那篇）

- ❌ "DeepGEMM JIT-compiles **Triton** kernels" → 实际是 CUDA（借鉴 CUTLASS/CuTe 概念但不用其模板），DeepJIT 编译；
- ❌ "per-tensor or per-row scaling" → 实际是**细粒度块级** recipe（如 1×128 / 128×128），且 SF 必须 2 的幂。

## 10. 链接

- DeepGEMM 仓库: <https://github.com/deepseek-ai/DeepGEMM>
- SF 格式规范（设计文档）: <https://github.com/deepseek-ai/DeepGEMM/blob/main/docs/scaling-factor-format.md>
- DeepGEMM-Ascend: <https://github.com/deepseek-ai/DeepGEMM-Ascend>
- DeepJIT: <https://github.com/deepseek-ai/DeepJIT>
- SonicMoE 论文: <https://arxiv.org/abs/2512.14080>
- RaMP 论文: <https://arxiv.org/abs/2604.26039>
- mKernel 论文（Mega MoE 同思想的学术版）: <https://arxiv.org/abs/2609.13585>
