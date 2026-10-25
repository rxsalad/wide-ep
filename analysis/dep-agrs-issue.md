# DEP 的 allgather_reducescatter：无效通信与无效计算换来了什么

围绕 `strategy3.md`（DEP：DP16 + EP16）第 7 节一层 MoE 的计算流程，回答三个问题：AgRs（`allgather_reducescatter`）后端到底浪费了多少通信和计算；这些浪费换来了什么好处；它在算法和工程上简化了什么。侧重点是"代价 ↔ 换来的东西"的对照，不是完整重述 DEP 方案（完整记录见 `strategy3.md`）。

- 写作日期：2026-10-19。全部内容来自已有文档的源码核对结论与算术估算，没有新的实测。
- 标注约定：**源码核对**＝引自 `strategy3.md`（第 5、7 节）与 `vllm-dp8-ep-single-node.md`（第 5 节）已核对的 vLLM 0.31.0 源码结论；**实测**＝上述文档的集群实测数字；**估算**＝均匀路由假设下的算术（本集群未实测）；**推断**＝由机制得出。

## 1. 摘要

| 问题 | 结论 |
|---|---|
| 浪费的通信 | 每卡约 **60%** 的接收量与本卡专家无关；系统整体冗余约 **2.5 倍**；陪跑 rank 的 MoE 通信 **100%** 无效（均为估算，第 3 节） |
| 浪费的计算 | **有限**：专家 GEMM 只按实际命中执行（不浪费）、gate 每 token 只算 1 次（不重复）；浪费的只有 top-k 选择（16 遍，FLOPs 零头）和 permute 簿记（第 4 节） |
| 换来的核心好处 | **通信与路由结果解耦**：通信的形状（谁收发多少）只由各 rank 的 token 数决定，与 top-8 结果完全无关（第 5.1 节） |
| 算法简化 | 不需要先算路由再通信、不需要按目标 rank 重排 token、路由信息不跨通信边界、combine 是无脑求和（第 5.2 节） |
| 工程简化 | 只依赖标准 NCCL；与 TEP 共用同一个 MoE kernel。本集群上 DeepEP 因缺 sm_103 内核不可用，AgRs 是当前唯一能跑的 DEP 数据面（第 5.5 节） |
| 适用边界 | 单节点：冗余仅 ~1.5 倍（DP8）且走 NVLink，划算甚至优选；跨节点：~2.5 倍冗余走稀缺 RoCE 且随 rank 数放大，应换 token 级 all-to-all（DeepEP），但本集群当前不可用（第 6 节） |
| 总括 | 用**通信效率**（加一点计算零头）换**算法与工程简易性**；解耦改变的是依赖方向，不只是省事（第 8 节） |

## 2. 基线：AgRs 下一层 MoE 做了什么

### 2.1 位置与输入：MoE 层入口的初始状态

一层 MoE 的输入是本 rank 的 Attention 输出。DP 下 Attention 各算各的，从上一步的 `reduce_scatterv` 结束到本层 MoE 开始之间，rank 之间**零通信**（`strategy3.md` 第 2 节）。每步每 rank 的 token 数 N_r 由各自的调度器独立决定：decode 时约等于该 rank 正在跑的请求数；prefill 大块受 `max_num_batched_tokens=16384` 切块（各 rank 各切各的）；没有请求的 rank 是 dummy batch 的名义 1 个 token（`uniform_decode_query_len` 缺省值）。所以在每层 MoE 入口，16 个 rank 的 token 数互不相同——这是后面 `sizes` 变长通信的来源。

DeepSeek-V3 的相关配置（`config.json`，实测核对）：61 层，前 3 层稠密 FFN（DP 下每 rank 完整副本、**无通信**），后 58 层 MoE；256 个路由专家按 `linear` 放置均分到 16 个 EP rank（EP rank = DP rank），rank r 持有全局专家 `[16r, 16r+16)`；每 token 选 8 个专家（分组选路：8 组选 4 组，sigmoid 打分，`routed_scaling_factor=2.5`）；每层另有 1 个共享专家，不参与 EP。

组件与后端（日志，实测）：MoE 准备/收尾组件是 `MoEPrepareAndFinalizeNaiveDPEPMonolithic`（TEP 用 `NoDPEPMonolithic`）；all2all 管理器 `AgRsAll2AllManager`；MoE 计算后端 `FLASHINFER_TRTLLM Fp8`；通信走 pynccl 封装的 NCCL。

### 2.2 流程总览（源码核对，`strategy3.md` 第 7 节）

```
每个 DP rank 手里只有自己的 N_r 个 token（Attention 本地已完成，无通信）
 ① gate：各 rank 对自己的 token 算 router_logits（7168→256）        ← 计算，每 token 1 次，无通信
 ② all_gatherv(hidden_states, router_logits, 量化 scale)             ← NCCL，通信 1（DP 组 16 rank）
    → 每个 rank 拿到全组 ΣN = N_0+…+N_15 个 token 的完整副本
 ③ kernel 内对全量 ΣN 个 token 做 top-k，只执行
    全局专家号 ∈ [16·r, 16·r+16) 的 (token, expert) 对               ← 计算，无通信
 ④ reduce_scatterv：16 份部分和求和，每 rank 切回自己的 N_r 个       ← NCCL，通信 2（DP 组 16 rank）
 ⑤ 共享专家在本地对自己的 token 计算，并入结果                        ← 计算，无通信
```

每层固定 **2 次**变长集合通信，与专家数、top-k 结果无关；通信形状只由 `sizes`（各 rank 本步 token 数）决定。

### 2.3 逐步细节

**① gate：本地、每 token 只算一次**

- 调用：`DeepseekV2MoE.forward` → `FusedMoE`（构造时传入 `GateLinear`）→ `gate(hidden_states)`，7168→256 的线性层，对本 rank 的 N_r 个 token 各算一遍打分向量。
- DeepSeek-V3 的 gate 带 `e_score_correction_bias`（`noaux_tc` 路由）；注意这一步**只产出 256 维 logits，不做选择**——分组 top-k 在 kernel 内（③）做。所以"gate 矩阵乘"与"选路"是两件事，冗余程度完全不同（第 4 节）。
- 无通信。算完后本 rank 的每个 token 有了完整打分，但还没决定选谁、也不需要告诉任何人。

**② dispatch：一次变长 all_gatherv**

- 调用链：`NaiveDPEPMonolithic.prepare()` → `_quantize_and_setup_dispatch()` → `get_ep_group().dispatch_router_logits(a1q, router_logits, …)` → `AgRsAll2AllManager.dispatch_router_logits` → `dist_group.all_gatherv(hidden_states, dim=0, sizes=sizes)`。
- **通信组是 DP 组**（16 rank），不是单独的 EP 组：`_get_comm_group` 在非 sequence-parallel、DP world size > 1、无 prefill context parallel 时取 DP 组（源码核对）。
- **DP 组与 EP 组是同一批 16 个进程**（TP=1 时 EP = TP × DP = 16，`ep_rank = dp_rank`，进程名 `Worker_DPn_EPn`）。所以"每个 EP rank 收到所有 DP rank 提供的 token"与"每个 rank 收到全量 ΣN"是同一句话：提供 token 的划分与持有专家的划分覆盖**同一批卡**，这是纯 gather/scatter 能实现 DEP 的前提。TP>1 时（如 TP2×DP8，EP 仍为 16）两组不再重合，token 的收集方式随之改变（`use_sequence_parallel_moe` 涉及的范围，未测；`strategy3.md` 第 3 节）。
- **变长语义**：`sizes` 来自 `get_chunk_sizes_across_dp_rank()`（各 rank 本步 token 数），接口断言 `sizes[本 rank] == hidden_states.shape[0]`。通信接口本身不补齐。但启用 cudagraph/ubatch 时，每步的 DP 元数据同步（4×16 int32、CPU Gloo、走 eth0）会先把各 rank 的 token 数补齐到全组最大（`strategy3.md` 5.2/5.6），所以实际 `sizes` 常常相等——这是**调度层的补齐**，不是通信接口的。
- **载荷三样**：hidden_states + 量化 scale + router_logits，沿 token 维按 rank 0→15 顺序拼成 ΣN。每 token 的量大头是 hidden：7168 维，FP8 为 7168 B、bf16 为 14,336 B——**gather 时是哪种取决于 `defer_input_quant`**（FlashInfer 类单 kernel 后端可把量化推迟到 kernel 内，则 gather 的是 bf16），本配置取值未核对（估算：logits 256 维再加几百字节到 1 KB，占比很小）。
- 传输：pynccl（NCCL）；同一节点内的 8 段走 NVLink，跨节点 8 段走 RoCE（`NCCL_IB_GID_INDEX=3` 那条路径）；eth0 上没有这类数据。

**③ kernel：top-k 在这里，专家 GEMM 按命中过滤**

- gather 后每个 rank 有全量 ΣN 个 token。runner 把 router_logits 原样交给 `flashinfer.fused_moe.trtllm_fp8_block_scale_moe`，参数 `local_expert_offset = ep_rank × 16`、`local_num_experts = 16`——**与 TEP（策略一）的 kernel 调用完全相同**（`trtllm_fp8_moe.py`），这是第 5.3 节"kernel 共用"的具体形式。
- kernel 对 ΣN 个 token 各做一遍分组 top-8（16 个 rank 各做一遍，16 份重复，FLOPs 零头，第 4 节），然后**只执行**选中的专家落在 `[16·r, 16·r+16)` 内的 (token, expert) 对；没命中本卡专家的 token 输出 0。
- 无通信。top-k 的结果既不用发回去、也不用广播：每个 rank 刚拿到全量 logits，自己就能算出与别人相同的路由。

**④ combine：一次 reduce_scatterv，兼做求和与切回**

- 调用链：`finalize()` → `get_ep_group().combine(...)` → `AgRsAll2AllManager.combine` → `dist_group.reduce_scatterv(hidden_states, dim=0, sizes=sizes)`。
- 语义上一次完成两件事：把 16 份部分输出**逐 token 求和**（非零项恰好来自命中该 rank 专家的计算），并按 `sizes` **切回**——每个 rank 拿回且只拿回自己的 N_r 个 token 的最终 MoE 输出。
- 求和正好就是 MoE 的数学语义：一个 token 的 MoE 输出 = 它选中的至多 8 个专家的加权和，这些专家分散在不同 rank、各算出部分和，reduce 把它们加起来。**combine 不需要任何路由信息**——这是第 5.2 节"无脑求和"的机制基础。
- 尾巴：`output_is_reduced()` 返回 `False`，runner 的 `_maybe_reduce_final_output` 仍会调 `tensor_model_parallel_all_reduce`（`tp_size>1 或 ep_size>1` 成立），但 TP 组大小为 1，应当是空操作（推断，未核对 world_size=1 的短路）。

**⑤ 共享专家：完全本地**

- 每 rank 用自己的完整副本（TP=1）对自己的 N_r 个 token 计算；`_maybe_combine` 里其输出单独保存、**不经 reduce-scatter**，本地并入结果（源码核对）。它不经过路由、每个 token 都要过它，所以没有跨 rank 依赖，是全流程里最"无脑"的一步。

### 2.4 合计：一个 decode 步的通信账

| 项 | 数量 | 说明 |
|---|---|---|
| MoE 层集合通信 | 58 层 × 2 = **116 次**（NCCL，GPU 数据面） | 全部走 DP 组；跨节点部分走 RoCE |
| Attention + 前 3 层稠密 FFN | **0 次** | 全本地 |
| DP 元数据同步 | 每步 1 次（4×16 int32） | CPU Gloo，走 eth0，不在 GPU 数据面 |
| 全量副本的存在窗口 | 仅每层 MoE 的 ②→④ 之间 | ④ 一做完每 rank 手里又只剩自己的 N_r 个 token，进入下一层 Attention |

所有 16 个 rank 以**相同序列**执行这两次集合通信（SPMD）——这就是没有请求的 rank 必须用 dummy batch 凑数的原因（`dummy-batch-why.md` 第 2 节）。

## 3. 代价之一：无效通信（估算）

### 3.1 判定式与每卡视角：约 60% 的接收量无用

逐 token 的判定：**一个 token 与 rank r 有关 ⟺ 它的 top-8 与 [16r, 16r+16) 有交集**。均匀路由下（top-8 / 256，每卡 16 个专家），一个 token 与某张卡有交集的概率：

P ≈ 1 − (240/256)⁸ ≈ **40%**

即每张卡收到全量 ΣN 个 token，只有约 40% 与本卡专家有计算关系，**约 60% 是路过**（本卡对它们输出 0）。

换到 token 的方向看同一件事：一个 token 的 top-8 与约 40% 的 rank 有交集（期望落在 ~6.45 张卡上，见 3.2）——"每卡 60% 无用"与"每个 token 被多送给约 60% 的卡"是**同一判定的两个方向**，不是两笔浪费。

### 3.2 系统视角：冗余约 2.5 倍，不是 16 倍

关键修正：每个 token 确实需要被送到多张卡——它的 8 个专家均匀路由下期望落在 16×(1−(15/16)⁸) ≈ **6.45 张**不同的卡上，这些卡都需要它的 hidden_states。

- AgRs：送到全部 16 张卡 → 冗余 16 / 6.45 ≈ **2.5 倍**（DP8 单节点时为 8 / 5.25 ≈ 1.5 倍，见 6.2）；
- 等价的 per-rank 口径：AgRs 每卡入站 = ΣN；token 级 all-to-all（DeepEP 风格）每卡入站 ≈ 0.4×ΣN。比值同为 ~2.5。
- `reduce_scatterv` 同理：每 rank 的部分输出对约 60% 的 token 是零，仍要参与归约传递——浪费在 dispatch / combine 两侧**成对出现**，每层 MoE 进出各冗余一次。

### 3.3 结构性代价：接收量随 rank 数线性增长

每 rank 的接收量 = **全组总量 ΣN**（不是自己那份）。DP 扩到 32 时，每 rank 接收 32× 自己的 token 量，即使自己负载不变。这是 AgRs 不能大规模横向扩展的根因（`vllm-dp8-ep-single-node.md` 5.4：通信量随 rank 数增长）。

### 3.4 陪跑 rank：100% 无效

没有请求的 rank（dummy batch）同样参与全量 gather/scatter——对它来说 MoE 通信全部无效（`dummy-batch-why.md` 3.1：后端决定陪跑的代价）。路由倾斜也不减少广播量：广播永远全量，与 top-k 结果无关。

## 4. 代价之二：无效计算（有限）

分项看（源码核对 + 估算）：

| 计算项 | 冗余程度 | 说明 |
|---|---|---|
| gate 矩阵乘（7168→256） | **不冗余**：每 token 1 次 | home rank 在 gather 前算好，logits 随 token 一起广播 |
| top-k 选择 | **16 遍**，FLOPs 零头 | kernel 内对全量 ΣN token 的 logits 各选一遍 top-8；是对 256 维打分的排序/扫描，量级约 1.84M MAC/token，对比专家计算 352M MAC/token ≈ 0.5%，再乘 16 |
| permute / sort 簿记 | 每卡对全量 token 做 | 内存带宽开销，非矩阵乘；占比未测 |
| **专家 GEMM** | **不浪费** | 只执行命中本卡专家的 (token, expert) 对，FLOPs 与实际命中严格成正比；路过的 60% token 不做矩阵乘 |
| Attention / 共享专家 | 不浪费 | 只算自己的 N_r 个 token |

对照：**TEP（策略一）的 gate 才是真 16 倍冗余**（输入本来就是全量复制，每卡都对整批 token 算 gate），量级也仅约专家 FLOPs 的 8%。DEP 下 gate 只有 1 次。

**陪跑 rank 在 MoE 层做的是真活**：gather 之后命中它那 16 个专家的 token 必须由它算专家 GEMM——这是必要计算，不是浪费。dummy 的"空"只覆盖 Attention（1 个假 token）和采样（`strategy3.md` 5.6）。

**小结**：这套设计把浪费尽量留在通信侧，计算侧过滤得很干净——token 广播给所有人，但矩阵乘只按命中执行；路由算一遍，选择算十六遍（零头）。GPU 利用率 90%+ 不能当作有效计算的证据：单请求时 top-8 只落在约 6–8 张卡上，其余卡连专家 GEMM 都没有，高利用率来自 kernel 启动和集合通信对 GPU 的占用（推断）。

## 5. 这些浪费换来了什么

### 5.1 核心：通信与路由结果解耦

AgRs 下，**每层 MoE 通信的形状在 top-k 计算之前就完全确定**——它只依赖 `sizes`（各 rank 本步的 token 数），与 8/256 选了谁毫无关系。带来的直接后果：

- **不需要"先算路由、再决定发往哪里"**：token 连同 logits 一起广播，选路发生在收到之后、kernel 内部（docstring："the MoE kernel runs the router internally"，源码核对）。路由计算不在通信的依赖链上。
- **通信量静态可预测**：调度器做完 DP 元数据同步（`strategy3.md` 5.2）就知道每层要收发多少，与路由倾斜无关，方便预算带宽和做 cudagraph 的形状固定（配合 DP padding 把各 rank 补齐到同一最大 token 数）。
- token 级 all-to-all（DeepEP 风格）正相反：**必须先算完 top-k 才知道通信的形状**，路由计算进入关键路径，通信量随实际路由变化。

### 5.2 算法简化：DeepEP 需要而 AgRs 不需要的簿记

对照两类后端在一层 MoE 里各自要做的事（DeepEP 侧为机制推断，未读其源码）：

| 步骤 | AgRs | token 级 all-to-all |
|---|---|---|
| 路由计算时机 | 通信之后（kernel 内） | 通信之前（必须先知道目的地） |
| 发送前按目标 rank/expert 重排 token（permute 到连续布局） | 不需要（整段拼接广播） | 需要 |
| 每对 rank 的变长消息组织（发送头表、接收布局记录） | 不需要（一次变长集合通信） | 需要 |
| 路由信息跨通信边界 | 不需要（logits 广播一次，之后全在本地） | topk_ids/权重要随 token 走，combine 还要用 |
| combine | 无脑求和：部分和非零即有效，`reduce_scatterv` 直接加 | 要按原路由反排：每个 token 的部分结果按权重发回 home rank，需要再次使用路由表 |
| 每 rank 执行的操作序列 | 固定（SPMD，两次集合通信） | 依赖路由结果，但调用序列本身也固定 |

一句话：**AgRs 把"路由"完全关在单卡内部**（gather 后本地 kernel 里算 top-8、执行本地专家），通信层只需要"把大家的东西拼到一起、算完再摊回去"这两个与语义无关的动作。all-to-all 后端则要把路由结果物化成通信计划。

### 5.3 kernel 与 TEP 共用

DEP 的 `NaiveDPEPMonolithic` 与 TEP（策略一）的 `NoDPEPMonolithic` 调用的是**同一个** FlashInfer TRTLLM kernel（参数同样是 `local_expert_offset` + `local_num_experts`，源码核对；`strategy2.md` 第 2 节也确认策略二与策略一同路径）。差别只在前后处理：TEP 是"什么都不做 + TP all-reduce"，DEP 是"all_gatherv + reduce_scatterv"。一份 kernel 服务三种并行形态，实现面被显著收窄。

### 5.4 通信侧对路由倾斜免疫

热门专家不会造成点对点热点：广播是均匀的，每个 rank 收到的都是全量。计算侧的倾斜仍在（热点卡算得多，可由 EPLB 缓解），但通信侧不叠加、也没有 per-pair 拥塞问题。

### 5.5 工程简化：只依赖标准 NCCL

- AgRs 的数据面 = 2 个 NCCL 变长集合通信，NVLink / IB / RoCE 都由 NCCL 适配，单依赖。
- token 级 all-to-all 需要 DeepEP + NVSHMEM（自有环境变量、缓冲区注册、单边语义），故障面大：本集群实测 NVSHMEM 要单独设 `NVSHMEM_IB_GID_INDEX=3`（与 NCCL 互不影响）；**DeepEP 在 B300（sm_103）上因镜像缺内核直接不可用**（`vllm-dp16-ep-two-node.md` 6.3，需重新编译）。所以在本集群上，AgRs 是 DEP 目前唯一能跑的数据面。
- 集合通信是大消息、连续布局，NCCL 环形算法能把带宽跑满；all-to-all 是大量小消息、每对 rank 的量都不同，跨 RoCE 容易陷入小消息延迟（推断）。

## 6. 适用边界：单节点划算，多节点不划算

### 6.1 带宽量级差（实测，`strategy1.md` 9.1）

| | 带宽 | 冗余的代价 |
|---|---|---|
| 节点内 NVLink | 每卡约 956 GB/s（18 链路 × 53.125） | 近免费 |
| 跨节点 RoCE | 每节点每方向合计 400 GB/s（8×400G 网卡） | 走稀缺带宽，且每 rank 接收=全组 ΣN，随 rank 数线性放大 |

### 6.2 单节点：AgRs 是合理甚至优选的选择

- **冗余本身就小一截（估算）**：DP8 + EP8 时每卡 32 个专家，top-8 期望落在 8×(1−(7/8)⁸) ≈ **5.25** 张卡上，广播 8 张 → 冗余仅约 **1.5 倍**（DP16 是 ~2.5 倍，见 3.2）。浪费随 rank 数增长，单节点 rank 数天然少。
- **浪费落在近免费的带宽上**（6.1 的表）：冗余部分走节点内 NVLink。
- **实测佐证（粗测，同一镜像 0.19.2rc1、同一脚本、V3-0324，仅看方向）**：单节点 DP8+EP8 在 512 并发 8070 tok/s，双节点 DP16+EP16 在 512 并发 8203 tok/s——**GPU 翻倍吞吐几乎没涨**（`vllm-dp16-ep-two-node.md` 5.3 自己的观察）。说明 AgRs 在单节点那份开销付得起，跨节点多付的通信把第二个节点的收益吃掉了。
- **要分清的**：单节点 DEP 仍有代价——dummy batch 陪跑、利用率失真、最慢 rank 定步调、热点专家（计算侧）——但这些是 **DEP 本身的代价，换后端省不掉**（`dummy-batch-why.md`）；AgRs 在单节点要付的只有 ~1.5 倍通信冗余，NVLink 把它摊平了。

所以既有结论"实现简单、适合单节点"（`vllm-dp8-ep-single-node.md` 5.4）不是让步，而是带宽富余时正确的取舍。

### 6.3 多节点：什么时候必须换、换什么

**多节点的两种驱动**：

- **放不下**：权重超过单节点显存才是硬需求（例：Kimi-K2 1T / 16×H800，`recipe.md` 第 5 节）。DeepSeek-V3 FP8（805 GB）单节点 8×B300（约 2.1 TB）放得下——本集群上跨节点不是为了"放得下"（`strategy1.md` 9.1）。
- **扩吞吐 / KV 容量**：更常见的驱动；此时多节点是选择题，不是必答题。

**DeepEP 的位置：恰好补在 AgRs 跨节点最亏的那一块。** 把全量广播换成按路由定向分发（token 只发给被选中专家所在的 ~6.45 张卡），跨节点每 rank 入站从 ~0.5ΣN 降到 ~0.2ΣN，约省 **2.5 倍**（估算）；EP 组越大，AgRs 越亏、定向分发的优势越大——这是大规模 EP 部署的通用做法（`strategy1.md` 9.9）。两种模式（`expert-parallel.md` 第 3 节）：

| 模式 | 面向 | 布局与依赖 |
|---|---|---|
| `deepep_high_throughput` | 多节点 prefill | 连续布局 + grouped GEMM（DeepGEMM） |
| `deepep_low_latency` | 多节点 decode | masked 布局、NVSHMEM、支持 CUDA graph |

**"计算性能"是间接的**：DeepEP 是通信库（建在 NVSHMEM 上），对计算的改善来自三件间接的事：① 布局适配 kernel——连续布局配 DeepGEMM 的 grouped GEMM，prefill 的专家矩阵乘高效；② 通信量变小后计算/通信重叠变得可行（`--enable-dbo`）；③ low-latency 的 masked 布局 + CUDA graph 保住 decode 步进延迟。专家 GEMM 本身在哪都一样，省不出新的 FLOPs。

**三个边界，免得高估它**：

1. **只对 DEP 形态关键**：recipe 的其他多节点策略不需要它——TP+PP（策略二）跨节点只有阶段间点对点，TEP（策略一）是 all-reduce。DeepEP 是 **DEP（DP Attention + EP）跨节点**的那块拼图，而 DEP 是页面标注的最高吞吐路径。
2. **不解决陪跑**：换 DeepEP 仍要 dummy batch（`dummy-batch-why.md` 3.1）——省的是通信量，不改变"专家在别的 rank 上要替你算"的计算依赖。
3. **本集群当前不可用**：镜像里 DeepEP 只有 `sm_100a` / `sm_90a` cubin、无 PTX，B300 是 sm_103，第一次 MoE 前向即报 `named symbol not found`，需重编译或换镜像（`vllm-dp16-ep-two-node.md` 6.3）。所以"理论上该用"与"现在能用"之间还差一次编译——目前多节点 DEP 只能带着 AgRs 的跨节点代价跑。

## 7. 两个常见误解（讨论中实际出现过）

1. **"gate 被算了 16 遍"——DEP 下不是。** logits 在 home rank 算一次后随 token 广播，被重复 16 遍的只是 top-k 选择（零头）。真正 16 遍算 gate 的是 TEP（输入本已复制）。
2. **"陪跑 rank 全程空转"——不准确。** dummy 的空只在 Attention（1 个假 token）和采样；MoE 层 gather 后它执行的是真实且必要的专家计算。反过来说，单请求时 90%+ 的 GPU 利用率里，多数卡的有效 FLOPs 接近零——利用率指标衡量的是 kernel 占用，不是有用计算。

## 8. 总括：这笔交易的准确表述

> AgRs 用**通信的效率**（每卡约 60% 无效接收、系统约 2.5 倍冗余，外加计算上的一点零头），换取**算法与工程的简易性**：通信与路由解耦、免掉全部路由簿记、只依赖标准 NCCL、kernel 与 TEP 共用。

三个精度要点：

1. **付出的是通信效率，计算效率基本没付**。设计取向明确：把浪费留在带宽侧、把计算侧过滤干净（专家 GEMM 按命中执行、gate 每 token 1 次），重复的只有 top-k 选择与 permute 簿记（第 4 节）。所以不表述成"用计算和通信的效率换取简易性"——计算侧的代价被刻意做小了。
2. **解耦改变的是依赖方向，不只是省事**。token 级 all-to-all 里路由计算在通信的关键路径上（先算 top-k 才知道发给谁）；AgRs 里通信先走、选路在 kernel 内事后完成。由此得到"通信量与路由结果、倾斜都无关"的**可预测性**，这是比"实现简单"更值钱的性质（第 5.1 节）。
3. **交易成立有前提**（第 6 节）：单节点 NVLink（每卡约 956 GB/s）带宽近免费，稳赚；跨节点 RoCE（每节点每方向 400 GB/s）下冗余走稀缺带宽且随 rank 数放大，转亏。本集群跨节点本应换 DeepEP 类后端，但 DeepEP 编不出 sm_103（`vllm-dp16-ep-two-node.md` 6.3），目前只能接受 AgRs 的跨节点代价，或在单节点内用满 DP8+EP8。

## 9. 未验证项

- 第 3、6 节的比例（DP16 的 40% 命中、6.45 张卡、2.5 倍冗余；DP8 的 5.25 张卡、1.5 倍冗余；DeepEP 的 ~0.2ΣN 入站）全部是均匀路由下的估算；真实路由倾斜。可用 `--enable-eplb` 的 `log_balancedness` 实测每专家 token 分布后重算。
- 6.2 的 DP8/DP16 吞吐对照（8070 vs 8203 tok/s）是粗测：单次、未预热、极短 prompt，仅取方向。
- top-k 16 遍与 permute 簿记的实际耗时占比没有测；"FLOPs 零头"的判断基于 MAC 数的算术，未含访存。
- gather 的数据类型（FP8 还是 bf16）取决于 `defer_input_quant`，未核对（`strategy3.md` 第 7 节）。
- 第 5.2 表中 DeepEP 侧的行为是机制推断，没有读 DeepEP 源码逐项核对。
- "单请求时 top-8 落在约 6–8 张卡"没有实测（可以从日志的专家命中统计验证，未做）。
- 本集群 DeepEP 重编译后 AgRs 与 DeepEP 的实际通信量对比，未做（DeepEP 当前不可用）。
