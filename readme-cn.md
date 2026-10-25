# Wide EP:DeepSeek-V3 在 B300 集群上的分布式推理实验

围绕一条主线展开的实验仓库:**MLA + MoE 大模型(DeepSeek-V3 FP8)在这套 B300 集群上,Attention 与 MoE 各该怎么并行?EP 做大(Wide EP)什么时候才划算?**

- 环境:4 个 B300×8 GPU 节点(每卡 267.69 GiB,节点内 NV18 全互联,节点间 8×400G RoCE,**无跨节点 NVLink**),K8s 部署,vLLM(0.19.2rc1 → 0.31.0 → 0.32.0)。
- 方法:概念梳理 → 部署与机制实测(进程 / 通信 / 显存 / 源码核对)→ 严格 benchmark(单请求 → 并发扫描 → 饱和 → 开环 SLO)→ 机理分析。所有文档统一标注 **实测 / 源码核对 / 估算 / 推断**。

## 核心结论速览

### 1. 概念层:为什么是 Attention DP + MoE EP(`concepts/`)

- MLA 把 KV 压缩成所有 head 共享的 latent(576 元素 vs MHA 40960),但**KV 无法按 head 切**——TP 下只能复制或跨卡通信;而 Attention 只占 DeepSeek-V3 总参数 ~1.7%,复制得起 → **DP Attention**(KV 留本地、零通信)。
- MoE 参数占 97.4%,必须切分 → **EP**(整专家放卡,All-to-All 进出)。两者组合即 **DEP**;命名约定:TP / DTP(DEP= DPA+TP)/ DEP(DPA+EP)/ TEP(TP+EP)。

### 2. 稠密模型 DP:rank 之间完全独立(`vllm-data-parallel/`)

Qwen3-8B 单节点 DP4×TP2、双节点 DP4×TP1 实测:稠密模型 DP rank 无集合通信,等价于多实例 + 统一入口;APIServer 按队列长度选 rank,DPCoordinator 只发统计不在请求路径上。**这套机制真正有用的场景是 MoE 的 DP+EP**(为此做预演)。

### 3. 三种多节点策略实测(`vllm-expert-parallel/`)

来自 recipes.vllm.ai 的方案,2 节点 16 卡各部署一个实例(功能/行为实测,未做性能):

| | 策略一 TEP(TP16+EP16) | 策略二 TP8×PP2 | 策略三 DEP(DP16+EP16) |
|---|---|---|---|
| EngineCore | 1 | 1 | 16(每 rank 一个) |
| 每卡权重 | 40.47 GiB | 38.7 / 41.2 GiB | 58.02 GiB |
| KV 容量(实例) | 2.96M(16 份拷贝) | 6.00M(≈TP16 的 2 倍) | 31.4M(各存各的,10.6×) |
| 跨节点通信 | 每层 2 次 TP16 all-reduce | 仅阶段间点对点(32 RDMA write/步) | 每 MoE 层 AG+RS(116 次/步) |
| 需 `--disable-custom-all-reduce` | **需要**(否则卡死 MNNVL rendezvous) | 不需要 | 不需要 |

关键机制结论:**dummy batch 陪跑**——EP 组内每层集合通信要求全员同步,1 个请求会让两个节点 16 张卡利用率全部 90%+;与 all2all 后端无关,拆小 EP 组、提高并发或 EPLB 才能缓解(`dummy-batch-why.md`)。

### 4. 单节点四组合完整 benchmark(`single-node/single-node.md`)

Attention(TP8/DP8)× MoE(TP 切/EP8),四 Pod 独占节点同批实验,7 阶段 + 能效 + NVLink 流量:

| 问题 | 结论 |
|---|---|
| 延迟敏感场景 | **TP 组**(tp8):单流 TPOT 7.7 ms(DP 组 1.9 倍速度),开环三档延迟全部最低 |
| 吞吐场景 | **dtp8**:饱和吞吐 1.32× tp8、TPOT 优 29%、能效 +40% |
| 交叉点 | 吞吐/TPOT/能效三个交叉点重合在 **C=128–160**;prefill 为主左移到 64,真实短输出右移到 256 以外 |
| KV 容量 | **最硬分水岭**:TP 组 97% 容量即劣化,超容后 preemption、TTFT 50–108 s;DP 组全程 0 抢占(MLA latent 复制 → 实例 KV 池差 6.2×) |
| MoE 切法 | 远小于 Attention 并行的影响(6–8% 对 2×);本负载下 **EP 无优势** |
| 流量 | TP 组 NVLink 流量是 DP 组 1.65× 却快 3.1×——单请求 prefill 是计算受限,不是带宽受限 |

### 5. 两节点:dep16 三后端 对 dep8×2(`multi-node/README.md`)

同样 16 张卡,跨节点 EP16 单实例(AgRs / DeepEP v2 hybrid / direct)对两个独立 EP8 实例(T1:500/512,并发 1024,3 轮):

| 配置 | 输出吞吐 (tok/s) | TPOT (ms) | 吞吐 / AgRs |
|---|---|---|---|
| **dep8 × 2(两个独立实例)** | **21,304 ± 796** | **38.3** | **1.28** |
| dep16 + AgRs | 16,644 ± 383 | 49.8 | — |
| dep16 + DeepEP hybrid | 14,472 ± 287 | 59.6 | 0.87 |
| dep16 + DeepEP direct | 12,736 ± 494 | 60.9 | 0.77 |

- **独立副本最好**:每 rank 并发相同(都约 64),差距全部来自跨节点 EP 通信——dep8×2 通信全留 NVLink,dep16 每步 116 次集合通信跨 RoCE,且 AgRs 全量广播 16 rank 下冗余 ~2.5×。
- **2 节点 EP16 上 DeepEP v2 未追平 AgRs**:两形态为 PD 分离设计,混合负载吃亏;hybrid 被迫降 batch 上限 8192。结论仅适用本规模。
- 限制:AgRs 与 DeepEP 网络环境变量不一致、hybrid batch 上限不同,对比时需一起看。

### 6. 机理:EP 的优势是规模给的(`analysis/why-wep.md`)

Wide EP(Attention DP + 深 EP + token 级定向分发,每卡 1–2 专家)的优势由**三个随规模单调增长的乘子**决定;单节点小 EP 把三者同时压到零,实测净亏:

| 收益账 | 乘子 | 单节点 EP8 的状态 |
|---|---|---|
| 通信:字节 ∝ 有效流量 | 冗余度 × 网络单价 | 冗余仅 1.5× 且落在近免费的 NVLink → 趋零 |
| 计算:整专家胖 GEMM(n 64→2048) | n 宽度 × 批大小 m | m=4–32,低于交叉点(≈一两百)→ 负资产,实测亏 6–8% |
| 权重流:每步 610 GB ÷ D 摊薄 | rank 数 × KV 余量 | 与 TP 切完全相同 → 无收益 |

**兑现需五个条件**:token 级 dispatch 后端、EP 度数拉开、批大小撑住 m、真正跨节点、EPLB 兜路由倾斜——本集群单节点一个不占;跨节点 dep16 又因通信全价支付而净亏。**"EP 无优势"测的是乘子归零的配置点,不是 EP 本身;规模不到,交易不做。**

## 一条主线串起来

```
概念(MLA↛TP,DPA+EP=DEP)
  → 稠密 DP 预演(rank 独立,机制验证)
  → 三策略部署实测(TEP / TP+PP / DEP,dummy batch 机制)
  → 单节点 2×2 严格 benchmark(交叉点 C=128–160,EP 无优势)
  → 为什么?三个乘子随规模增长,单节点全归零(why-wep)
  → 跨节点放大 EP 度?dep16 通信全价支付,dep8×2 独立实例更优
  → 结论:EP 的优势是集群规模给的,不是配置开关给的
```

## 目录

| 目录 | 内容 |
|---|---|
| [`concepts/`](concepts/README.md) | 概念系列 8 篇:decoder-only → 推理 → 并行基础 → MoE → DP Attention → DEP → EP 价值(含术语表、阅读顺序、按问题索引) |
| [`vllm-data-parallel/`](vllm-data-parallel/data-parallel.md) | 稠密模型 DP 实验(Qwen3-8B,单/双节点)+ vLLM DP 官方文档整理 |
| [`vllm-expert-parallel/`](vllm-expert-parallel/README.md) | 主线:recipes 五策略整理、TEP / TP+PP / DEP 三策略实测、dummy batch 专题、早期 DP8/DP16+EP 实验(含三次排障记录) |
| [`single-node/`](single-node/single-node.md) | 单节点四组合完整 benchmark(7 阶段 + 能效 + NVLink 流量 + 进程附录) |
| [`multi-node/`](multi-node/README.md) | 两节点 dep16 三后端 对 dep8×2(自动化 bench/summarize 脚本 + run2 原始结果) |
| [`analysis/`](analysis/why-wep.md) | 深度分析 5 篇:Wide EP 账本、AgRs 代价与收益、DeepEP V1/V2、GPU 通信栈(GPUDirect/GDRCopy/IBGDA/NVSHMEM/Gin)、DeepGEMM |

**建议阅读路径**:`concepts/` 按序读完 → `single-node/single-node.md`(最完整的 benchmark 报告)→ `analysis/why-wep.md`(机理)→ `multi-node/README.md`(最新一轮)→ 其余按需查。

## 常用命令

```bash
# 单节点四组合(single-node/)
kubectl apply -f single-node/sn-*.yaml
kubectl exec -i <pod>-0 -- bash -s < single-node/sn-bench2.sh <phase 1-7>

# 两节点四配置(multi-node/,一次只能部署一个)
cd multi-node
kubectl apply -f dep16-agrs.yaml      # 或 dep16-deepep-v2-hybrid / -direct / dep8x2
python3 scripts/bench.py run --run run3
python3 scripts/summarize.py run3      # 生成 results/run3/summary.md
```

## 环境要点(踩坑记录,均实测)

- **`NCCL_IB_GID_INDEX=3` 必设**,否则 NCCL 选到链路本地 GID,跨节点第一次集合通信**静默卡死**;NVSHMEM(DeepEP v1)要单独设 `NVSHMEM_IB_GID_INDEX=3`,两者互不影响。
- vLLM 0.31.0 跨节点 TP 必须加 **`--disable-custom-all-reduce`**,否则 16 rank 卡死在 custom all-reduce 的 MNNVL rendezvous(本集群无 Multi-Node NVLink)。
- 大模型启动需 **`VLLM_ENGINE_READY_TIMEOUT_S=3600`**(默认 600 s 不够,权重加载 + autotune + CUDA graph 超时)。
- **DeepEP 在 B300(sm_103)上需带 sm_103 目标重编译**——官方预编译只有 sm_100a/sm_90a、无 PTX,首次 MoE 前向即 `named symbol not found`。
- RoCE `packet_seq_err` / `out_of_sequence` 在所有跨节点负载下持续增长,原因未排查(遗留问题)。
- hybrid-lb 下 bench 入口必须打 Service(localhost 只达本节点 rank);每次 Pod 重建后需重新预热 + kubectl cp 数据集。

## 未做与后续

- EPLB / 倾斜路由下的 MoE 切法对比(需另开部署轮次)。
- 2 节点以上规模(DeepEP 是否反超 AgRs 不能据 run2 外推)、真正 rail-only 环境验证。
- PD 分离(策略五)只整理未部署;hybrid-lb 与内部 LB 的同环境对比。
- `packet_seq_err` 根因、TP 组尾延迟悬崖起点浮动、97% KV 劣化机制等未深挖项(各文档"未验证项"小节有完整清单)。
