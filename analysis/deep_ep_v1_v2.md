# DeepEP V1 vs V2 核心总结

> 调研日期：2026-10-24。信息来源：DeepEP GitHub 官方仓库（main 分支 README、`v1.2.1` tag、提交历史）+ 四篇第三方分析/实操文章，链接见文末。姊妹篇：[gpu-comm-stack.md](gpu-comm-stack.md)（通信软件栈：GPUDirect / GDRCopy / IBGDA / NVSHMEM / Gin）、[deepgemm.md](deepgemm.md)（DeepGEMM：MoE 计算侧的配套库，masked layout 直接消费 DeepEP 输出）。

## 1. 背景

- **V1**：2025-02（DeepSeek 开源周）发布，定位"专为 MoE 专家并行打造的通信库"。最后一个稳定 tag 为 **v1.2.1**（2025-09-16）。
- **V2**：完全重写，项目升级为 **DeepEveryParallel**（EP + PP + CP/DP + 远程内存访问），底层从 NVSHMEM 换成自研 NCCL Gin 后端，内核改为 DeepJIT 运行时编译。
- **V2.5**：2026-09-29 合入 main（PR #763，squash 534 个 nightly commits），**彻底删除 V1 的 API、NVSHMEM 后端和旧文档**，并把 `ElasticBuffer` 拆分为 `EPBuffer` / `EngramBuffer` / `PPBuffer` / `BucketBuffer`。
- 另有 **DeepEP-Ascend**（昇腾 950 NPU，"Same API and full performance"），说明 V2 抽象层是跨硬件设计的。

## 2. 问题本质：router 决定的动态 all-to-all

### 2.1 all-to-all 是什么

P 个参与者中，每个都把自己手里的数据切成 P 份（**每份内容不同**），第 i 份发给第 i 个人——个性化交换。对比熟悉的集合通信（行 = 发送方，列 = 接收方）：

```
Broadcast (1→all)      All-gather (人人收全量)   All-to-all (个性化重分布)
      r0 r1 r2 r3            r0   r1   r2   r3         发往r0 发往r1 发往r2 发往r3
r0  [ ✓  ✓  ✓  ✓ ]     r0 [own  r1的 r2的 r3的]   r0 [自留   →r1   →r2   →r3]
r1  [ .  .  .  . ]     r1 [own  r1的 r2的 r3的]   r1 [→r0   自留   →r2   →r3]
                        ...                        ...
```

关键区别：**all-gather 之后人人手里是全量；all-to-all 之后人人手里只有属于自己的 1/P**。它是"洗牌/重分区"操作，不是聚合操作。

| | 均分型（MPI `Alltoall`） | 个性化/变长型（indexed all-to-all） |
|---|---|---|
| 每人发出的份数 | P 份，**每份等大** | 份数、大小**运行时才定** |
| 通信量 | 每人固定 `(P-1)/P × 本地数据` | 每 step 都变，可能极不均衡 |
| 典型场景 | TP 激活/梯度重排 | **MoE dispatch/combine** |

MoE 的是第二种——这是它难的根源：NCCL all-to-all 假定各消息等长、buffer 静态可预分配，而 router 每 step 产生的目的地和数量都在变（hot expert 会让某个 rank 收爆）。

### 2.2 MoE 一层 = 两次互逆的 all-to-all（Wide-EP，EP32/DP32）

```
x (num_tokens, hidden)                             ← 本层输入
  │
  ├─ RMSNorm → Attention (MLA) → + 残差            ← attention 子层，DP 域本地算
  ▼
h = post_attention_layernorm(·)                     ← MoE 的输入：每 token 一行 (hidden,)
  │
  ├─ Router 对每行 h 打分 → top-k 专家
  ▼
dispatch（all-to-all #1）：每行 h 复制 k 份，FP8 量化后
送往 k 个专家所在的 EP rank                          ← 跨 DP 域 → EP 域
  │
  ▼  各 EP rank 本地 grouped GEMM（每 rank 只管自己的 8 个专家）
  │
  ▼
combine（all-to-all #2，反向）：k 份输出乘 routing weight
加权求和 → 送回原属 DP rank
  │
  ├─ + shared expert 输出（本地算，不经 dispatch）
  ▼
+ 残差 → 下一层
```

### 2.3 dispatch 的载荷：per-token 激活，不是 token ID

dispatch 分发的是 **`h`——attention 子层输出、经 post-attention RMSNorm 之后的 per-token hidden state**（V3：hidden=7168，FP8 后约 7KB/行）：

- **不是 token ID**——embedding 查表之后 token ID 就不存在了，模型内部流动的都是激活；
- **不是 QKV / attention scores**——那些是 attention 内部的中间量，不跨 rank；
- 术语里的 **"token" = 激活矩阵的一行**（一个序列位置的激活向量）。因为路由粒度、复制单位、buffer 计量（`num_max_dispatch_tokens_per_rank`）都按序列位置数，所以用 token 计数；"tokens per expert"（每专家分到的 token 数）就是 grouped GEMM 的 M 维。

### 2.4 三个容易搞混的颗粒度

1. **单位是 token，不是 rank**。同一 DP rank 的 100 个 token 可能去 100 个不同的 rank 组合；且一个 token 复制 k 份（V3 是 top-8），dispatch 实际流量是 `tokens × topk`。
2. **combine 返回的是 reduce 后的结果**（`num_tokens × hidden`），不是 `num_tokens × topk × hidden`。
3. **为什么不能用 all-gather + 本地筛选替代**：all-gather 后每人持全量，通信量是 all-to-all 的 ~P 倍。all-to-all 只传"对方真正需要的"——这正是它存在的意义。

## 3. 原理：DeepEP 如何解决

一句话：**把"router 决定的动态 all-to-all"编译成"对预注册对称 buffer 的确定性单边写"**。

要解的三个难点：① 目的地/数量运行时才定（无法预排调度）；② 消息小、不均衡、P² 条链路（逐条 send/recv 同步语义开销爆炸）；③ 想重叠通信与计算（专门通信 kernel 会抢 SM）。

### 3.1 先修课：SM 如何做通信

SM 是执行 CUDA kernel 的通用计算单元。**"SM 做通信" = 在 SM 上跑一个 kernel，只不过线程执行的不是矩阵乘，而是"搬运数据 + 发信号"**。物理途径只有两种，DeepEP 都用了：

**节点内：SM 真的在搬数据（NVLink 对端写）。** 开启 peer access 后，邻居 GPU 的显存映射进本 GPU 统一虚拟地址空间：

```cuda
// 通信 = 一条普通 store 指令，只是地址落在邻居卡显存里
dst_remote_buffer[offset] = local_value;   // st.global 走 NVLink
```

数据流：显存 → SM 寄存器 → NVLink → 对端显存。数千线程并行发出小写入，正好匹配 all-to-all "大量小消息"的形态。

**跨节点：SM 只发号施令，NIC 搬数据（RDMA）。** SM 不逐字节搬运，只做编排：

```cuda
// 简化的 dispatch kernel 线程视角
idx       = router_output[token];            // ① 读路由结果（在 GPU 上）
dst_rank  = expert_to_rank[idx];
dst_slot  = slot_table[idx];                // ② 元数据阶段算好的偏移
fp8       = quantize(h[token]);             // ③ FP8 量化 —— 这是真"计算"
nvshmem_put(dst_rank, dst_buf + dst_slot, &fp8, nbytes);
//    ④ 构造 RDMA 描述符，写入 NIC 队列（doorbell）
//       之后 NIC 的 DMA 引擎直接从本卡显存搬到对端，SM 不再参与
```

**为什么必须 SM，而不是别的：**

| 候选 | 为什么不行 |
|---|---|
| CPU 发起（NCCL 传统路径） | 路由结果（top-k 索引）是上一个 GPU kernel 产出的，CPU 要读它得先 D2H + 同步，每层两次往返。**决策在 GPU 上，执行就该在 GPU 上**。 |
| Copy Engine（专用拷贝单元） | 固定功能，只会搬连续内存：不会 FP8 量化、不会按专家重排布局、不会按动态路由算偏移。适合大块连续拷贝，不适合"上千个 token 各去不同地方"。 |
| SM 通信内核 | 唯一能做"读路由 → 算地址 → 量化 → 定向发送"整条流水线上**带数据变换和动态控制**的选择。dispatch kernel 里的活儿一半本来就是计算（量化、permutation、按专家拼段）。 |

**代价**：SM 总数固定（H100 是 132 个），通信 kernel 占的 SM 就是从专家 GEMM 那里抢的。这是 V1/V2 演化故事的根源（见 3.6 与 §5）。

### 3.2 机制一：预分配对称 buffer + 单边写（地基）

- 每卡预分配**固定大小** buffer（按最坏情况 `num_max_dispatch_tokens_per_rank` 定），注册到 NIC，所有卡可远端直接读写；
- 发送方 GPU kernel 里**直接算出**"这个 token 写到对方 buffer 的哪个偏移"，one-sided put 写过去；
- **接收方全程不参与**：不发起 recv、不跑调度、CPU 不介入，数据到位后一个轻量 flag/barrier 通知。

"目的地动态"的问题被消解成"写偏移量计算"——协议完全烤进数据布局，无需运行时协商。代价是按最坏情况分配的对称显存（V1 每卡 200–400MB，V2 更大）。

### 3.3 机制二：先换元数据，再搬数据（两阶段协议）

```
Step 1  本地从 router 输出统计: 给 rank j 发 n_j 个 token（各不相同）
Step 2  元数据 all-to-all（很小）: 互设计数 → 发送方知道写哪个偏移，接收方知道收多少
Step 3  数据搬运: NVLink 域内直写 / RDMA 跨节点写，FP8 传输
Step 4  barrier/flag 同步收尾
```

元数据交换很便宜，但把"变长、个性化"的不确定性全部消化掉，后面全是确定性内存拷贝。

### 3.4 机制三：带宽感知的域内转发（normal kernel 灵魂）

NVLink（~160–400+ GB/s）与 RDMA NIC（~50 GB/s/卡）严重不对称，且 NIC 数 < GPU 数：

- **节点内**：永远 NVLink 直写；
- **跨节点**：无直连 NIC 的 GPU 先经 NVLink 送给同节点有 NIC 的 peer，再 RDMA 发出（NVLink 域 → RDMA 域转发）；
- 消息**切块流水**：chunk 级重叠 NVLink 搬运与 RDMA 发射，配多个 BufferBarrier 分组等待。

### 3.5 机制四：通信即计算的融合

- dispatch 前 **FP8 量化**，线上流量砍半，scale 随数据同行；
- **按 expert 拼段**：同一专家的 token 在 buffer 里连续，接收方拿到直接喂 grouped GEMM，无需再 permute；
- **combine 边收边 reduce**：回程拷贝时完成 top-k 加权求和，省一次单独归约 pass。

### 3.6 机制五：SM 的两种花法（V1 两条路径）

| | Normal kernel（prefill/训练） | Low-latency kernel（decode） |
|---|---|---|
| 网络 | NVLink + RDMA 混合转发 | 纯 RDMA |
| 同步 | 显式 barrier（吞吐优先） | 无 barrier、无元数据交换（slot 偏移确定性推出）|
| SM | 专门通信 kernel，SM 数可配置 | **zero-SM**：hook 进既有计算 kernel 启动路径，RDMA 零拷贝 DMA 直达显存 |

decode token 少（~128/批）怕延迟：砍掉一切同步走最短路径，且 SM 更金贵（GEMM 小），一个都不给通信；prefill token 多吞吐优先：专门 kernel + chunk 流水打满两种网络。

### 3.7 同步语义：从"全员会合"到"各等各的数据"

集合通信的同步要分两层看：

**层面一：NCCL/MPI 的会合（rendezvous）语义——"陪跑"来自这里。**

1. 调用级同步：集合操作要求所有 rank 按相同顺序调用同一 op；
2. 逐对同步：实现为 P² 组 send/recv，每对都要双方到位才开始传；
3. 完成级同步："收完"定义是收到所有人的数据——最慢的发送方决定所有人的完成时刻。

一个 rank 的 router 慢 50µs，其他所有 rank 的 all-to-all 原地等它——等待不是在消费数据，而是卡在会合点上。且每层发生两次。

**层面二：数据依赖本身——这部分的等是物理的，任何实现都省不掉。**

grouped GEMM 需要来自所有 rank 的 token，"收齐自己需要的数据"必然等最慢的发送者；hot expert 拖慢 combine 也是问题结构决定的。

**单边写改变的是层面一**，把"会合"从操作级推迟到数据级：

```
NCCL:    发送方 ──"你到位了吗？" ←会合→ "我准备好了"── 数据 ──→ 接收方
单边写:  发送方: 算好偏移 → 直接写进预注册 buffer → 走人
         接收方: 需要数据时查 flag，齐了就开算，没齐先干别的
```

类比：**NCCL 是团体操（全员到齐才开拍），单边写是信箱投递（写完就走，收件人按需取信）**。

| | NCCL all-to-all | 单边写（DeepEP） |
|---|---|---|
| 等什么 | 会合点（全员到齐）| 仅自己需要的数据 |
| 谁拖累谁 | 慢 rank 拖 op 内所有人 | 只有依赖其数据的人被拖 |
| 等待时能否干别的 | 不能（kernel 阻塞在流上）| 能（如 shared expert 本地计算，正好填等待窗口）|
| 层边界 | 同步 | 仍然同步（物理依赖，combine 不回来不能进下一层）|

配合机制三的 **chunk 级 BufferBarrier**（收一部分先算一部分）和 low-latency 路径的无 barrier 设计，"步调一致"没有被消灭，而是被**缩小并转移**：削掉的是同步开销，削不掉的是依赖本身——各 rank 的层进度仍被数据依赖大致拉齐，DeepEP 做的是把每层两次的"全员会合"变成"各等各的数据、边等边算"。

### 3.8 跨节点拓扑：hybrid vs direct（V2，`allow_hybrid_mode`）

两种"跨节点怎么走"的拓扑策略，V2 统一进同一个 `EPBuffer`，一个开关切换（默认 hybrid）。定义在 `csrc/kernels/comm/context.cpp` 的 `get_logical_domain_size`：

```cpp
// 物理: num_rdma_ranks(节点数) × num_nvl_ranks(每节点 GPU 数)
return {allow_hybrid_mode ? num_rdma_ranks : 1,                      // scaleout 域
        allow_hybrid_mode ? num_nvl_ranks                            // scaleup 域
                          : num_rdma_ranks * num_nvl_ranks};         // 直接拍平
```

**Hybrid（分层转发，V1 normal kernel 的正统继承）：**

```
GPU0 ─┐                         ┌─ GPU0'
GPU1 ─┤ NVLink 汇聚到有 NIC 的卡 ├─ GPU1'
GPU2 ─┼─────── RDMA ──────────►├─ GPU2'
GPU3 ─┘                         └─ GPU3'
```

- 节点内永远 NVLink 直写；跨节点 token 先经 NVLink 转发（forward warp）到本节点合适的 NIC 出口再 RDMA 发出——即 §3.4 的"域内转发"；
- 实现痕迹：handle 里多出 `channel_linked_list`（每 channel 每 scaleup peer 的转发链表）、`token_metadata_at_forward`、`psum_num_recv_tokens_per_scaleup_rank`（按 scaleup rank 去重计数的前缀和）；
- **QP 大方**：`num_qps = num_sms × 16 + 1`（每 channel 和 notify warp 独立 QP），预分配 65（支持 fast RDMA atomic）或 129；
- 适用：**NIC 数 < GPU 数**的常规拓扑（8 卡 4 网卡）；源码注释原话"更 friendly to multi-plane/multi-rail networks"（每 channel 独立 QP 正好映射到多轨道网络的各条 rail）。

**Direct（扁平直连，V1 低延迟纯 RDMA 路径的正统继承）：**

```
GPU0 ───── RDMA ────► GPU0'
GPU1 ───── RDMA ────► GPU1'      每卡直连对端，无中间 NVLink 跳
```

- scaleout 域 = 1，所有 rank 视为同一 scaleup 域；节点内仍 NVLink，节点间每 rank 直接 RDMA 写对端，无 forward warp、无域内汇聚；
- **QP 节俭**：`num_qps = min(num_sms, 8+1)`，预分配 17——注释原话"less QPs to reduce DB ringing overhead"（doorbell 撞铃开销）；
- buffer 更小（无 channel 链表等转发元数据）；
- 适用：**GPU:NIC = 1:1** 的 rail 优化拓扑（GB200/NVL72、每卡自带网卡）、单节点、小消息低延迟场景。

| | Hybrid（默认）| Direct |
|---|---|---|
| 拓扑 | 两级：NVLink 域内 + RDMA 域间 | 一级扁平：rank 直连对端 |
| 跨节点路径 | GPU →NVLink→ NIC 卡 →RDMA→ 对端节点 →NVLink→ 目的 GPU | GPU →RDMA→ 目的 GPU |
| QP 策略 | `sms×16+1`，预分配 65/129 | `min(sms,8)+1`，预分配 17 |
| Buffer | 更大（转发元数据）| 更小 |
| SM | 多出 forward warp | 无转发，每 rank 各自承担 RDMA 发射 |
| 网络亲和 | multi-rail、NIC < GPU | 1:1 GPU:NIC、rail 优化、单节点 |

**解析式 SM 模型直接编码了两者的代价**（`ep.py` `get_theoretical_num_sms()`）：hybrid 分支显式计入 forward warp 的读写和 `nvlink_traffic += 1 - 1/num_scaleup_ranks`（转发引入的额外 NVLink 流量）；direct 分支只有 NVLink/RDMA 直达项、无转发项。然后取两网中瓶颈者，按 SM 读写带宽反推所需 SM 数 ×1.3 余量、对齐到 4、下限 4、上限半数设备 SM——"免 auto-tuning"的真相是把两种模式的物理代价写成解析公式算出来的。

### 3.9 V2 在机制层面的变化

V2 未推翻上述设计，而是重做实现成本与 SM 开销：

- **NCCL Gin 替代 NVSHMEM**：自研轻量 device-side 单边通信原语，复用已有 NCCL communicator，部署不再需要装 NVSHMEM（软件栈演化链详见 [gpu-comm-stack.md](gpu-comm-stack.md)）；
- **DeepJIT** 按当前 GPU/shape 现场编译内核，不再为所有架构预编译；
- **解析式算 SM/QP 数**取代 auto-tuning（QP 变为手动参数，如 `num_allocated_qps=65`；GIN 每个 communicator 提供 4 个 QP context，故需 ⌈QPs/4⌉ 个 communicator，HT 需 24 QP、LL 需 8–16，见 [gpu-comm-stack.md](gpu-comm-stack.md) §3 与 GIN 论文 arXiv:2511.15076）；
- 更激进的优化把 SM 从 24 压到 4–6（见 §5），于是**放弃 zero-SM hook 路径**——用少量 SM 换架构简洁；
- expanded layout、expert 间零 padding，进一步贴合 grouped GEMM。

（V1 源码入口：normal kernel 在 `csrc/kernels.cu` 的 `dispatch`，低延迟路径在 `csrc/kernels_low_latency.cu`；读 dispatch 的 barrier 分组与 chunk 流水部分最有信息量。）

## 4. 架构对比

| 维度 | V1 | V2 / V2.5 |
|---|---|---|
| 定位 | 纯 EP 通信（MoE dispatch/combine + FP8） | 通用通信库：EP + PP + CP/DP 集合通信 + Engram（远程内存访问） |
| RDMA 后端 | **NVSHMEM**（需自行编译安装，单边 RDMA put，每卡 200–400 MB 对称显存） | **NCCL Gin**（header-only，device-side API，可复用已有 NCCL communicator）；**不再依赖 NVSHMEM** |
| 内核编译 | 预编译 CUDA 扩展（安装时需指定架构） | **DeepJIT** 运行时 JIT 编译，安装无需 GPU/架构列表；首调用有编译延迟 |
| API | 高吞吐（normal）与低延迟（low-latency）**两套独立接口** | 统一 buffer 接口（V2: `ElasticBuffer`；V2.5 拆分为 `EPBuffer` 等 4 个，共享 `BufferBase` 生命周期 + `BufferAllocator`） |
| 调优 | 跑 auto-tuning 生成 config（SM 数等） | **解析式计算 SM & QP 数量**，免调优 |
| 集群规模 | 单机 8 卡、多机 64+ EP | 支持到 **EP2048**，更大 scale-up / scale-out 域 |
| 低延迟 decode | 纯 RDMA + hook 重叠，**zero-SM**（不占 SM） | **EP dispatch/combine 必须占用 SM**（zero-SM RDMA EP 被移除；0-SM 原语只保留给实验性的 PP/CP/Engram） |
| 硬件门槛 | SM80 (Ampere)+，CUDA 12.3+，PyTorch 2.1+ | **Hopper+**，CUDA 13.1+，PyTorch 2.10+，NCCL 2.32.3+ |
| 算子生态 | 只管通信 | grouped GEMM 的 **expanded layout**、deferred EP epilogue、expert 间零 padding |

## 5. 性能：SM 占用 24 → 4~6

V2 的核心卖点（alphasignal / hysenlabs 转述官方数字）：

- V3 规模训练负载：V1 需 **24 SM** 跑通信，V2 只需 **4–6 SM**，性能持平或更好（最多 **4x SM 节省**、峰值性能 **~1.3x**）。
- SM100 / NVLink 实测：dispatch 64 SM → 726 GB/s，24 SM → 643 GB/s（SM 减 2.7x，带宽只降 ~12%）；RDMA：EP 8×2 用 12 SM（~90 GB/s），EP 8×4 用 6 SM（~61 GB/s）。
- 本质：用"少量 SM + 简洁架构"换掉 V1 的"复杂 hook 重叠 + zero-SM"。

**注意**：官方性能表只覆盖 EP=8 配置；V2 在大规模集群上的生产级 MFU 实测目前仍缺失（Nebius 的 MFU 数据是 V1 跑的，见 §7）。

## 6. V2 的取舍（升级前必读）

- **Buffer 显存占用比 V1 更大** —— 显存紧张的节点要评估。
- **zero-SM 低延迟 RDMA EP 被移除**，依赖该特性的只能留在 V1。
- 统一 API 是 breaking change，老代码需移植。
- Engram / PP / CP（bucket collectives）均为实验性。
- V2.5 后 V1 代码被彻底删除，没有共存路径。

## 7. 生产环境证据（Nebius，256×B200 + TorchTitan）

Wide-EP（DeepSeek V3，EP32/DP32）动机：每卡仅 8 专家省 HBM；DP 大 → 每 expert 每步 token 多 → **算术强度上升**；各卡同时加载权重 → 聚合 HBM 带宽 ~4x。

MFU 实测（**基于 DeepEP v1**，commit `29d31c0`）：

| 模型 | 无 DeepEP | 有 DeepEP | 提升 |
|---|---|---|---|
| DeepSeek-16B（64 专家） | 8.29% | 13.64% | ~65% |
| DeepSeek V3-671B（256 专家） | 11.22% | 13.99% | ~25% |

模型越小、MoE 通信占比越高，收益越大。

V2 部署（commit `dd758ca`，v2.1.0）的真实摩擦成本：

- 需手改 CUDA 13 PTX patch：`deep_ep/common/ptx.cuh` 中 `"r"(kNumBytes)` → `"n"(kNumBytes)`。
- NCCL 版本冲突：Torch 锁 2.29.x，DeepEP v2 要 `nvidia-nccl-cu13>=2.30.4`，需 force-reinstall。
- 首次 JIT 编译慢：`test_ep.py` 全程约 8 分钟（含 JIT）。
- 建议配置：`TORCH_CUDA_ARCH_LIST="9.0"`(H100/H200) / `"10.0"`(B200) / `"10.3"`(B300)；`NCCL_IB_HCA="=$HCA"`；`ulimit -l unlimited`。

## 8. 生态：vLLM / SGLang 集成状态

- **SGLang**：原生支持，自动检测 DeepEP/DeepGEMM；调优项 `SGLANG_DEEPEP_CHUNK_SIZE`（128）、`SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS`（16384）；>16K 上下文建议 `--enable-dp-attention`。
- **vLLM**：截至 2026-05 **DeepEP 未上游**（DeepGEMM 在 vLLM 0.14+ 自动启用）；要用 DeepEP 走 SGLang 更可靠。
- **硬件门槛在推理侧同样存在**：vLLM EP all-to-all 需要 NVLink 或 IBGDA 才能用 DeepEP/PPLX 后端；无 P2P 时只剩 broadcast 式 naive 后端（不可生产用），NCCL all-to-all 后端在无 P2P 环境可能挂起/崩溃。

## 9. 总结

- **原理一句话**：把"router 决定的动态 all-to-all"编译成"对预注册对称 buffer 的确定性单边写"——元数据先行消解不确定性，NVLink/RDMA 按成本选路并流水，FP8 + 按 expert 拼段让通信产物直接可算，combine 边搬边 reduce。
- **V1→V2 一句话**：把"用复杂换 SM"（hook 重叠、双套 API、NVSHMEM、auto-tuning）换成"用少量 SM 换简洁和吞吐"——通信 SM 开销 24 → 4~6，部署链路（NCCL Gin + DeepJIT）大幅简化，代价是 buffer 显存变大、Ampere 与 zero-SM 低延迟路径被放弃；V2.5 之后 V1 无共存路径，升级是单向门。

## 10. 链接

### 官方

- DeepEP 仓库（main，V2/V2.5）: <https://github.com/deepseek-ai/DeepEP>
- V1 最后稳定版 README（v1.2.1）: <https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/README.md>
- DeepEP V2.5 合入 PR #763（2026-09-29，含变更明细）
- DeepEP-Ascend（昇腾版）: <https://github.com/deepseek-ai/DeepEP-Ascend>
- DeepJIT: <https://github.com/deepseek-ai/DeepJIT>

### 分析 / 报道

- alphasignal — SM 24→4~6 报道: <https://alphasignal.ai/news/deepseek-s-deepep-v2-cuts-gpu-communication-overhead-from-24-to-4-sms>
- hysenlabs — 技术评审（含 SM100/RDMA benchmark 转述、取舍分析；注意其 NVSHMEM/ElasticBuffer 描述滞后于 V2.5）: <https://hysenlabs.com/projects/deepseek-ai-deepep>
- spheron — DeepEP+DeepGEMM 部署指南（性能数字为文章自估，非官方）: <https://www.spheron.network/blog/deploy-deepep-deepgemm-moe-inference-kernels-gpu-cloud/>

### 生产实操

- Nebius — PyTorch DeepSeek V3 训练配方（256×B200，V1 实测 MFU + V2 迁移摩擦清单）: <https://nebius.com/blog/posts/inside-the-nebius-pytorch-deepseek-v3-recipe>
- vLLM 论坛 — 无 NVLink/DeepEP 的 EP 通信讨论（RunLLM 机器人回复，口径与官方文档一致）: <https://discuss.vllm.ai/t/expert-parallelism-all-to-all-communication-without-nvlink-and-deepep/2421/2>
