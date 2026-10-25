# GPU 通信软件栈：GPUDirect / GDRCopy / IBGDA / NVSHMEM / Gin

> 调研日期：2026-10-24。主题：绕开 CPU、让数据路径和控制路径直达 GPU 的通信技术演化链。姊妹篇：[deep_ep_v1_v2.md](deep_ep_v1_v2.md)（DeepEP 如何在这条栈上造专用内核）。

## 1. 一句话定位

四个（加底层共五个）概念是**同一条演化链**上的环，每一环都在回答两个问题：

- **谁发起？**（CPU 还是 GPU）
- **是能力还是库？**（驱动机制还是 API 抽象）

## 2. 分层图

```
应用层          DeepEP V1 ──────────────────── DeepEP V2
                    │                               │
设备端单边API      NVSHMEM（PGAS 对称堆）          NCCL Gin（复用 communicator）
                    │                               │
设备发起能力        IBGDA（GPU 直接给 NIC 下发 RDMA）  （Gin 内建于 NCCL，同样设备发起）
小消息辅助          GDRCopy（CPU 直接 map GPU 显存）
                    │
驱动/硬件          GPUDirect RDMA + NVLink / IB NIC
```

## 3. 逐个概念

### GPUDirect RDMA（驱动能力，CPU 发起）

**原理**：驱动把 GPU 显存页面 pin 住并暴露其物理地址给 NIC；传输时 NIC 的 DMA 引擎直接对显存读写。传统路径是 `GPU显存 → CPU pinned buffer → NIC`（两次额外拷贝 + 占用 CPU 内存带宽），GD-RDMA 把这两跳整个消掉。但**工作请求（WQE）仍由 CPU 提交到 NIC 的发送队列、完成事件也由 CPU 消费**——控制路径还在 CPU 手里。这是"数据路径绕开 CPU"的第一步。

### GDRCopy（小库，CPU 发起）

把 GPU 显存页映射进 CPU 地址空间（经 BAR1），CPU 以 memcpy 方式直接读写——**全程无 GPU kernel 参与**（数据路径：CPU ↔ BAR1 ↔ 显存）：

- 解决**小消息**场景：API 级延迟 ~0.09µs，而 `cudaMemcpy` 开销 6–7µs——对小 payload，API/同步开销比数据本身贵几个量级；
- **读写严重不对称**：host→device 走 write-combining ~6–9.6 GB/s；device→host 仅 ~550 MB/s（BAR 不可预取，无法 PCIe 突发读）；
- **pin 昂贵**（10µs–1ms，64KB 实测 ~1.3ms），所以要**长期 pin 住反复用**，不能每次拷贝都 pin；NUMA 亲和也影响性能；
- 新版有 **dma-buf mmap 后端**（CUDA 13.3+）：不再需要 gdrdrv 内核模块，自动回退；
- 定位是**辅助小件**：别人都在消灭 CPU 参与时，它管 CPU 仍需碰 GPU 显存的边角（bootstrap、控制信令、小同步）。

### IBGDA / InfiniBand GPUDirect Async（驱动能力，**GPU 发起**）

GPUDirect 的下一步：**GPU（kernel 内）自己给 NIC 写 doorbell 下发 RDMA 请求**——控制路径也脱离 CPU。

- 没有它，"发送方 SM 发号施令、接收方不参与"的整条单边通信路径不成立，只能退回 CPU 发起；
- GPU 侧需要驱动 + OFED 支持；NVSHMEM 的跨节点设备端通信底层靠它。

**但实测收益存疑（两篇论文的反面证据）**：

- NCCL Gin 论文实测 ping-pong 小消息延迟：**NVSHMEM 走 IBGDA 路径 24.3µs，反而比走 IBRC（传统 RDMA write）的 16.0µs 慢**——IBGDA 的 doorbell 路径并不必然更快；
- mKernel（2026-09，Stoica/Shenker 组）的结论更直接："IBGDA 相比 host-assisted GPU 发起的通信几乎无额外收益"——只要 host proxy 只代发 verbs、数据不经过 host，它的瓶颈本来就趋近于零。真正重要的是 **GPU 逻辑上发起**（kernel 内能发指令、数据直达显存），而不是 CPU 是否物理上按了下 doorbell。

### NVSHMEM（PGAS 通信库，host/device 均可发起）

**原理**：PGAS（分区全局地址空间）模型——每个进程（PE）注册一块**布局完全相同的对称堆**，"相同 offset = 相同远端地址"，于是 kernel 内代码拿到本地指针就能直接算出任意 PE 上的对应地址，发起单边 put/get（底层即 RDMA write/read）。操作是异步的（`put_nbi` 非阻塞，`quiet`/`flush` 等完成语义）。节点内走 NVLink P2P 对端写；跨节点设备端通信底层靠 IBGDA；部分操作（某些原子、到未映射内存的访问）会落到 host 侧的 proxy/进度引擎。host 和 device（kernel 内）代码都能调用；DeepEP **V1 的地基**。

### Gin（NCCL 的轻量设备端 API，GPU 发起）

**原理**（NCCL 2.28 引入，论文 [arXiv:2511.15076](https://arxiv.org/abs/2511.15076)，与 DeepSeek 合作、以 DeepEP 为验证载体）：Device API 分三种模式——**LSA**（NVLink/PCIe 的 load/store 直达）、**Multimem**（NVLink SHARP）、**GIN**（网络 RDMA）。GIN 三层架构：

1. **host 侧**：建 communicator + 注册 memory window（一次性）；
2. **device API**：kernel 内直接调 put/get/signal atomics（对应 NVSHMEM 的 `put_nbi`/`quiet`，见论文 Table II 的原语映射）；
3. **network plugin，两个后端**：
   - **GDAKI**（GPUDirect Async Kernel-Initiated）：GPU 直接写 WQE + doorbell，NIC 轮询 GPU 内存（DOCA GPUNetIO）——零 CPU；需 ConnectX-6 Dx+、CUDA 12.2+；
   - **Proxy**：lock-free GPU→CPU 64 字节描述符队列 + CPU 线程代发 verbs——只慢 ~1.3µs，但**任何 RDMA NIC、Volta+ GPU 都能跑**（硬件门槛大幅降低）。

每个 communicator 提供 4 个 QP context，故需 ⌈QPs/4⌉ 个 communicator（DeepEP HT 需 24 QP、LL 需 8–16——这就是 Nebius 配方里 `num_allocated_qps=65` 的出处背景）。

**实测（DeepEP v1.2.1 集成，H100 集群）**：高吞吐 kernel 与 NVSHMEM 持平（±1–2%）；低延迟 kernel 2 节点 dispatch 快 ~9%；ping-pong 小消息：GIN GDAKI 16.7µs ≈ NVSHMEM IBRC 16.0µs < NVSHMEM IBGDA 24.3µs。作者名单（Markthub、Jeaugey、Gioioso 等）与 DeepEP V2.5 合入 commit 的 co-author 重叠——NVIDIA↔DeepSeek 协作的直接证据。V2 不需要 NVSHMEM 的部署简化即源于此；DeepEP **V2 的地基**。

## 4. 对照表

| 概念 | 层级 | 发起方 | 解决什么 |
|---|---|---|---|
| GPUDirect RDMA | 驱动能力 | CPU 发请求 | NIC DMA 直达 GPU 显存（数据路径绕开 CPU）|
| GDRCopy | 小库 | CPU | CPU 直接读写 GPU 显存的小消息低延迟 |
| IBGDA | 驱动能力 | **GPU（kernel 内）** | GPU 直接下发 RDMA 请求（控制路径也绕开 CPU）|
| NVSHMEM | PGAS 库 | host 或 device | 对称堆 + 单边 put/get 抽象（V1 地基）|
| Gin | NCCL 设备端 API | GPU | 同角色的下一代，复用 NCCL communicator（V2 地基）|

## 5. SM 参与度：控制路径 × 数据路径

"哪个需要 SM"取决于两个问题：**谁发起（控制路径）？走哪条物理路（数据路径）？** SM 的参与只有两种形式：**发指令（轻，一个 warp 即可）和 NVLink 搬数据（重，成千线程）**。

| 概念 | 控制路径（谁发指令）| 数据路径（谁搬数据）| SM 占用 |
|---|---|---|---|
| GPUDirect RDMA | CPU 发 work request | NIC DMA 直达显存 | **0**（占的是 CPU）|
| GDRCopy | CPU | CPU 读写映射页（host→device 大块借微型 kernel）| **≈0**（占的是 CPU）|
| IBGDA | **GPU kernel 写 doorbell** | NIC DMA | **少量**——发号施令的线程，发完即走 |
| NVSHMEM device（跨节点）| 调用它的 kernel | NIC DMA（底层即 IBGDA）| 少量编排 |
| NVSHMEM device（节点内）| 调用它的 kernel | **SM 直接 `st.global` 对端写** | **真实占用——SM 是搬运工本身** |
| Gin | 同 NVSHMEM | 同上（NVLink 直写 / NIC DMA）| 同上 |

三条规律：

1. **CPU 发起的（GPUDirect RDMA、GDRCopy）不用 SM**——代价是控制路径经过 CPU（正是"决策在 GPU 上、执行就该在 GPU 上"要消灭的）。
2. **GPU 发起的（IBGDA、NVSHMEM device、Gin）必然占 SM，但最小只需一个 warp**。"GPU 发起"与"完全零 SM"天然矛盾——V1 的 zero-SM hook 路径并非真零，而是**借已在跑的计算 kernel 里的线程顺带发指令**，不额外启动通信 kernel。
3. **数据搬运有三种引擎**：NIC DMA（跨节点，不经 SM）、SM 直写（节点内 NVLink 对端写，数据流经 SM 寄存器）、Copy Engine（固定功能，只会搬连续内存，不会量化/重排，DeepEP 不用它做核心路径）。

对应到 DeepEP 通信 kernel 占用的 SM（V1 24 个 → V2 4~6 个），里面的活分三类：

```
读路由结果 + 算偏移 + FP8 量化 + 按 expert 拼段   ← 真计算（必须 SM）
节点内 NVLink 对端写                              ← 真搬数据（必须 SM）
跨节点写 doorbell / 收尾查 flag                    ← 编排（SM 只发号施令，NIC 搬）
```

所以"通信占用 4–6 个 SM"是精确表述：那几个 SM 里，跨节点部分只做编排，节点内部分是实打实的搬运+变换。V2 的优化不是把活转给网卡，而是把"编排+搬运"的 kernel 写得更省。

GIN 论文还给出了 V1 dispatch kernel 的 SM 角色分工实例（24 SM，H100 132 SM 中让出 24 个）：

- **HT dispatch**：奇数 SM 当 Sender/NVLink Receiver，偶数 SM 当 Forwarder（把 RDMA 收发的 token 经 NVLink 中继）——正是 §3.4 域内转发的实现形态；
- **HT combine**：每 SM 25 个 warp，分 NVLink Sender / RDMA Receiver-Forwarder / Coordinator 角色；
- **LL dispatch**：专家均摊到全部 SM，每 SM `⌈N/S⌉` 个 warp group（288 专家 / 132 SM = 每组 3 个），绝大多数 warp 做 FP8 量化 + token 发送，每 SM 留一个 counting warp 统计各专家计数。

## 6. 演化逻辑与 DeepEP 的关系

**演化链**：GPUDirect RDMA 先让数据绕开 CPU → GDRCopy 收尾小消息 → IBGDA 连控制路径也交给 GPU → NVSHMEM 把这些包成 PGAS 库 → Gin 让 NCCL 原生提供同等能力。

**DeepEP 的两次选栈**：

- **V1 = NVSHMEM 之上造专用内核**：对称堆注册 + device-side put；跨节点 IBGDA 让 GPU 直接驱动 NIC（Nebius 原话："IBGDA to let the GPU drive the NIC directly, plus GDRCopy for small CPU↔GPU transfers"）；节点内 NVLink 对端写。
- **V2 = 换地基到 NCCL Gin**：同样的设备发起思想，消灭 NVSHMEM 部署负担，复用已有 communicator——这是 V2 砍掉安装摩擦的根源，也解释了为什么 V2 要求较新的 NCCL 版本（≥2.32.3）。

## 7. 记忆钩子

问三个问题即可定位任何新出现的缩写：

1. **谁发起？**——CPU（GPUDirect、GDRCopy）还是 GPU（IBGDA、NVSHMEM device 路径、Gin）？
2. **是能力还是库？**——驱动机制（GPUDirect/IBGDA）还是 API 抽象（GDRCopy/NVSHMEM/Gin）？
3. **数据谁搬？**——NIC DMA（跨节点）、SM 直写（节点内 NVLink）还是 CPU（GDRCopy）？——这决定了 SM 占用的真实程度（见 §5）。

## 8. 链接

- GPUDirect: <https://developer.nvidia.com/gpudirect>
- GDRCopy: <https://github.com/NVIDIA/gdrcopy>
- NVSHMEM: <https://developer.nvidia.com/nvshmem>
- DeepEP（V2，含 NCCL Gin 说明）: <https://github.com/deepseek-ai/DeepEP>
- Nebius 实操文（IBGDA/GDRCopy 在 DeepEP 中的角色）: <https://nebius.com/blog/posts/inside-the-nebius-pytorch-deepseek-v3-recipe>
- **GIN 论文**（GPU-Initiated Networking for NCCL，arXiv:2511.15076，NCCL 2.28 Device API / GDAKI vs Proxy / DeepEP 集成实测）: <https://arxiv.org/abs/2511.15076>
- **mKernel 论文**（arXiv:2609.13585，持久 kernel + 自适应 SM 分区；"IBGDA 相比 host-assisted 收益甚微"的反面证据）: <https://arxiv.org/abs/2609.13585>
