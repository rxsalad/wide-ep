# DeepSeek-V3 在 2 节点 16 卡上的四种部署对比

在 2 个 GPU 节点（各 8 × B300，DOKS，SR-IOV RoCE）上，用 vLLM v0.32.0 部署 DeepSeek-V3 FP8，比较四种配置：同样 16 张卡，**跨节点的一个 EP16 实例**（三种通信后端）对 **两个独立的 EP8 实例**。本文记录配置、测试方法、实测数据和对比结论，数据全部来自一次完整运行 `run2`（2026-10-24）。

## 1. 结论

总并发 1024、输入 500 / 输出 512 的主测试（T1，每个配置 3 轮，均值 ± 标准差）：

| 配置 | 输出吞吐 (tok/s) | 每卡 (tok/s) | TPOT 均值 (ms) | 吞吐 / AgRs | TPOT / AgRs |
|---|---|---|---|---|---|
| **dep8 × 2**（两个独立 EP8 实例） | **21,304 ± 796** | **1,332** | **38.3 ± 0.5** | 1.28 | 0.77 |
| dep16 + AgRs | 16,644 ± 383 | 1,040 | 49.8 ± 1.0 | — | — |
| dep16 + DeepEP hybrid（batch 上限 8192） | 14,472 ± 287 | 904 | 59.6 ± 1.4 | 0.87 | 1.20 |
| dep16 + DeepEP direct | 12,736 ± 494 | 796 | 60.9 ± 2.1 | 0.77 | 1.22 |

1. **两个独立副本最好**：比跨节点的 dep16 + AgRs 吞吐高 28%、TPOT 低 23%，每卡吞吐 1,332 对 1,040 tok/s。两边每个 rank 的并发相同（都是约 64），所以这不是负载不同造成的。
2. **在 2 节点 EP16 上，DeepEP v2 没有追平 AgRs**：hybrid 吞吐低 13%、TPOT 高 20%，direct 吞吐低 23%、TPOT 高 22%。3 轮的波动（标准差 2%–4%）远小于这些差距，所以在 T1 这个测试上排序是可靠的。
3. **hybrid 比 direct 吞吐高约 14%**（14,472 对 12,736，差距大于各自的波动），TPOT 差别在噪声范围内（59.6 对 60.9 ms），T1 的 TTFT 也明显更低（5.6 对 10.0 s）。**但两者的 `--max-num-batched-tokens` 不同（8192 对 16384），本次没有做对照，所以不能把差距全部归因于 hybrid 模式。**
4. 四个配置的 T0（10 个固定问题、温度 0）都答对，且输出与 AgRs **逐字相同**；全部请求成功，无抢占，日志无错误。

这些结论只适用于 **2 节点、EP16、本集群**；没有测 2 个以上节点，所以不能据此判断 DeepEP 在更大规模下是否会反超 AgRs。

**两个必须一起看的限制**（详见 §6）：
- **AgRs 与 DeepEP 的网络环境变量不一致**：AgRs 只设了 `NCCL_IB_TC=104`，另外三项（`NCCL_CROSS_NIC`、`NCCL_PXN_DISABLE`、`NCCL_IB_HCA`）被注释掉，因为加上它们时 AgRs 在高负载下崩溃了两次。
- **hybrid 的 batch 上限（8192）与其他配置（16384）不同**。

## 2. 四个配置

四个配置共用：镜像 `vllm/vllm-openai:v0.32.0`；`--enable-expert-parallel`、`--no-enable-prefix-caching`、同样的 tool / reasoning parser 和 chat template；每个 Pod 独占一个节点的 8 张 GPU 和 8 条 RoCE 网卡（GPU i 对应 `mlx5_2i`）；`--trust-remote-code`；非 privileged（只加 `IPC_LOCK`）。

| 配置 | 文件 | 形态 | all2all 后端 | batch 上限 `--max-num-batched-tokens` |
|---|---|---|---|---|
| dep16 + AgRs | `dep16-agrs.yaml` | 一个 DP16 + EP16 实例跨两节点（hybrid-lb） | `allgather_reducescatter` | 默认 16384 |
| dep16 + DeepEP hybrid | `dep16-deepep-v2-hybrid.yaml` | 同上 | `deepep_v2`，`VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE=1` | **8192** |
| dep16 + DeepEP direct | `dep16-deepep-v2-direct.yaml` | 同上 | `deepep_v2`，`VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE=0` | 默认 16384 |
| dep8 × 2 | `dep8x2.yaml` | 两个独立的单节点实例（各 DP8 + EP8），请求经 Service 分流 | `allgather_reducescatter` | 默认 16384 |

**术语**：
- **AgRs**：每个 MoE 层先把所有 rank 的 token all-gather 到每个 rank，本地算自己的专家，再 reduce-scatter 回去。通信量随 rank 数线性增长。
- **DeepEP v2**：只把 token 发给被选中的专家所在的 rank（NCCL GIN，GPU 直接发起 RDMA）。
  - **direct**：每个 token 直接发往每个目标 rank。
  - **hybrid**：先跨节点发一次到目标节点，再在节点内用 NVLink 转发，跨节点流量更少。
- **hybrid-lb**：两个节点的 API server 都对外，所以压测必须走 Service，请求才能铺满 16 个 rank。

**网络环境变量**（用每个进程的 `/proc/<pid>/environ` 核对过实际生效值）：

| 变量 | AgRs | hybrid | direct | dep8x2 |
|---|---|---|---|---|
| `NCCL_IB_TC=104`（RoCE 流量类别） | ✓ | ✓ | ✓ | — |
| `NCCL_CROSS_NIC=1` | — | ✓ | ✓ | ✓ |
| `NCCL_PXN_DISABLE=1` | — | ✓ | ✓ | ✓ |
| `NCCL_IB_HCA`（精确限定 8 条 even rail） | — | ✓ | ✓ | — |
| `NCCL_IB_GID_INDEX=3`、`NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME=eth0` | ✓ | ✓ | ✓ | ✓ |
| `EP_NIC_NAME`、`EP_JIT_CACHE_DIR`（DeepEP 专用） | — | ✓ | ✓ | — |

dep8x2 是单节点实例，不走网卡，`CROSS_NIC` / `PXN_DISABLE` 对它没有实际作用，`NCCL_IB_TC` 也不需要。DeepEP 的两个配置启动时还会 `apt-get install infiniband-diags`（DeepEP 用 `ibstat` 读网卡速率）。`NCCL_IB_HCA` 前面的 `=` 表示精确匹配（不带 `=` 是前缀匹配），Pod 里能看到 20 个 HCA，奇数号的 10 个没有网络配置，必须排除。

## 3. 测试方法

**环境**：同一对节点（`rs-b300x8-gpu-pool-3wrhyj` / `3wrhyo`；Pod 在两个节点上的分配在不同配置之间有时互换，没有专门控制），vLLM v0.32.0。

**流程**（每个配置，由 `scripts/bench.py` 自动执行，每个配置只部署一次，顺序固定为 AgRs → hybrid → direct → dep8x2）：

1. 部署，等所有 engine 就绪。
2. **T0**：10 个固定问题（温度 0），检查输出是否包含期望答案，并与 AgRs 的输出逐字比较。
3. **预热**：对 500 / 1000 / 4096 三种输入长度各发 128 个请求的突发，**核对 16 个 engine（dep8x2 为每个实例 8 个）都有请求计数**；再跑一轮短的并发 1024 压测（500/128，2048 个请求）作为预热，数据丢弃。
4. **T1**：输入 500 / 输出 512，总并发 1024，2048 个请求，**3 轮**（seed 331、332、333）。
5. **T2**：输入 4096 / 输出 256（prefill 重），总并发 256，384 个请求，**1 轮**（seed 351）。
6. 保存日志和环境快照，删除 workload。

**压测命令**：在 Pod 0 里运行 `vllm bench serve --backend vllm --dataset-name random --request-rate 10000 --max-concurrency <C> --ignore-eos`，全部经 Service 访问，所以请求在两个 Pod 之间分流（实测两个 Pod 的请求数占比在 0.45–0.52 之间）。`--request-rate 10000` 加 `--max-concurrency` 把总并发钉死为 C。每个配置的 warmup + 测试耗时 6.9–9.7 分钟。

**指标**：输出吞吐（tok/s）、每卡吞吐（÷16）、TPOT（每个输出 token 的平均耗时）、TTFT（首 token 耗时）、ITL P99（相邻两个 token 的间隔的第 99 百分位）、失败请求数、抢占数。

## 4. 实测数据

### 4.1 运行情况

| 配置 | 就绪耗时 | T0 | 预热覆盖 | warmup+测试 | 失败请求 | 抢占 | 日志错误 |
|---|---|---|---|---|---|---|---|
| dep16 + AgRs | 15 min | 10/10 | 全部 engine | 8.0 min | 0 | 0 | 0 |
| dep16 + DeepEP hybrid | 17 min | 10/10 | 全部 engine | 8.9 min | 0 | 0 | 0 |
| dep16 + DeepEP direct | 17 min | 10/10 | 全部 engine | 9.7 min | 0 | 0 | 0 |
| dep8 × 2 | 15 min | 10/10 | 全部 engine | 6.9 min | 0 | 0 | 0 |

就绪耗时是从 `kubectl apply` 到所有 engine 起来，节点上已有权重和编译缓存；冷节点会更久（含下载约 640 GB 权重）。

### 4.2 T1：500/512，并发 1024（3 轮）

均值 ± 标准差；相对 AgRs 是吞吐比和 TPOT 比（TPOT 比 > 1 表示更慢）。

| 配置 | 输出吞吐 (tok/s) | 每卡 | TPOT 均值 (ms) | TPOT P99 (ms) | TTFT 均值 (ms) | ITL P99 (ms) | 吞吐 / AgRs | TPOT / AgRs |
|---|---|---|---|---|---|---|---|---|
| dep16 + AgRs | 16,644 ± 383 | 1,040 | 49.8 ± 1.0 | 60.8 ± 1.9 | 5,936 ± 237 | 68.3 ± 2.7 | — | — |
| dep16 + DeepEP hybrid | 14,472 ± 287 | 904 | 59.6 ± 1.4 | 68.7 ± 0.5 | 5,645 ± 55 | 87.9 ± 10.5 | 0.87 | 1.20 |
| dep16 + DeepEP direct | 12,736 ± 494 | 796 | 60.9 ± 2.1 | 77.3 ± 3.2 | 10,002 ± 1,006 | 71.5 ± 1.6 | 0.77 | 1.22 |
| dep8 × 2 | 21,304 ± 796 | 1,332 | 38.3 ± 0.5 | 48.7 ± 2.7 | 3,770 ± 18 | 48.7 ± 1.3 | 1.28 | 0.77 |

每一轮的原始吞吐（tok/s）：

| 配置 | 第 1 轮 | 第 2 轮 | 第 3 轮 |
|---|---|---|---|
| dep16 + AgRs | 16,260 | 17,025 | 16,647 |
| dep16 + DeepEP hybrid | 14,169 | 14,507 | 14,739 |
| dep16 + DeepEP direct | 12,521 | 12,386 | 13,301 |
| dep8 × 2 | 21,200 | 20,566 | 22,147 |

### 4.3 T2：4096/256（prefill 重），并发 256（只有 1 轮）

| 配置 | 输出吞吐 (tok/s) | 每卡 | TPOT 均值 (ms) | TPOT P99 (ms) | TTFT 均值 (ms) | ITL P99 (ms) | 吞吐 / AgRs | TPOT / AgRs |
|---|---|---|---|---|---|---|---|---|
| dep16 + AgRs | 2,128 | 133 | 62.8 | 99.7 | 9,668 | 1,126 | — | — |
| dep16 + DeepEP hybrid | 1,888 | 118 | 78.4 | 103.3 | 9,670 | 1,820 | 0.89 | 1.25 |
| dep16 + DeepEP direct | 1,630 | 102 | 66.9 | 110.9 | 15,038 | 43.6 | 0.77 | 1.06 |
| dep8 × 2 | 3,190 | 199 | 41.7 | 65.4 | 5,976 | 213 | 1.50 | 0.66 |

**T2 只有 1 轮，没有波动信息，只能作参考。** 其中 ITL P99 的数值差别很大（AgRs 1,126 ms，hybrid 1,820 ms，direct 43.6 ms，dep8x2 213 ms），我没有查清原因，不要据此下结论；推测是 prefill 的大块 token 与 decode 在同一步里执行、拉长了个别 token 的间隔，但这只是推测，也没有解释为什么 direct 只有 43.6 ms。

### 4.4 T0：固定问题输出（温度 0）

四个配置都是 10/10 答对，且输出与 AgRs 逐字相同。这只是正确性的冒烟检查（10 个简单问题），不是准确率评测。

## 5. 解读

- **dep8 × 2 最好**：不需要跨节点 EP 通信，每卡吞吐比 dep16 + AgRs 高 28%。T2 上同样领先（吞吐 1.50 倍）。
- **AgRs 好于 DeepEP**：在 T1 上，吞吐领先 hybrid 15%（反过来说 hybrid 低 13%）、领先 direct 31%；TPOT 比 hybrid 低 16%、比 direct 低 18%。T2 的方向一致（AgRs 吞吐高于 hybrid 和 direct），但只有 1 轮。
- **hybrid 与 direct**：hybrid 吞吐高 14%，T1 的 TTFT 低 44%（5.6 对 10.0 s）。这与 hybrid 跨节点流量更少相符，但**混有 batch 上限不同（8192 对 16384）的影响**，本次没法分开。
- **TTFT**：T1 里 direct 的 TTFT（约 10 s）明显高于其他三个（3.8–5.9 s）。T1 启动时 1024 个请求同时到达，TTFT 主要是 prefill 排队时间，所以这反映 direct 在大批量 prefill 上更慢；这一点没有进一步验证。
- 每个 rank 的并发相同（dep16 是 1024 ÷ 16，dep8x2 是每个实例 512 ÷ 8，都约 64），所以 dep16 与 dep8x2 的差距反映的是跨节点 EP 的通信开销，而不是负载不同。

## 6. 局限与不确定性

**配置不对等（影响对比的解读）**
- **网络环境变量不一致**：AgRs 只设 `NCCL_IB_TC=104`，没有 `CROSS_NIC` / `PXN_DISABLE` / `IB_HCA`；DeepEP 两个配置设了全套。原因是 AgRs 在带这三项时，在并发 1024 的满载下先变慢再崩溃（连续两次：一次在压测中途，一次在预热阶段；engine 死亡，Pod 随之退出）。当时的日志没有保存下来，根因没有查明，也没有分别测过是哪一项造成的。**因此 AgRs 的数字是在一套更保守的环境下测的，若 AgRs 能稳定地用上同样的设置，它的成绩可能不同（方向未知）。**
- **batch 上限不一致**：只有 hybrid 用 8192，其他三个用默认 16384。原因是 hybrid 在 16384 时会崩溃（见 §7），不得不降到 8192。本次没有用 8192 跑 AgRs 或 direct 作对照。

**测试设计**
- 每个配置只部署一次，没有重启重复；固定顺序（AgRs 最先、dep8x2 最后），**没有检查跨时间的漂移**，也没有换节点分配重测。
- T1 的 2048 个请求在并发 1024 下只有约两个"波次"，爬坡和收尾阶段占比较大，吞吐比稳态略保守，TTFT 里含有较多的排队时间；所有配置同口径，所以可比，但数值不应与别处用更多请求测出的结果直接比较。
- T2 只有 1 轮（384 个请求）。
- 负载是随机 token 加 `--ignore-eos` 的合成数据，不代表真实流量的长度分布；只测了 500/512 和 4096/256 两种形状，没有长上下文。
- 压测客户端运行在 Pod 0 里，与服务共用该节点的 CPU（所有配置一致）。
- T0 只是 10 个简单问题的冒烟，不是准确率评测。

**日志里的警告**：四个配置的日志里都有大量 `Received stats for out-of-order step` 警告（来自 DP 协调器，AgRs 约 320 条、hybrid 约 460 条、direct 和 dep8x2 各约 140 条）。读源码得知这是某个 engine 的统计上报晚到一步，只用于负载统计，不影响计算；官方没有找到更多说明，所以这是推断，不是确认。

**此前观察到、本次没有复测的结论**（来自早先的单独实验，原始数据已被删除，现在无法复核，仅供参考）：
- `NCCL_IB_TC=104` 对 DeepEP 影响极大：不设时 decode 规模的 dispatch / combine 单次延迟约为设了之后的 20 倍，端到端吞吐约为 1/4。为什么有效没有验证。
- `NCCL_CROSS_NIC=1`、`NCCL_PXN_DISABLE=1` 在 DeepEP 的微基准（`test_ep`）里没有可见影响。
- DeepEP hybrid 在 vLLM 默认的 `--max-num-batched-tokens 16384` 下启动时崩溃（`CUDA_ERROR_ILLEGAL_ADDRESS`，`hybrid_combine` kernel），降到 8192 能正常运行；该值必须是 2 的幂（vLLM 会把 `num_max_tokens_per_rank` 向上取整到 2 的幂，如 12288 会触发 DeepEP 的缓冲区断言）。根因没有找到。

## 7. 部署与复现

**部署某个配置**（四个配置资源名不同，但都占满两个节点的全部 GPU，**一次只能部署一个**；`dep16-deepep-v2-hybrid.yaml` 与 `dep16-deepep-v2-direct.yaml` 的资源名相同）：

```bash
kubectl apply -f dep16-agrs.yaml            # 或 dep16-deepep-v2-hybrid.yaml / dep16-deepep-v2-direct.yaml / dep8x2.yaml
kubectl logs -f dep16-0                     # DeepEP 的两个配置里 Pod 名是 deepep-v2-dep16-0
kubectl delete -f dep16-agrs.yaml
```

就绪标志：dep16 的每个 Pod 日志里出现 8 次 `Application startup complete.`；dep8x2 每个 Pod 出现 1 次。启动约 15–17 分钟（有缓存的节点）。

**自动化测试**：

```bash
python3 scripts/bench.py run --run run3                     # 依次测四个配置，遇到失败就终止整个运行
python3 scripts/bench.py run --run run3 --configs agrs,hybrid --continue-on-fail
python3 scripts/summarize.py run3                           # 生成 results/run3/summary.md
```

结果在 `results/<run>/<配置>/`：`tests/*.json`（每轮的完整压测结果）、`runs.jsonl`（每轮的元数据：两个 Pod 的请求数、抢占数）、`t0.json`、`warmup/`、`env.txt`（Pod 里实际生效的环境变量和启动命令）、`nodes.txt`、`config.yaml`（部署时的 yaml 副本）、`logs/`（实时日志）、`summary_meta.json`。失败时会保存 `diag/`（`describe`、事件）和日志，然后终止。

**本次运行的 yaml**：`results/run2/<配置>/config.yaml` 是部署时的副本。部署之后 `dep16-agrs.yaml` 只改过注释（去掉了过时的链接），没有改配置。

## 8. 目录

| 文件 | 内容 |
|---|---|
| `README.md` | 本文 |
| `dep16-agrs.yaml`、`dep16-deepep-v2-hybrid.yaml`、`dep16-deepep-v2-direct.yaml`、`dep8x2.yaml` | 四个配置（文件头有各自的说明） |
| `scripts/bench.py`、`scripts/summarize.py` | 自动化测试与汇总脚本 |
| `results/run2/` | 本文数据的原始结果 |
| `README-001.md` | 更早的一份说明文档，内容已过时、部分链接已失效，可以删除 |
