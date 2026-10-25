#!/usr/bin/env python3
"""汇总 results/<run>/ 下的压测结果，生成 summary.md（Markdown 表）和 summary.json。
用法：python3 summarize.py run1
"""
import glob, json, os, statistics as st, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
run = sys.argv[1] if len(sys.argv) > 1 else "run1"
base = os.path.join(ROOT, "results", run)
ORDER = ["agrs", "hybrid", "direct", "dep8x2"]
LABEL = {"agrs": "dep16 + AgRs", "hybrid": "dep16 + DeepEP hybrid (8192)", "direct": "dep16 + DeepEP direct",
         "dep8x2": "dep8 × 2（独立副本）"}
TESTS = [("T1_w2_500x512_c1024", "T1：500/512，并发 1024（3 轮）"), ("T2_p4096x256_c256", "T2：4096/256（prefill 重），并发 256（1 轮）")]
GPUS = 16

cfgs = [c for c in ORDER if os.path.isdir(os.path.join(base, c))]


def ms(vals):
    if not vals:
        return None
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0), len(vals)


def fmt(x, nd=0, pm=True):
    if x is None:
        return "—"
    m, s, n = x
    return f"{m:,.{nd}f} ± {s:,.{nd}f}" if pm else f"{m:,.{nd}f}"


def load_runs(cfg, tid):
    out = []
    for f in sorted(glob.glob(os.path.join(base, cfg, "tests", f"{tid}_r*.json"))):
        try:
            out.append(json.load(open(f)))
        except Exception:
            pass
    return out


def meta(cfg):
    p = os.path.join(base, cfg, "runs.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def status(cfg):
    d = os.path.join(base, cfg)
    if os.path.exists(os.path.join(d, "DONE")):
        return "DONE"
    if os.path.exists(os.path.join(d, "FAILED")):
        return "FAILED"
    return "未完成"


summary = {}
md = []
md.append(f"# 汇总（{run}）\n")
md.append("## 各配置运行情况\n")
md.append("| 配置 | 状态 | 就绪耗时 | T0 正确性 | 预热覆盖 | warmup+测试耗时 | 日志错误数 | 总耗时 |")
md.append("|---|---|---|---|---|---|---|---|")
for c in cfgs:
    sm_p = os.path.join(base, c, "summary_meta.json")
    sm = json.load(open(sm_p)) if os.path.exists(sm_p) else {}
    errs = sm.get("log_errors")
    md.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
        LABEL[c], status(c),
        f"{sm['ready_s'] // 60} min" if "ready_s" in sm else "—",
        f"{sm['t0'][0]}/{sm['t0'][1]}" if "t0" in sm else "—",
        ("全部 engine 有计数" if sm.get("coverage_ok") else "**未全覆盖**") if sm else "—",
        f"{sm['bench_s'] / 60:.1f} min" if "bench_s" in sm else "—",
        sum(errs.values()) if errs else "—",
        f"{sm['total_s'] // 60} min" if "total_s" in sm else "—"))
md.append("")

for tid, title in TESTS:
    md.append(f"## {title}\n")
    md.append("每格为各轮的 均值 ± 标准差（只有 1 轮时标准差为 0，不代表没有波动）。每卡吞吐 = 输出吞吐 / 16。相对 AgRs：吞吐比、TPOT 比（>1 表示更慢）。\n")
    md.append("| 配置 | 轮数 | 输出吞吐 (tok/s) | 每卡 (tok/s) | TPOT 均值 (ms) | TPOT P99 (ms) | TTFT 均值 (ms) | ITL P99 (ms) | 失败 | 抢占 | 吞吐 / AgRs | TPOT / AgRs |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = {}
    for c in cfgs:
        rs = load_runs(c, tid)
        if not rs:
            continue
        rows[c] = dict(
            n=len(rs),
            tp=ms([r["output_throughput"] for r in rs]),
            tpg=ms([r["output_throughput"] / GPUS for r in rs]),
            tpot=ms([r["mean_tpot_ms"] for r in rs]),
            tpot99=ms([r["p99_tpot_ms"] for r in rs]),
            ttft=ms([r["mean_ttft_ms"] for r in rs]),
            itl99=ms([r["p99_itl_ms"] for r in rs]),
            failed=sum(r.get("failed", 0) for r in rs),
        )
    base_tp = rows.get("agrs", {}).get("tp")
    base_tpot = rows.get("agrs", {}).get("tpot")
    for c, r in rows.items():
        pre = sum(sum(m["preempt_delta"]) for m in meta(c) if m["test"] == tid)
        ratio_tp = f"{r['tp'][0] / base_tp[0]:.2f}" if base_tp and c != "agrs" else "—"
        ratio_tpot = f"{r['tpot'][0] / base_tpot[0]:.2f}" if base_tpot and c != "agrs" else "—"
        md.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            LABEL[c], r["n"], fmt(r["tp"]), fmt(r["tpg"]), fmt(r["tpot"], 1), fmt(r["tpot99"], 1),
            fmt(r["ttft"], 0), fmt(r["itl99"], 1), r["failed"], int(pre), ratio_tp, ratio_tpot))
    summary[tid] = {c: {k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items()} for c, r in rows.items()}
    md.append("")

# T0 对照
md.append("## T0：固定问题输出（温度 0）\n")
t0s = {}
for c in cfgs:
    p = os.path.join(base, c, "t0.json")
    if os.path.exists(p):
        t0s[c] = json.load(open(p))
if t0s:
    ref = t0s.get("agrs")
    md.append("| 配置 | 答对（含期望答案） | 与 AgRs 输出逐字相同 |")
    md.append("|---|---|---|")
    for c, r in t0s.items():
        same = "—" if (not ref or c == "agrs") else f"{sum(a['answer'] == b['answer'] for a, b in zip(r, ref))}/{len(r)}"
        md.append(f"| {LABEL[c]} | {sum(x['ok'] for x in r)}/{len(r)} | {same} |")
    md.append("")

# 分流与抢占
md.append("## 负载分流与抢占\n")
md.append("| 配置 | 各轮两个 Pod 的请求数比例（pod0 占比，范围） | 总抢占数 |")
md.append("|---|---|---|")
for c in cfgs:
    ms_ = meta(c)
    if not ms_:
        continue
    fr = [m["pod_success_delta"][0] / max(sum(m["pod_success_delta"]), 1) for m in ms_ if sum(m["pod_success_delta"]) > 0]
    pre = sum(sum(m["preempt_delta"]) for m in ms_)
    md.append(f"| {LABEL[c]} | {min(fr):.2f} – {max(fr):.2f} | {int(pre)} |" if fr else f"| {LABEL[c]} | — | {int(pre)} |")
md.append("")

open(os.path.join(base, "summary.md"), "w").write("\n".join(md))
json.dump(summary, open(os.path.join(base, "summary.json"), "w"), ensure_ascii=False, indent=1)
print("\n".join(md))
