#!/usr/bin/env python3
"""multi-node 四种配置的顺序压测调度脚本（在 nuc 上运行，只依赖 python3 标准库和 kubectl）。

每个配置：部署 -> 等就绪 -> T0 冒烟/正确性 -> 预热（含覆盖检查）-> T1..T4 × 3 轮 -> 收集 -> 删除。
可断点续跑：已有 DONE / FAILED 标记的配置会跳过。

用法：
  python3 bench.py run --run run1 --configs agrs,hybrid,direct,dep8x2
  python3 bench.py status --run run1
"""
import argparse, datetime, gzip, hashlib, json, os, re, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # multi-node/
MODEL = "deepseek-ai/DeepSeek-V3"

# 配置表：yaml、Pod 名、Service 名、就绪时每个 Pod 的 "Application startup complete" 次数
CONFIGS = {
    "agrs":   dict(yaml="dep16-agrs.yaml", pods=["dep16-0", "dep16-1"], svc="dep16-api", startups=8, engines="join16"),
    "hybrid": dict(yaml="dep16-deepep-v2-hybrid.yaml", pods=["deepep-v2-dep16-0", "deepep-v2-dep16-1"], svc="deepep-v2-dep16-api", startups=8, engines="join16"),
    "direct": dict(yaml="dep16-deepep-v2-direct.yaml", pods=["deepep-v2-dep16-0", "deepep-v2-dep16-1"], svc="deepep-v2-dep16-api", startups=8, engines="join16"),
    "dep8x2": dict(yaml="dep8x2.yaml", pods=["dep8x2-0", "dep8x2-1"], svc="dep8x2-api", startups=1, engines="each8"),
}

# 测试项：(id, 输入长度, 输出长度, 请求数, 并发, [3 个 seed])
TESTS = [
    # (id, 输入, 输出, 请求数, 并发, 每轮的 seed 列表——列表长度 = 轮数)
    ("T1_w2_500x512_c1024", 500, 512, 2048, 1024, [331, 332, 333]),
    ("T2_p4096x256_c256",   4096, 256, 384,  256,  [351]),
]
BUDGET_S = 600   # warmup + 测试的目标上限（不含部署/T0），超过只记录告警
WARM_SHAPES = [500, 1000, 4096]   # 预热突发的输入长度（输出 8 个 token）

# T0：固定问题，温度 0，输出中应包含期望子串（不区分大小写）
T0_QA = [
    ("What is 17 * 23? Answer with just the number.", "391"),
    ("What is the capital of France? Answer with one word.", "paris"),
    ("How many days are in a leap year? Answer with just the number.", "366"),
    ("What is the chemical symbol for gold? Answer with one word.", "au"),
    ("What is 144 divided by 12? Answer with just the number.", "12"),
    ("Who wrote Romeo and Juliet? Answer with just the name.", "shakespeare"),
    ("What is the square root of 81? Answer with just the number.", "9"),
    ("Which planet is known as the Red Planet? Answer with one word.", "mars"),
    ("What is 2 to the power of 10? Answer with just the number.", "1024"),
    ("Translate 'thank you' to Spanish. Answer with one or two words.", "gracias"),
]


# ------------------------------------------------------------------ 工具
def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Ctx:
    def __init__(self, run):
        self.run = run
        self.base = os.path.join(ROOT, "results", run)
        os.makedirs(self.base, exist_ok=True)
        self.logf = open(os.path.join(self.base, "run.log"), "a")

    def log(self, msg):
        line = f"[{now()}] {msg}"
        print(line, flush=True)
        self.logf.write(line + "\n")
        self.logf.flush()

    def status(self, **kw):
        kw["updated"] = now()
        with open(os.path.join(self.base, "status.json"), "w") as f:
            json.dump(kw, f, ensure_ascii=False, indent=1)


def kube(args, timeout=None, input=None, check=True):
    p = subprocess.run(["kubectl"] + args, capture_output=True, text=True, timeout=timeout, input=input)
    if check and p.returncode != 0:
        raise RuntimeError(f"kubectl {' '.join(args)[:120]} failed: {p.stderr.strip()[:300]}")
    return p.stdout


def pods_now():
    out = kube(["get", "pods", "--no-headers"], check=False)
    return [l.split()[0] for l in out.splitlines() if l.strip()]


def pod_info():
    out = kube(["get", "pods", "-o",
                "jsonpath={range .items[*]}{.metadata.name} {.status.phase} {.status.containerStatuses[0].restartCount}{\"\\n\"}{end}"], check=False)
    return [l.split() for l in out.splitlines() if l.strip()]


def pod_logs(pod, tail=None):
    args = ["logs", pod] + (["--tail", str(tail)] if tail else [])
    return kube(args, check=False)


def wait_no_pods(ctx, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not pods_now():
            return
        time.sleep(5)
    raise RuntimeError(f"pods still present after {timeout}s: {pods_now()}")


# ------------------------------------------------------------------ 指标
def metrics(pod):
    txt = kube(["exec", pod, "--", "curl", "-s", "localhost:8000/metrics"], timeout=60, check=False)
    succ, pre = {}, 0.0
    for line in txt.splitlines():
        if line.startswith("vllm:request_success_total"):
            m = re.search(r'engine="(\d+)"', line)
            fr = re.search(r'finished_reason="(\w+)"', line)
            if not m or (fr and fr.group(1) in ("abort", "error")):
                continue
            succ[int(m.group(1))] = succ.get(int(m.group(1)), 0.0) + float(line.rsplit(" ", 1)[1])
        elif line.startswith("vllm:num_preemptions_total"):
            pre += float(line.rsplit(" ", 1)[1])
    return succ, pre


def coverage(cfg):
    """返回 (是否全覆盖, 缺失说明)。join16: 两个 Pod 的引擎并集应为 0..15；each8: 每个 Pod 都应有 0..7。"""
    spec = CONFIGS[cfg]
    ms = [metrics(p)[0] for p in spec["pods"]]
    missing = []
    if spec["engines"] == "join16":
        merged = {}
        for m in ms:
            for k, v in m.items():
                merged[k] = merged.get(k, 0) + v
        missing = [e for e in range(16) if merged.get(e, 0) <= 0]
        return not missing, f"missing engines {missing}"
    for i, m in enumerate(ms):
        miss = [e for e in range(8) if m.get(e, 0) <= 0]
        if miss:
            missing.append(f"pod{i}:{miss}")
    return not missing, f"missing {missing}"


# ------------------------------------------------------------------ 部署
def deploy(ctx, cfg, d):
    spec = CONFIGS[cfg]
    ypath = os.path.join(ROOT, spec["yaml"])
    shutil.copy(ypath, os.path.join(d, "config.yaml"))
    with open(ypath, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]
    ctx.log(f"[{cfg}] apply {spec['yaml']} (sha256 {sha})")
    kube(["apply", "-f", ypath])
    return sha


def wait_ready(ctx, cfg, timeout=3600):
    spec = CONFIGS[cfg]
    t0 = time.time()
    last = 0
    while time.time() - t0 < timeout:
        if LIVE:
            LIVE.ensure()
        info = pod_info()
        for name, phase, restarts in [(x[0], x[1], int(x[2]) if len(x) > 2 and x[2].isdigit() else 0) for x in info]:
            if restarts > 0 or phase in ("Failed", "Error"):
                raise RuntimeError(f"pod {name} phase={phase} restarts={restarts}")
        ok = len(info) == len(spec["pods"])
        if ok:
            for p in spec["pods"]:
                lg = pod_logs(p)
                if re.search(r"ILLEGAL_ADDRESS|Traceback", lg):
                    raise RuntimeError(f"error in log of {p}")
                if lg.count("Application startup complete") < spec["startups"]:
                    ok = False
        if ok:
            # 再确认 HTTP 可用
            for p in spec["pods"]:
                out = kube(["exec", p, "--", "curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "localhost:8000/v1/models"], check=False)
                if out.strip() != "200":
                    ok = False
        if ok:
            return time.time() - t0
        if time.time() - last > 300:
            ctx.log(f"[{cfg}] waiting ready... {int(time.time() - t0)}s")
            last = time.time()
        time.sleep(20)
    raise RuntimeError(f"not ready after {timeout}s")


def snapshot(ctx, cfg, d):
    spec = CONFIGS[cfg]
    with open(os.path.join(d, "nodes.txt"), "w") as f:
        f.write(kube(["get", "pods", "-o", "wide"], check=False))
    envs = {}
    for p in spec["pods"]:
        out = kube(["exec", p, "--", "bash", "-c",
                    "pid=$(pgrep -of 'vllm serve'); tr '\\0' '\\n' < /proc/$pid/environ | grep -E '^(NCCL|EP_|VLLM|GLOO|CUDA_CACHE|TRITON)' | sort; echo ---; ps -o args= -p $pid | head -c 1500"],
                   check=False)
        envs[p] = out
    with open(os.path.join(d, "env.txt"), "w") as f:
        for p, o in envs.items():
            f.write(f"## {p}\n{o}\n")


# ------------------------------------------------------------------ T0
def t0(ctx, cfg, d):
    spec = CONFIGS[cfg]
    url = f"http://{spec['svc']}:8000/v1/chat/completions"
    res = []
    for q, expect in T0_QA:
        payload = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": q}],
                              "temperature": 0, "max_tokens": 64})
        out = subprocess.run(["kubectl", "exec", "-i", spec["pods"][0], "--", "curl", "-s", "-m", "180", url,
                              "-H", "Content-Type: application/json", "-d", "@-"],
                             capture_output=True, text=True, input=payload).stdout
        try:
            text = json.loads(out)["choices"][0]["message"]["content"] or ""
        except Exception:
            text = f"<ERROR> {out[:200]}"
        res.append(dict(q=q, expect=expect, answer=text, ok=expect.lower() in text.lower()))
    with open(os.path.join(d, "t0.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    n_ok = sum(r["ok"] for r in res)
    ctx.log(f"[{cfg}] T0 correctness {n_ok}/{len(res)}")
    return n_ok, len(res)


# ------------------------------------------------------------------ 压测
def bench_cmd(spec, inlen, outlen, n, conc, seed, fname=None):
    c = (f"vllm bench serve --backend vllm --model {MODEL} --host {spec['svc']} --dataset-name random "
         f"--random-input-len {inlen} --random-output-len {outlen} --num-prompts {n} --request-rate 10000 "
         f"--ignore-eos --seed {seed}")
    if conc:
        c += f" --max-concurrency {conc}"
    if fname:
        c += f" --save-result --result-dir /tmp/bench --result-filename {fname}"
    return c


def run_bench(ctx, cfg, spec, inlen, outlen, n, conc, seed, fname, timeout=2700):
    cmd = "mkdir -p /tmp/bench; " + bench_cmd(spec, inlen, outlen, n, conc, seed, fname) + \
          " 2>&1 | grep -E 'Successful|Failed|Benchmark duration|Output token throughput|Mean TTFT|Mean TPOT|P99 TPOT|P99 ITL|Traceback|Error'"
    pr = subprocess.Popen(["kubectl", "exec", spec["pods"][0], "--", "bash", "-c", cmd],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0_ = time.time()
    while True:
        try:
            out, _ = pr.communicate(timeout=10)
            break
        except subprocess.TimeoutExpired:
            if LIVE:
                LIVE.ensure()
            try:
                check_pods_alive(spec)
            except Exception:
                pr.kill()
                raise
            if time.time() - t0_ > timeout:
                pr.kill()
                raise RuntimeError(f"bench timeout after {timeout}s")
    return out


def fetch_json(spec, fname, dest):
    txt = kube(["exec", spec["pods"][0], "--", "cat", f"/tmp/bench/{fname}"], timeout=120)
    with open(dest, "w") as f:
        f.write(txt)
    return json.loads(txt)


def warmup(ctx, cfg, d):
    spec = CONFIGS[cfg]
    wd = os.path.join(d, "warmup")
    os.makedirs(wd, exist_ok=True)
    cov_ok, cov_msg = False, ""
    for rnd in range(1, 3):
        for inl in WARM_SHAPES:
            ctx.log(f"[{cfg}] warmup round {rnd}: burst in={inl} n=128")
            run_bench(ctx, cfg, spec, inl, 8, 128, None, 700 + rnd, None, timeout=900)
        cov_ok, cov_msg = coverage(cfg)
        ctx.log(f"[{cfg}] coverage after round {rnd}: {'OK' if cov_ok else 'FAIL ' + cov_msg}")
        if cov_ok:
            break
    # 短的并发 1024 预热：把每个 rank 的 batch 推到稳态（覆盖 DeepEP 不同 batch 形状的 JIT），数据丢弃
    ctx.log(f"[{cfg}] warmup c1024 short run (500x128, n=2048), discarded")
    run_bench(ctx, cfg, spec, 500, 128, 2048, 1024, 300, "warm_c1024.json", timeout=900)
    try:
        fetch_json(spec, "warm_c1024.json", os.path.join(wd, "warm_c1024.json"))
    except Exception as e:
        ctx.log(f"[{cfg}] warn: could not fetch warm_c1024.json: {e}")
    with open(os.path.join(wd, "coverage.json"), "w") as f:
        json.dump(dict(ok=cov_ok, msg=cov_msg), f)
    return cov_ok


def tests(ctx, cfg, d, only=None):
    spec = CONFIGS[cfg]
    td = os.path.join(d, "tests")
    os.makedirs(td, exist_ok=True)
    meta_path = os.path.join(d, "runs.jsonl")
    for rep in range(max(len(t[5]) for t in TESTS)):  # rep-major
        for tid, inl, outl, n, c, seeds in TESTS:
            if rep >= len(seeds) or (only and not tid.startswith(only)):
                continue
            fname = f"{tid}_r{rep + 1}.json"
            dest = os.path.join(td, fname)
            if os.path.exists(dest):
                continue
            ctx.status(config=cfg, stage="tests", detail=f"{tid} rep {rep + 1}")
            before = [metrics(p) for p in spec["pods"]]
            t0_ = time.time()
            ctx.log(f"[{cfg}] run {tid} rep {rep + 1} (seed {seeds[rep]})")
            out = run_bench(ctx, cfg, spec, inl, outl, n, c, seeds[rep], fname)
            after = [metrics(p) for p in spec["pods"]]
            try:
                r = fetch_json(spec, fname, dest)
            except Exception as e:
                ctx.log(f"[{cfg}] ERROR fetching {fname}: {e}\n{out}")
                raise
            meta = dict(config=cfg, test=tid, rep=rep + 1, seed=seeds[rep], wall_s=round(time.time() - t0_, 1),
                        pod_success_delta=[round(sum(a[0].values()) - sum(b[0].values()), 1) for a, b in zip(after, before)],
                        preempt_delta=[round(a[1] - b[1], 1) for a, b in zip(after, before)],
                        completed=r.get("completed"), failed=r.get("failed"),
                        out_tok_s=round(r.get("output_throughput", 0), 1), tpot_ms=round(r.get("mean_tpot_ms", 0), 2),
                        finished=now())
            with open(meta_path, "a") as f:
                f.write(json.dumps(meta, ensure_ascii=False) + "\n")
            ctx.log(f"[{cfg}] -> {meta['out_tok_s']} tok/s, TPOT {meta['tpot_ms']} ms, failed {meta['failed']}, "
                    f"pod split {meta['pod_success_delta']}, preempt {meta['preempt_delta']}")
            time.sleep(10)


LIVE = None


class Live:
    """Pod 存在后才启动 `kubectl logs -f`，定期 ensure() 检查，断了就重启（首次 --tail=-1，之后 --tail=0）。"""

    def __init__(self, ctx, cfg, d):
        self.ctx, self.cfg = ctx, cfg
        self.ld = os.path.join(d, "logs")
        os.makedirs(self.ld, exist_ok=True)
        self.procs = {}   # pod -> (Popen, fout, ferr, 启动次数)

    def ensure(self):
        try:
            existing = set(pods_now())
        except Exception:
            return
        for p in CONFIGS[self.cfg]["pods"]:
            e = self.procs.get(p)
            if e and e[0].poll() is None:
                continue
            if p not in existing:
                continue
            n = e[3] if e else 0
            if e:
                self.ctx.log(f"[{self.cfg}] live-log streamer for {p} ended (rc={e[0].poll()}), restart #{n}")
                e[1].close(); e[2].close()
            fo = open(os.path.join(self.ld, f"live-{p}.log"), "ab")
            fe = open(os.path.join(self.ld, f"live-{p}.err"), "ab")
            pr = subprocess.Popen(["kubectl", "logs", "-f", p, "--tail=-1" if n == 0 else "--tail=0"],
                                  stdout=fo, stderr=fe, start_new_session=True)
            self.procs[p] = (pr, fo, fe, n + 1)

    def stop(self):
        for pr, fo, fe, _ in self.procs.values():
            try:
                os.killpg(pr.pid, 15)
            except Exception:
                pass
            fo.close(); fe.close()


def check_pods_alive(spec):
    """容器重启或 Pod 异常时抛出，让调度脚本立刻进入 diagnose（不要等到 exec 失败）。"""
    for name, phase, restarts in [(x[0], x[1], int(x[2]) if len(x) > 2 and x[2].isdigit() else 0) for x in pod_info()]:
        if restarts > 0 or phase not in ("Running", "Pending"):
            raise RuntimeError(f"pod {name} unhealthy: phase={phase} restarts={restarts}")


def diagnose(ctx, cfg, d):
    """失败时先保存现场（describe、事件、上一个容器的日志），再删除 workload。"""
    spec = CONFIGS[cfg]
    dd = os.path.join(d, "diag")
    os.makedirs(dd, exist_ok=True)
    for p in spec["pods"]:
        for name, args in (("describe", ["describe", "pod", p]), ("previous", ["logs", p, "--previous", "--tail=-1"])):
            try:
                out = kube(args, check=False, timeout=120)
            except Exception as e:
                out = f"error: {e}"
            with open(os.path.join(dd, f"{p}.{name}.txt"), "w") as f:
                f.write(out)
    with open(os.path.join(dd, "events.txt"), "w") as f:
        f.write(kube(["get", "events", "--sort-by=.lastTimestamp"], check=False))
    with open(os.path.join(dd, "pods.txt"), "w") as f:
        f.write(kube(["get", "pods", "-o", "wide"], check=False))


def collect_logs(ctx, cfg, d):
    spec = CONFIGS[cfg]
    ld = os.path.join(d, "logs")
    os.makedirs(ld, exist_ok=True)
    errs = {}
    for p in spec["pods"]:
        pr_ = subprocess.run(["kubectl", "logs", p], capture_output=True, text=True)
        lg = pr_.stdout
        if pr_.returncode != 0 or not lg:
            with open(os.path.join(ld, f"{p}.collect.err"), "w") as ef:
                ef.write(f"rc={pr_.returncode}\n{pr_.stderr}")
        with gzip.open(os.path.join(ld, f"{p}.log.gz"), "wt") as f:
            f.write(lg)
        errs[p] = len(re.findall(r"ILLEGAL|Traceback|ERROR", lg))
    with open(os.path.join(d, "log_errors.json"), "w") as f:
        json.dump(errs, f)
    return errs


def delete(ctx, cfg):
    spec = CONFIGS[cfg]
    ctx.log(f"[{cfg}] delete workload")
    kube(["delete", "-f", os.path.join(ROOT, spec["yaml"]), "--wait=true", "--ignore-not-found"], timeout=900, check=False)
    wait_no_pods(ctx)


# ------------------------------------------------------------------ 主流程
def run_config(ctx, cfg, only=None):
    d = os.path.join(ctx.base, cfg)
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, "DONE")) or os.path.exists(os.path.join(d, "FAILED")):
        ctx.log(f"[{cfg}] already DONE/FAILED, skip")
        return
    ctx.log(f"===== config {cfg} start =====")
    t_start = time.time()
    global LIVE
    live = LIVE = None
    try:
        if pods_now():
            ctx.log(f"[{cfg}] pods present: {pods_now()} -> delete everything first")
            for c2 in CONFIGS:
                kube(["delete", "-f", os.path.join(ROOT, CONFIGS[c2]["yaml"]), "--ignore-not-found", "--wait=true"], timeout=900, check=False)
            wait_no_pods(ctx)
        ctx.status(config=cfg, stage="deploy")
        sha = deploy(ctx, cfg, d)
        live = LIVE = Live(ctx, cfg, d)
        live.ensure()
        ctx.status(config=cfg, stage="wait_ready")
        ready_s = wait_ready(ctx, cfg)
        ctx.log(f"[{cfg}] ready after {int(ready_s)}s")
        snapshot(ctx, cfg, d)
        ctx.status(config=cfg, stage="t0")
        n_ok, n_all = t0(ctx, cfg, d)
        ctx.status(config=cfg, stage="warmup")
        t_bench = time.time()
        cov = warmup(ctx, cfg, d)
        tests(ctx, cfg, d, only)
        bench_s = int(time.time() - t_bench)
        ctx.log(f"[{cfg}] warmup+tests took {bench_s}s ({bench_s / 60:.1f} min)" + ("  **over budget**" if bench_s > BUDGET_S else ""))
        errs = collect_logs(ctx, cfg, d)
        with open(os.path.join(d, "summary_meta.json"), "w") as f:
            json.dump(dict(config=cfg, yaml=CONFIGS[cfg]["yaml"], sha256=sha, ready_s=int(ready_s), bench_s=bench_s, t0=[n_ok, n_all],
                           coverage_ok=cov, log_errors=errs, total_s=int(time.time() - t_start), finished=now()), f, indent=1)
        open(os.path.join(d, "DONE"), "w").write(now())
        ctx.log(f"===== config {cfg} DONE in {int((time.time() - t_start) / 60)} min, log errors {errs} =====")
    except Exception as e:
        ctx.log(f"[{cfg}] FAILED: {e}")
        try:
            diagnose(ctx, cfg, d)
            collect_logs(ctx, cfg, d)
        except Exception as e3:
            ctx.log(f"[{cfg}] WARN diagnose failed: {e3}")
        open(os.path.join(d, "FAILED"), "w").write(f"{now()}\n{e}\n")
    finally:
        if live:
            live.stop()
        LIVE = None
        try:
            delete(ctx, cfg)
        except Exception as e2:
            ctx.log(f"[{cfg}] WARN delete failed: {e2}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("--run", default="run1")
    ap.add_argument("--configs", default="agrs,hybrid,direct,dep8x2")
    ap.add_argument("--only", default=None, help="只跑某个测试，如 T1")
    ap.add_argument("--continue-on-fail", action="store_true", help="某个配置失败后继续跑下一个（默认：遇到失败就终止整个运行）")
    a = ap.parse_args()
    ctx = Ctx(a.run)
    if a.cmd == "status":
        print(open(os.path.join(ctx.base, "status.json")).read())
        return
    ctx.log(f"run {a.run}: configs {a.configs}")
    for cfg in a.configs.split(","):
        cfg = cfg.strip()
        run_config(ctx, cfg, a.only)
        if os.path.exists(os.path.join(ctx.base, cfg, "FAILED")) and not a.continue_on_fail:
            ctx.log(f"STOP: config {cfg} failed -> terminating the whole run (现场已保存在 {cfg}/diag 和 {cfg}/logs；用 --continue-on-fail 可改为继续)")
            open(os.path.join(ctx.base, "STOPPED_ON_FAILURE"), "w").write(f"{now()} {cfg}\n")
            ctx.status(stage="stopped_on_failure", config=cfg)
            return
    open(os.path.join(ctx.base, "ALL_DONE"), "w").write(now())
    ctx.status(stage="all_done")
    ctx.log("ALL DONE")


if __name__ == "__main__":
    main()
