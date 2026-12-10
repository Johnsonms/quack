"""QE 12-07: QuACK GEMM benchmark, one arm per process (the arm is whatever `quack` is first on PYTHONPATH).

Times each cell as a CUDA graph over rotating input copies larger than 3x L2 (cold L2), 5 replays, min kept,
reported in us per call. Checks the result against an fp32 torch reference first. Appends one JSON line per cell.

usage: qe_bench.py --arm NAME --kind KIND --out FILE.jsonl [--round R] [--ms 1,16,...] [--nk 4096x4096,...]
kinds: bf16 bf16_sk2 fp8 add act act_default mxfp8 nvfp4 w4a16 host
"""
import argparse, gc, json, math, os, sys, time
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True)
ap.add_argument("--kind", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--round", type=int, default=0)
ap.add_argument("--ms", default="1,16,128,1024,4096,16384")
ap.add_argument("--nk", default="4096x4096,14336x4096,4096x14336,6144x2048,2048x6144")
a = ap.parse_args()

import quack
from quack import gemm_interface as gi

dev = torch.device("cuda")
props = torch.cuda.get_device_properties(dev)
L2 = props.L2_cache_size
SM = f"{props.major}{props.minor}"
torch.manual_seed(0)


def rel_err(out, ref):
    out, ref = out.float(), ref.float()
    return ((out - ref).norm() / ref.norm().clamp_min(1e-12)).item()


def make_cell(kind, m, n, k):
    """Returns (fn(i) -> out, bytes per call, n_copies_hint, check() -> rel err)."""
    bf = torch.bfloat16
    if kind in ("bf16", "bf16_sk2", "add", "act", "act_default"):
        x = torch.randn(m, k, device=dev, dtype=bf) * 0.5
        w = torch.randn(n, k, device=dev, dtype=bf) * k**-0.5
        nbytes = (m * k + n * k + m * n) * 2
        if kind == "bf16":
            f = lambda X, W: gi.gemm(X, W.T, tuned=True)
            ref = lambda: x.float() @ w.float().T
        elif kind == "bf16_sk2":  # serial split-k 2 on the default config: exercises split-k scratch per call
            f = lambda X, W: gi.gemm(X, W.T, tuned=False, split_k=2)
            ref = lambda: x.float() @ w.float().T
        elif kind == "add":
            c = torch.randn(m, n, device=dev, dtype=bf)
            nbytes += m * n * 2
            f = lambda X, W: gi.gemm_add(X, W.T, c, tuned=True)
            ref = lambda: x.float() @ w.float().T + c.float()
        else:  # act: gate_up rows [gate; up] (N = 2 * intermediate), SwiGLU, as SGLang calls it
            tuned = kind == "act"
            f = lambda X, W: gi.gemm_act(X, W.T, activation="swiglu", store_preact=False,
                                         concat_layout=("B",), tuned=tuned)[1]
            def ref():
                y = x.float() @ w.float().T
                g, u = y[:, : n // 2], y[:, n // 2:]
                return torch.nn.functional.silu(g) * u
        return x, w, f, ref, nbytes
    if kind == "fp8":
        f8 = torch.float8_e4m3fn
        x = (torch.randn(m, k, device=dev) * 0.5).to(f8)
        w = (torch.randn(n, k, device=dev) * k**-0.5 * 8).to(f8)
        f = lambda X, W: gi.gemm(X, W.T, alpha=0.125, out_dtype=torch.bfloat16, tuned=True)
        ref = lambda: (x.float() @ w.float().T) * 0.125
        return x, w, f, ref, m * k + n * k + m * n * 2
    if kind in ("mxfp8", "nvfp4"):
        from quack.blockscaled.operand import BlockScaledOperand
        fmt = "mxfp8_e4m3" if kind == "mxfp8" else "nvfp4"
        x0 = torch.randn(m, k, device=dev, dtype=torch.bfloat16) * 0.5
        w0 = torch.randn(n, k, device=dev, dtype=torch.bfloat16) * k**-0.5
        x = BlockScaledOperand.quantize(x0, fmt)
        w = BlockScaledOperand.quantize(w0, fmt)
        f = lambda X, W: gi.gemm(X, W.mT, out_dtype=torch.bfloat16, tuned=True)
        ref = lambda: x.dequantize(torch.float32) @ w.dequantize(torch.float32).T
        eb = 1 if kind == "mxfp8" else 0.5
        return x, w, f, ref, int((m * k + n * k) * eb) + m * n * 2
    if kind == "w4a16":
        from quack.gemm_w4 import gemm_w4a16, prepare_w4_weight
        g = 128
        q = torch.randint(0, 16, (n, k), device=dev, dtype=torch.uint8)
        z = torch.randint(0, 16, (n, k // g), device=dev, dtype=torch.uint8)
        s = (torch.rand(n, k // g, device=dev) * 0.02 + 0.005).to(torch.bfloat16)
        blob, sf = prepare_w4_weight((q[:, 0::2] | (q[:, 1::2] << 4)).contiguous(), (s.contiguous(), z.contiguous()),
                                     wformat="int4awq")
        x = torch.randn(m, k, device=dev, dtype=torch.bfloat16) * 0.5
        wdq = (q.float() - z.float().repeat_interleave(g, 1)) * s.float().repeat_interleave(g, 1)
        f = lambda X, W: gemm_w4a16(X, W[0], W[1], wformat="int4awq", n_out=n)
        ref = lambda: x.float() @ wdq.T
        return x, (blob, sf), f, ref, m * k * 2 + n * k // 2 + m * n * 2
    raise SystemExit(f"bad kind {kind}")


def clone_like(t):
    if isinstance(t, tuple):
        return tuple(clone_like(e) for e in t)
    return t.clone()


def time_cell(x, w, f, nbytes):
    copies = max(2, min(64, math.ceil(3 * L2 / max(nbytes, 1))))
    xs = [x] + [clone_like(x) for _ in range(copies - 1)]
    ws = [w] + [clone_like(w) for _ in range(copies - 1)]
    for i in range(copies):  # warm every copy eagerly (autotune / compile happen on the first call)
        f(xs[i], ws[i])
    torch.cuda.synchronize()
    reps = max(1, 32 // copies) * copies
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        f(xs[0], ws[0])
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for r in range(reps):
            f(xs[r % copies], ws[r % copies])
    graph.replay(); torch.cuda.synchronize()
    best = float("inf")
    for _ in range(5):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); graph.replay(); e1.record(); torch.cuda.synchronize()
        best = min(best, e0.elapsed_time(e1) * 1e3 / reps)
    return best, copies


def host_us(kind, m, n, k, calls=400):
    """Eager us/call with no sync in the loop (host overhead dominates at small M)."""
    x, w, f, _, _ = make_cell(kind, m, n, k)
    for _ in range(20):
        f(x, w)
    torch.cuda.synchronize()
    gc.collect()
    gc.disable()  # a collection over setup leftovers inside the window adds ~3 us/call
    try:
        t0 = time.perf_counter()
        for _ in range(calls):
            f(x, w)
        t1 = time.perf_counter()
    finally:
        gc.enable()
    torch.cuda.synchronize()
    return (t1 - t0) * 1e6 / calls


meta = dict(arm=a.arm, round=a.round, sm=SM, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), quack=os.path.dirname(quack.__file__),
            torch=torch.__version__)
with open(a.out, "a") as fo:
    if a.kind == "host":
        for kind in ("bf16", "act_default"):
            for m in (1, 16):
                us = host_us(kind, m, 4096 * (2 if kind.startswith("act") else 1), 4096)
                fo.write(json.dumps(dict(meta, kind="host_" + kind, m=m, n=4096, k=4096, us=us)) + "\n"); fo.flush()
        sys.exit(0)
    ms = [int(v) for v in a.ms.split(",")]
    nks = [tuple(int(v) for v in s.split("x")) for s in a.nk.split(",")]
    for n, k in nks:
        for m in ms:
            rec = dict(meta, kind=a.kind, m=m, n=n, k=k)
            try:
                x, w, f, ref, nbytes = make_cell(a.kind, m, n, k)
                rec["rel_err"] = rel_err(f(x, w), ref())
                rec["us"], rec["copies"] = time_cell(x, w, f, nbytes)
                del x, w
            except Exception as e:  # record and move on; an unsupported cell must not kill the sweep
                rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            torch.cuda.empty_cache()
            fo.write(json.dumps(rec) + "\n"); fo.flush()
