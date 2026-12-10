import pytest
import torch

from quack.autotuner import AutotuneConfig, _gpu_warmup


def test_autotune_config_supports_multi_kwarg_hash_and_equality():
    config_a = AutotuneConfig(block_m=128, num_warps=4)
    config_b = AutotuneConfig(block_m=128, num_warps=4)
    config_c = AutotuneConfig(block_m=64, num_warps=4)

    assert config_a == config_b
    assert hash(config_a) == hash(config_b)
    assert config_a != config_c

    timings = {config_a: 1.25, config_c: 2.5}
    assert timings[config_b] == 1.25
    assert len({config_a, config_b, config_c}) == 2


def test_tuning_results_go_to_their_own_cache_dir(monkeypatch, tmp_path):
    """Tuning results land under QUACK_AUTOTUNE_CACHE_DIR when it is set,
    else under QUACK_CACHE_DIR. CI shares the kernel cache (QUACK_CACHE_DIR)
    between machines but keeps tuning results per run: they are written
    without the kernel cache's per-key locks, by renaming over existing files,
    which concurrent readers on shared storage can see as missing."""
    from pathlib import Path

    from quack.autotuner import FileCacheManager

    kernels, tuning = tmp_path / "kernels", tmp_path / "tuning"
    monkeypatch.setenv("QUACK_CACHE_DIR", str(kernels))
    monkeypatch.delenv("QUACK_AUTOTUNE_CACHE_DIR", raising=False)
    assert Path(FileCacheManager("K1").put("{}", "t.autotune.json")).parent == kernels / "K1"

    monkeypatch.setenv("QUACK_AUTOTUNE_CACHE_DIR", str(tuning))
    path = Path(FileCacheManager("K2").put("{}", "t.autotune.json"))
    assert path.parent == tuning / "K2" and path.read_text() == "{}"
    assert not (kernels / "K2").exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("device_index", [0, 1])
def test_gpu_warmup_preserves_rng(device_index):
    if device_index >= torch.cuda.device_count():
        pytest.skip("The nondefault-device case requires two visible GPUs")
    device = torch.device("cuda", device_index)
    devices = list(range(torch.cuda.device_count()))
    with torch.cuda.device(device), torch.random.fork_rng(devices=devices):
        torch.cuda.manual_seed_all(123)
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all()
        reference_generator = torch.Generator(device=device)
        reference_generator.set_state(cuda_rng[device_index])
        expected = torch.randn(64, device=device, generator=reference_generator)

        _gpu_warmup(duration_ms=2)

        assert torch.equal(torch.get_rng_state(), cpu_rng)
        for before, after in zip(cuda_rng, torch.cuda.get_rng_state_all()):
            assert torch.equal(before, after)
        torch.testing.assert_close(torch.randn(64, device=device), expected, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Bench loop: defer-and-retry over configs via the async compile pool
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="_gpu_warmup needs a GPU")
def test_autotune_bench_loop_defers_and_retries(monkeypatch):
    """A config whose kernel raises CompilePending is rotated to the back and
    retried once its sha polls done; all configs end up benchmarked exactly
    as if they had been warm.

    This encodes the compile-only rip-out contract: the autotuner no longer
    precompiles via fake tensors — the bench loop discovers cold keys with
    the real tensors in-process and overlaps compilation via the pool.
    """
    from quack.autotuner import Autotuner, AutotuneConfig
    from quack.cache import async_compile
    from quack.cache.async_compile import CompilePending

    class _StubPool:
        """poll() reports 'pending' once per sha, then 'done'."""

        def __init__(self):
            self.polls = {}

        def poll(self, sha):
            n = self.polls.get(sha, 0) + 1
            self.polls[sha] = n
            return ("pending" if n == 1 else "done"), None

    stub = _StubPool()
    monkeypatch.setattr(async_compile, "_active_pool", stub)

    bench_order = []
    raised_once = set()

    def kernel(x, block: int = 0):
        # config block=1 is "cold": its first invocation defers.
        if block == 1 and 1 not in raised_once:
            raised_once.add(1)
            raise CompilePending("f" * 64, "fake._compile_kernel")
        bench_order.append(block)

    def do_bench(fn, quantiles=None, **kw):
        fn()
        return [1.0 + bench_order[-1], 1.0, 1.0]  # block=0 fastest

    tuner = Autotuner(
        kernel,
        key=[],
        configs=[AutotuneConfig(block=b) for b in (0, 1, 2)],
        do_bench=do_bench,
    )
    import torch

    x = torch.empty(4, device="cuda")
    tuner(x)

    # Bench order: block=1 deferred, so it benched AFTER block 2 (exactly
    # once). The trailing 0 is __call__'s real invocation with the winner.
    assert bench_order == [0, 2, 1, 0], bench_order
    assert stub.polls == {"f" * 64: 2}  # one rotation, one release
    assert len(tuner.configs_timings) == 3
    best = tuner.cache[next(iter(tuner.cache))]
    assert best.kwargs["block"] == 0  # timings intact despite the deferral


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="_gpu_warmup needs a GPU")
def test_autotune_wedged_pool_falls_back_in_process(monkeypatch):
    """A sha that never resolves must not hang the sweep: past the attempt
    cap the config is benched with the pool suppressed (in-process compile),
    so autotuning always terminates.
    """
    import quack.autotuner as at
    from quack.autotuner import Autotuner, AutotuneConfig
    from quack.cache import async_compile
    from quack.cache.async_compile import CompilePending, get_active_pool

    class _WedgedPool:
        def poll(self, sha):
            return "pending", None  # never completes

    monkeypatch.setattr(async_compile, "_active_pool", _WedgedPool())
    monkeypatch.setattr(at, "_POOL_WEDGE_TIMEOUT_S", 0.2)

    benched = []

    def kernel(x, block: int = 0):
        # Defer as long as a pool is visible; succeed once suppressed.
        if block == 1 and get_active_pool() is not None:
            raise CompilePending("e" * 64, "fake._compile_kernel")
        benched.append(block)

    tuner = Autotuner(
        kernel,
        key=[],
        configs=[AutotuneConfig(block=b) for b in (0, 1)],
        do_bench=lambda fn, quantiles=None, **kw: (fn(), [1.0, 1.0, 1.0])[1],
    )
    import torch

    tuner(torch.empty(4, device="cuda"))
    assert benched.count(1) == 1  # eventually ran, via suppress_pool
    assert len(tuner.configs_timings) == 2


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="requires CUDA")
def test_autotuning_does_not_pollute_selective_checkpoint_cache():
    import torch
    from torch.utils.checkpoint import (
        CheckpointPolicy,
        checkpoint,
        create_selective_checkpoint_contexts,
    )

    from quack.autotuner import Autotuner

    def matmul(a, b, block=0):
        return a @ b

    tuner = Autotuner(
        matmul,
        key=[],
        configs=[AutotuneConfig(block=0), AutotuneConfig(block=1)],
    )
    saved_matmuls = []

    def policy(context, op, *args, **kwargs):
        if op == torch.ops.aten.mm.default:
            if not context.is_recompute:
                saved_matmuls.append(tuple(args[0].shape))
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    a = torch.randn(32, 32, device="cuda", requires_grad=True)
    b = torch.randn(32, 32, device="cuda", requires_grad=True)
    expected = a @ b
    expected_grads = torch.autograd.grad(expected.sum(), (a, b))
    actual = checkpoint(
        tuner,
        a,
        b,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(policy),
    )
    assert saved_matmuls == [(32, 32)]
    actual_grads = torch.autograd.grad(actual.sum(), (a, b))
    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs a GPU")
def test_bench_capture_tolerates_cuda_calls_from_another_thread():
    """Autotuning can start inside a training loop whose DataLoader pin-memory thread keeps
    making CUDA calls. The timing graph capture must not make those calls fail."""
    import threading

    import torch

    from quack.bench.bench_utils import bench_cuda_graph_l2_rotate

    x = torch.randn(1024, 1024, device="cuda")
    arg_sets, kwarg_sets = [(x.clone(),) for _ in range(4)], [{} for _ in range(4)]
    # Handshake with the side thread once graph capture is actually open so its CUDA
    # calls are guaranteed to overlap capture. A free-running background loop misses the
    # ~1-2 ms capture window (vs ~150 ms of replay) and false-passes even in global mode.
    in_capture, worker_done = threading.Event(), threading.Event()
    captured = False
    errors = []

    def pin_and_copy():
        side = torch.cuda.Stream()
        in_capture.wait()
        if not captured:
            return
        try:
            host = torch.empty(1 << 20, dtype=torch.uint8).pin_memory()
            with torch.cuda.stream(side):
                host.to("cuda", non_blocking=True)
            side.synchronize()
        except Exception as e:  # reported by the main thread below
            errors.append(e)
        finally:
            worker_done.set()

    def fn(a):
        nonlocal captured
        if torch.cuda.is_current_stream_capturing() and not captured:
            captured = True
            in_capture.set()
            assert worker_done.wait(timeout=10.0), "side thread timed out during capture"
        return a.mul_(1.0)

    worker = threading.Thread(target=pin_and_copy)
    worker.start()
    try:
        ms = bench_cuda_graph_l2_rotate(fn, arg_sets, kwarg_sets, warmup=1.0, rep=1.0)
    finally:
        in_capture.set()
        worker.join(timeout=10.0)
    assert captured, "bench_cuda_graph_l2_rotate never entered CUDA graph capture"
    assert not errors, f"the side thread failed during graph capture: {errors[0]}"
    assert ms > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="_gpu_warmup needs a GPU")
def test_autotune_shared_tuner_across_threads():
    """Tuners are module-level and shared by threads. A warm call on one thread
    must not break a sweep running on another (it used to clear ``self.nargs``:
    TypeError), and two sweeps on one tuner must run one after the other (they
    share the per-call state on ``self``)."""
    import threading

    from quack.autotuner import Autotuner, AutotuneConfig

    in_sweep, release = threading.Event(), threading.Event()
    arrived = threading.Event()  # "other" reached the sweep lock (or, without one, its bench)
    benched = []  # (thread name, numel) per bench

    def kernel(x, block: int = 0):
        pass

    def bench(fn, quantiles=None, **kw):
        fn()
        name = threading.current_thread().name
        benched.append((name, tuner.nargs["x"].numel()))
        if name == "other":
            arrived.set()
        if name == "cold" and not in_sweep.is_set():
            in_sweep.set()
            assert release.wait(30)
        return [1.0, 1.0, 1.0]

    tuner = Autotuner(
        kernel, key=[], configs=[AutotuneConfig(block=b) for b in (0, 1, 2)], do_bench=bench
    )

    class _SpyLock:
        def __init__(self, lock):
            self._lock = lock

        def __enter__(self):
            if threading.current_thread().name == "other":
                arrived.set()
            return self._lock.__enter__()

        def __exit__(self, *exc):
            return self._lock.__exit__(*exc)

    tuner._tune_lock = _SpyLock(getattr(tuner, "_tune_lock", threading.RLock()))
    warm_x, cold_x, other_x = (torch.empty(n, device="cuda") for n in (4, 8, 16))
    tuner(warm_x)  # tunes the warm key on the main thread
    benched.clear()
    errors = []

    def run(x):
        try:
            tuner(x)
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))

    cold = threading.Thread(target=run, args=(cold_x,), name="cold")
    other = threading.Thread(target=run, args=(other_x,), name="other")
    cold.start()
    try:
        assert in_sweep.wait(30)
        tuner(warm_x)  # warm call while "cold" is mid-sweep
        other.start()  # a second sweep on the same tuner
        assert arrived.wait(30)
    finally:
        release.set()
    cold.join(30)
    other.join(30)

    assert errors == []
    # "other" was at the lock while "cold" was mid-sweep; its sweep ran after.
    assert benched == [("cold", 8)] * 3 + [("other", 16)] * 3
    assert len(tuner.cache) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="_gpu_warmup needs a GPU")
def test_autotune_oom_sweep_is_not_persisted(monkeypatch, tmp_path):
    """A sweep in which a config ran out of memory (another process may have held
    it) is used by this process only, so the next process benches again. A config
    that fails by design (any other error) still gives a persisted sweep."""
    from quack.autotuner import Autotuner, AutotuneConfig

    monkeypatch.setenv("QUACK_AUTOTUNE_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("QUACK_FORCE_CACHE_UPDATE", raising=False)
    state = {"error": None, "benched": []}

    def kernel(x, block: int = 0):
        if block == 0 and state["error"] is not None:
            raise state["error"]

    def run_sweep(error):  # a fresh tuner stands in for a new process
        state["error"], state["benched"] = error, []

        def bench(fn, quantiles=None, **kw):
            fn()
            state["benched"].append(tuner.nargs is not None)
            return [1.0 if len(state["benched"]) == 1 else 2.0] * 3  # block=0 is the fast one

        tuner = Autotuner(
            kernel,
            key=[],
            configs=[AutotuneConfig(block=b) for b in (0, 1)],
            do_bench=bench,
            cache_results=True,
        )
        tuner(torch.empty(4, device="cuda"))
        return tuner.cache[next(iter(tuner.cache))].kwargs["block"], len(state["benched"])

    files = lambda: list(tmp_path.rglob("*.autotune.json"))  # noqa: E731

    assert run_sweep(torch.cuda.OutOfMemoryError("CUDA out of memory")) == (1, 1)
    assert not files()  # the OOM sweep was not written
    assert run_sweep(None) == (0, 2)  # benched again, block=0 wins
    assert len(files()) == 1

    files()[0].unlink()
    assert run_sweep(RuntimeError("smem overflow")) == (1, 1)
    assert len(files()) == 1  # a by-design failure is persisted ...
    assert run_sweep(None) == (1, 0)  # ... and loaded without a sweep


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two visible GPUs")
def test_autotune_sweep_runs_on_the_inputs_device(monkeypatch):
    """Warm-up, L2 sizing, capture and timing use the current device. With inputs
    on cuda:1 and cuda:0 current, the sweep timed nothing (every candidate about
    0.05 us on a 29 us GEMM) and kept an arbitrary pick: it must run on cuda:1."""
    import quack.autotuner as at
    from quack.autotuner import Autotuner, AutotuneConfig

    seen = []
    warmup = at.gpu_thermal_warmup
    monkeypatch.setattr(
        at,
        "gpu_thermal_warmup",
        lambda *a, **k: (seen.append(("warmup", torch.cuda.current_device())), warmup(*a, **k)),
    )

    def kernel(x, block: int = 0):
        seen.append(("kernel", torch.cuda.current_device()))

    def bench(fn, quantiles=None, **kw):
        fn()
        return [1.0, 1.0, 1.0]

    tuner = Autotuner(
        kernel, key=[], configs=[AutotuneConfig(block=b) for b in (0, 1)], do_bench=bench
    )
    with torch.cuda.device(0):
        tuner(torch.empty(4, device="cuda:1"))
        assert torch.cuda.current_device() == 0  # restored after the sweep
    assert seen[0] == ("warmup", 1)
    assert {d for what, d in seen[1:-1]} == {1}  # every bench ran on cuda:1
