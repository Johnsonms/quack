# QuACK benchmark and test record: 72205bf → 9841cdb (2026-12-10)

**Status: in progress.** This folder is filled as each machine finishes; a table below says what is in.

Follow-up to the last benchmark summary (upstream issue 279, which measured main `72205bf` against 0.6.5). This round measures everything merged since then.

| | commit |
|---|---|
| Baseline | `72205bf220f90b3c1cabfdb5fc35160469cb4891` (the commit the last summary measured) |
| Target | `9841cdb975331d4db22b7646f24fa3b98d6a6c03` (upstream main, 2026-12-10) |

23 commits in between: [RANGE.md](RANGE.md).

## Method
- **Machines:** B200 (SM100), B300 (SM103), H100 (SM90), 8 GPUs each. Baseline and target run on the same GPU of the same machine, on one venv (torch 2.14, CUDA 13, cutlass-dsl 4.8.1); each commit has its own autotune cache.
- **Workload** (`scripts/qe_bench.py`, unchanged from the last round):
  - kinds: `gemm` BF16 (`bf16`), FP8 e4m3 (`fp8`), `gemm_add` (`add`), `gemm_act` SwiGLU tuned (`act`) and `tuned=False` (`act_default`), `gemm(split_k=2)` (`bf16_sk2`); SM10x: `mxfp8`, `nvfp4`; SM90: `gemm_w4a16` (`w4a16`); eager host overhead (`host_*`, µs per call);
  - shapes: M ∈ {1, 16, 128, 1024, 4096, 16384} × (N, K) ∈ {4096², 14336×4096, 4096×14336, 6144×2048, 2048×6144}, 30 cells per kind;
  - each cell is checked against an fp32 reference, then timed as a CUDA graph over rotating input copies (cold L2), 5 replays, minimum kept, µs per call.
- **Sweep:** default clocks, 3 rounds, the two commits alternating per process (`scripts/qe2_run.sh`).
- **Confirmation:** a cell that is ≥ 3 % slower in all 3 rounds is re-timed alone at a locked SM clock (1500 MHz), 5 alternating rounds (`scripts/qe2_cell.sh`, `scripts/qe_locked.sh`). It counts as a regression only if it is ≥ 3 % slower in at least 4 of 5 rounds and the two commits still differ with the same config pinned.
- **Correctness:** the whole `tests/` tree on both commits (`scripts/qe2_tests.sh`), one xdist worker per GPU.

## Files per machine (`b200/`, `b300/`, `h100/`)
- `sweep_*.jsonl`: raw cells, one JSON line per (commit, round, cell).
- `summary.md`: geomean per kind (old µs / new µs; > 1 = target faster) and the cells slower in every round.
- `cells.md`: every cell: baseline µs, target µs, % change.
- `retime_locked_*.jsonl`: locked-clock re-times and pinned-config A/B runs.

## What is in so far
| machine | sweep | tests (target / baseline) | re-times |
|---|---|---|---|
| B200 | `bf16_sk2`, `act`, `act_default`, `mxfp8`, `nvfp4`, `host` done; `bf16`, `fp8`, `add` running | 18480 passed, 743 skipped, 0 failed / 18296 passed, 661 skipped, 0 failed | 6 `act` cells |
| B300 | running | 18517 passed, 705 skipped, 1 failed / 18296 passed, 661 skipped, 0 failed | – |
| H100 | done: `bf16`, `fp8`, `add`, `act`, `act_default`, `w4a16`, `bf16_sk2`, `host` | 18029 passed, 1057 skipped, 1 failed / 17913 passed, 910 skipped, 0 failed | 3 cells + 2 pinned-config runs |

- The one failing test on B300 and H100, `tests/test_torch_ffi.py::test_aoti_export_rmsnorm_in_process_dynamic`, is new in the range. It fails on torch 2.14.0 / 2.14.1 and passes on torch 2.15.0: before 2.15, AOTInductor cannot pass an empty `int[]` to a custom op. (The first B200 run skipped the C++ bridge tests for lack of `ninja`; rerun with it, the bridge file gives the same single failure.)
- No test that passes on the baseline fails on the target.

## Results so far (B200)
| kind | cells | target vs baseline, geomean of speed | cells slower in all 3 rounds |
|---|---|---|---|
| `bf16_sk2` | 30 | 0.995 | 0 |
| `act` (tuned) | 30 | 0.970 | 1 |
| `act_default` | 30 | 1.023 | 0 |
| `mxfp8` | 30 | 1.057 | 0 |
| `nvfp4` | 30 | 1.047 | 0 |
| host overhead, `gemm` / `gemm_act` | 2 / 2 | 0.997 / 1.027 | 0 |

- **The one flagged cell, `act` M = 4096, 6144 × 2048, is an autotune pick, not a kernel change.** Locked, 5 rounds: 64.62 → 67.97 µs (+5.2 %, 5 of 5). The baseline's tuner picks 256×192 with cluster 2×1, the target's picks 256×160 with cluster 2×2. With either config pinned on both commits the two are equal (64.7–64.8 vs 65.0–66.2 µs; 68.2–71.6 vs 68.2–70.3 µs).
- Five other `act` cells that moved by more than 10 % in single default-clock rounds are flat at locked clocks (ratio 0.998–1.010, 0 of 5 rounds slower).
- Host overhead was measured while other sweeps ran on the machine; it will be repeated on a quiet machine.

## Results (H100): complete
| kind | cells | target vs baseline, geomean of speed | cells slower in all 3 rounds |
|---|---|---|---|
| `bf16` | 30 | 0.984 | 1 |
| `fp8` | 30 | 0.999 | 0 |
| `add` | 30 | 0.992 | 2 |
| `act` (tuned) | 30 | 1.017 | 0 |
| `act_default` | 30 | 1.003 | 0 |
| `w4a16` | 30 | 0.994 | 0 |
| `bf16_sk2` | 30 | 1.008 | 0 |
| host overhead, `gemm` / `gemm_act` | 2 / 2 | 0.977 / 0.993 | 0 |

Locked re-times (1500 MHz, 5 alternating rounds) of the 3 flagged cells:

| cell | target / baseline per round | verdict |
|---|---|---|
| `add` M = 1024, 6144 × 2048 | 1.070–1.081 (41.5 → 44.5 µs) | slower, 5 of 5 |
| `add` M = 16384, 4096 × 4096 | 1.110–1.136 (about 707 → 797 µs) | slower, 5 of 5 |
| `bf16` M = 16384, 6144 × 2048 | 0.993–1.006 | flat |

- **Both `add` cells are autotune picks, not code changes.** The baseline's tuner picks a pingpong config (192×128 cluster 1×2 / 128×192 cluster 2×1, `swap_ab`), the target's picks 256×192 without pingpong, cluster 2×1. In each tuner's own sweep the two were ties (42.48 vs 42.51 µs; 809 vs 808 µs).
- With the same config pinned on both commits (`pin_*.jsonl`): ratio 0.994–1.006 and 0.999–1.005 for the first cell, 0.992–1.021 and 0.998–1.008 for the second. With the same code and the config changed: 1.069–1.082 and 1.113–1.143 on both commits.
- **No code regression on H100.** `gemm_w4a16` is unchanged against 72205bf; the small-M split-k cost reported in issue 279 is in both commits.
