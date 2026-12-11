# QuACK benchmark and test record: 72205bf → 9841cdb (2026-12-10)

**Status: complete** (all three machines, 2026-12-11). Summary and the fixes that came out of it: upstream issue 290.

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

## What is in
| machine | sweep | tests (target / baseline) | re-times |
|---|---|---|---|
| B200 | done: all kinds | 18480 passed, 743 skipped, 0 failed / 18296 passed, 661 skipped, 0 failed (bridge tests rerun with `ninja`: 43 passed, 1 failed) | 6 `act` cells, 7 dense cells, 2 pinned-config runs |
| B300 | done: all kinds | 18517 passed, 705 skipped, 1 failed / 18296 passed, 661 skipped, 0 failed | 2 `bf16_sk2` cells |
| H100 | done: `bf16`, `fp8`, `add`, `act`, `act_default`, `w4a16`, `bf16_sk2`, `host` | 18029 passed, 1057 skipped, 1 failed / 17913 passed, 910 skipped, 0 failed | 3 cells + 2 pinned-config runs |

- The one failing test (same on all three), `tests/test_torch_ffi.py::test_aoti_export_rmsnorm_in_process_dynamic`, is new in the range. It fails on torch 2.14.0 / 2.14.1 and passes on torch 2.15.0: before 2.15, AOTInductor cannot pass an empty `int[]` to a custom op. (The first B200 run skipped the C++ bridge tests for lack of `ninja`; rerun with it, the bridge file gives the same single failure.)
- No test that passes on the baseline fails on the target.

## Results (B200): complete
| kind | cells | target vs baseline, geomean of speed | cells slower in all 3 rounds |
|---|---|---|---|
| `bf16` | 30 | 0.981 | 0 |
| `fp8` | 30 | 0.989 | 0 |
| `add` | 30 | 1.050 | 1 |
| `bf16_sk2` | 30 | 0.995 | 0 |
| `act` (tuned) | 30 | 0.970 | 1 |
| `act_default` | 30 | 1.023 | 0 |
| `mxfp8` | 30 | 1.057 | 0 |
| `nvfp4` | 30 | 1.047 | 0 |
| host overhead, `gemm` / `gemm_act` | 2 / 2 | 0.997 / 1.027 | 0 |

Locked re-times (1500 MHz, 5 alternating rounds):

| cell | baseline → target | verdict |
|---|---|---|
| `act` M = 4096, 6144 × 2048 | 64.62 → 67.97 µs (+5.2 %) | slower, 5 of 5 |
| `add` M = 16384, 2048 × 6144 | 248.2 → 281.3 µs (+13 %) | slower, 5 of 5 |
| `add` M = 16384, 14336 × 4096 | 1295 → 1375 µs (+6 %) | slower, 5 of 5 |
| 5 other `act` cells, 4 `fp8` cells, `add` M = 1024, 6144 × 2048 | ratio 0.998–1.010 | flat, 0 of 5 |

- **All three are autotune picks, not kernel changes.** With each commit's pick pinned on both commits (`retime_locked_act_cfg_ab.jsonl`, `retime_locked_add_pin.jsonl`):
  - `act` cell: 256×192 cluster 2×1 runs at 64.7–64.8 µs (baseline) and 65.0–66.2 µs (target); 256×160 cluster 2×2 at 68.2–71.6 and 68.2–70.3 µs.
  - `add` 2048 × 6144: the baseline's pick (256×256, cluster 2×2) runs at 264–268 µs on both commits; the target's pick (cluster 4×2) at 284–306 µs on both.
  - `add` 14336 × 4096: both picks (256×256 cluster 4×2; 256×512 cluster 2×1) run at 1345–1406 µs on both commits. Run-to-run spread at this size is several percent.
- **No code regression on B200.**
- Host overhead was measured while other sweeps ran on the machine.

## Results (B300): complete
| kind | cells | target vs baseline, geomean of speed | cells slower in all 3 rounds |
|---|---|---|---|
| `bf16` | 30 | 0.998 | 0 |
| `fp8` | 30 | 0.997 | 0 |
| `add` | 30 | 0.980 | 0 |
| `bf16_sk2` | 30 | 0.975 | 2 |
| `act` (tuned) | 30 | 1.031 | 0 |
| `act_default` | 30 | 1.005 | 0 |
| `mxfp8` | 30 | 1.054 | 0 |
| `nvfp4` | 30 | 1.045 | 0 |
| host overhead, `gemm` / `gemm_act` | 2 / 2 | 0.977 / 0.986 | 0 |

- The two flagged `bf16_sk2` cells (M = 16 and 128, 6144 × 2048) are within ±0.5 % at locked clocks, 0 of 5 rounds slower: not confirmed.
- **No code regression on B300.**
- The blockscaled search doubled in the range (112 candidates per key against 56): the cold first round of the `mxfp8` and `nvfp4` sweeps took 18 minutes against 9.4.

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

## Notes for discussion (measured, no PR)

- **D1. Autotune search cost and pick stability.** On H100 the top two candidates are within 1 % on 70–90 % of dense keys, and candidates are timed one after another with no repeat, so near-ties are decided by noise (the three cells above). On SM100 the blockscaled search doubled in the range (112 candidates per key against 56), and the cold first round of the MXFP8 sweep went from 9.4 to 18 minutes on B300.
- **D2. Bridge build requirements.** The C++ bridge is built at first use and needs `ninja`, a C++ compiler and a CUDA toolkit root. `pyproject.toml` declares none of them. When the build fails, the op falls back to Python with a warning and tries again in every new process. The flags are GCC / ld syntax; I could not test Windows.
- **D3. Plan identity and lifetime in the bridge.** The per-process nonce in the plan id means Inductor's FX graph cache never hits across processes. The plan table holds 16,384 entries and is never reclaimed; after that a new key raises `exceeded kMaxPlans` (strict mode) or falls back (auto mode).
- **D4. Autotune cache key.** The disk key is `sha256(version, tuning key, configs)`. `__version__` is 0.6.5 on both commits, so a cache tuned on older kernels is reused as is. The measured cost here was small (≤ 2.9 %).
- **D5. `gemm(tuned=True, m_bins=...)` host cost.** A warm call costs 84.6 µs of host time against 23.9 µs without `m_bins`, because the bucketed config is resolved again on every call. With varlen inputs, `m_bins` falls back to the default config with no warning.
- **D6. Smaller host-side items.** A warm `gemm()` call spends about 15 µs in Python above a 5.1 µs FFI + launch floor (three small changes save 2.4–2.6 µs). `gemm_w4a8` has no warm fast path. `gemm_add(out=C)` fuses in place only when `beta` is a Python float, and its two paths differ in speed and accuracy. The C++ lowering's SMEM formulas match the driver at all 17 points measured on H100, but the tests check them only against themselves.
