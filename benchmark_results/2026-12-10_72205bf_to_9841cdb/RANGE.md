# Commit range: 72205bf (last benchmark summary) → 9841cdb (target, upstream main on 2026-12-10)

23 commits; PR numbers where the commit names one. Direct pushes by the maintainer have none.

| commit | date (UTC+7) | author | subject |
|---|---|---|---|
| 986b981 | 12-08 23:04 | Tri Dao | [TorchFFI] Add generic C++ TORCH_LIBRARY -> TVM-FFI dispatch bridge and @cute_op(..., cpp=...) lowering |
| 561e245 | 12-08 23:19 | Tri Dao | [DSL] Defer quack.torch_ffi import via __getattr__ to keep quack.cache free of torch._dynamo |
| 3a775b2 | 12-08 11:47 | Luca Wehrstedt | [Gemm,Sm100] Drop the A/B smem stage mode with select instead of slice_ (#280) |
| 39083a5 | 12-09 01:17 | Tri Dao | [Gemm,Sm120] Support dense N-major fp8 B and unpack BlockScaledOperand in EpiMod.gemm_tuned |
| c4d0852 | 12-08 13:26 | Luca Wehrstedt | [Epilogue,Sm100] Fix N-folding reduce sinks on 64-row CTA tiles (#281) |
| feb26a7 | 12-09 02:42 | Tri Dao | [TorchFFI] Add C++ GEMM dispatch, simplify bridge, and support wait_pool under async-compile |
| 8bfb692 | 12-09 09:34 | Luca Wehrstedt | [Epilogue] Default epilogue: use the per-tile alpha/beta, not a reload per subtile (#287) |
| 0647179 | 12-10 14:34 | Tri Dao | [TransformA] Bit-plane dropout with PRMT sign-replication and LOP3 folding |
| 2779462 | 12-10 05:03 | Bastian Hagedorn | [Sync] Cluster-scope shared-memory mbarrier helpers and PipelineClusterAsync (#240) |
| 763511f | 12-10 18:16 | Tri Dao | [CI] Fix dropout async-compile-strict failure, enable C++ torch_ffi bridge in CI, and refresh Docker images |
| d2cc02d | 12-10 06:36 | Dan Saunders | fix(hadamard): fix SMEM swizzle shift for N=256, N=512, and N=8192 (#288) |
| beadbc6 | 12-10 18:41 | Tri Dao | [Sync,Sched] Guard CLC get_first_ctaid, fix drain sync_warp, and fence cp.async -> MMA |
| 15f7f9d | 12-10 19:13 | Tri Dao | [TorchFFI] Guard strict backward autocast tracing against Dynamo cleanup-hook leak |
| 84da836 | 12-10 20:32 | Tri Dao | [TransformA] 2-tile Philox RNG batching for SM90 cooperative bit-plane dropout |
| 9fb6cbc | 12-10 21:43 | Tri Dao | [TorchFFI,SM100] Materialize singleton-refined symbolic scalars and fix CI warnings |
| c760aed | 12-10 22:02 | Tri Dao | [Gemm,Sm100] Pre-fill OOB gather4 sAIdx with -1 in prefetch warp (#253) |
| f8b2931 | 12-10 22:09 | Tri Dao | [CrossEntropy] Read target logit from owning thread's SMEM to fix in-place dx=x race (#289) |
| 8896da9 | 12-10 22:11 | Tri Dao | [Autotune,Epilogue] Enable SM100/SM110 TMA gather4 in mod autotuning |
| 2f69953 | 12-10 10:39 | Feanor | Preserve CUDA RNG state during autotuning warmup (#219) |
| 4a7e59e | 12-10 10:51 | kujin66 | Add native Windows x64 and ARM64 compilation support (#246) |
| 9058b26 | 12-11 00:11 | Tri Dao | [TorchFFI,Softmax,TopK] Guard C++ plan lowering on per-CTA SMEM capacity |
| 4c5d8d6 | 12-10 12:18 | Fugoes | [Fix,SM100] Fix ColVecSelect bug when SM100 2-CTA tile_M=128 (#232) |
| 9841cdb | 12-11 00:57 | Driss Guessous | [GEMM] Support swap_ab for blockscaled GEMMs on SM100 (#233) |

```
 68 files changed, 8289 insertions(+), 1265 deletions(-)
```
