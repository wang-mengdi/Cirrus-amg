# JCP Revision Verification Suite

Reproducibility harness for Manuscript JCOMP-D-26-01232 revisions (executed on `jcp-revision`).

## Build Configuration

Configure precision via `xmake` (default is single precision, FP32):

```powershell
# Single precision (FP32, default)
xmake f --use_double=n
xmake build jcp_revision_tests

# Double precision (FP64)
xmake f --use_double=y
xmake build jcp_revision_tests
```

## Test Runner (`jcp_revision_tests`)

Run individual benchmark suites with:

```powershell
xmake run jcp_revision_tests --test <name> --out <output_dir> [--grid <filter>] [--section <filter>] [--allow-large] [--depth-max-lmax <N>]
```

Optional flags:

- `--grid <filter>` — Filter grid name in `laplacian`, `sinus`, `cutcell_accuracy`, `symmetry`, and `baselines`
- `--section <filter>` — Filter section in `diagnose_cutcell`
- `--allow-large` — Bypass the default 10 GB VRAM skip guards for larger GPUs (does not bypass the geometric `star_solid` `l0=5` guard)
- `--depth-max-lmax <N>` — Override maximum `lmax` in `--test depth` (default `8`)

Supported `--test` targets:

- `regress` — Regression and operator consistency checks
- `diagnose_cutcell` — Static cut-cell operator and divergence floor diagnosis
- `laplacian` — Cell-class partitioned Laplacian truncation test (FP64)
- `sinus` — Smooth sinusoidal Poisson convergence sweep (`athena_sin`)
- `symmetry` — Explicit COO leaf-operator assembly and preconditioner symmetry/linearity tests
- `baselines` — Within-framework coarse-operator ablations (`galerkin`, `fullface`, `sdf_rediscretized`)
- `krylov` — PCG vs. BiCGStab vs. FGMRES(20) and FAS vs. residual-correction ablations
- `depth` — Hierarchy depth sweep (`l0 = 2`, `lmax = 3..8`)
- `cutcell_accuracy` — Static cut-cell projection and sphere potential-flow velocity convergence
- `perf` — Solver phase breakdown, setup timings, and STREAM / kernel roofline timings
- `ncu_kernels` — Kernel warmup and launch sequence for profiler inspection

All large CSV, NPZ, and PDF outputs should be written outside Git (default `E:/JCP_26_Revision/results/...`).

## Analysis and Figure Scripts (`scripts/jcp_revision/`)

- `symmetric_part.py` — Computes extreme eigenvalues of `H = 0.5 * (A + A^T)` from exported COO NPZ files.
- `make_figs.py` — Regenerates the revised manuscript PGFPlots figures (`fig_laplacian.tex`, `fig_sinus_conv.tex`, `fig_potential_flow.tex`, `fig_static_krylov_res.tex`, `fig_roofline.tex`).
- `run_ncu.ps1` — Helper script for invoking Nsight Compute against `ncu_kernels`.
