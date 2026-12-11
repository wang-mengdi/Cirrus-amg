"""Post-process all JCP revision CSVs under E:\\JCP_26_Revision\\results
and generate LaTeX pgfplots figures/tables plus SUMMARY.md.
"""
import argparse
import csv
import math
from pathlib import Path


RESULTS_ROOT = Path(r"E:\JCP_26_Revision\results")


def load_csv(path: Path):
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln for ln in f if not ln.lstrip().startswith("#")]
    rows = []
    for r in csv.DictReader(lines):
        if None in r or any(v is None for v in r.values()):
            continue
        rows.append(r)
    return rows


def log2_fit(xs, ys):
    """Least-squares fit log2(y) = a + b * log2(x). Returns (b, a) or (nan, nan)."""
    pts = [(math.log2(x), math.log2(y)) for x, y in zip(xs, ys) if x > 0 and y > 0]
    if len(pts) < 2:
        return float("nan"), float("nan")
    n = len(pts)
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] * p[0] for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    denom = n * sxx - sx * sx
    if abs(denom) < 1e-15:
        return float("nan"), float("nan")
    b = (n * sxy - sx * sy) / denom
    a = (sy - b * sx) / n
    return b, a


def root_h(l0: int) -> float:
    return 1.0 / (8.0 * (2 ** l0))


def write_loglog_fig(
    out_path: Path,
    series: list,
    ylabel: str,
    caption: str,
    label: str,
    legend_pos: str = "south east",
):
    """Write a base-2 log-log pgfplots figure comparing error vs root cell size h."""
    lines = [
        r"\begin{figure}[!htbp]",
        r"\centering",
        r"\begin{tikzpicture}",
        r"\begin{loglogaxis}[",
        r"    width=0.68\textwidth,",
        r"    height=0.46\textwidth,",
        r"    log basis x={2},",
        r"    log basis y={2},",
        r"    xlabel={Root Cell Size $h_0$},",
        f"    ylabel={{{ylabel}}},",
        r"    grid=major,",
        f"    legend pos={legend_pos},",
        r"    legend style={font=\small},",
        r"]",
    ]
    for name, color, mark, pts, do_fit in series:
        if not pts:
            continue
        coords = " ".join(f"({h:.8e},{v:.8e})" for h, v in pts)
        if do_fit and len(pts) >= 2:
            slope, intercept = log2_fit([h for h, _ in pts], [v for _, v in pts])
            leg = f"{name} ({slope:.2f})"
            lines.append(rf"\addplot[color={color}, mark={mark}, thick] coordinates {{{coords}}};")
            lines.append(rf"\addlegendentry{{{leg}}}")
            h_min = min(h for h, _ in pts)
            h_max = max(h for h, _ in pts)
            y_min = 2 ** (intercept + slope * math.log2(h_min))
            y_max = 2 ** (intercept + slope * math.log2(h_max))
            lines.append(
                rf"\addplot[color={color}, dashed, thin, forget plot] coordinates {{({h_min:.8e},{y_min:.8e}) ({h_max:.8e},{y_max:.8e})}};"
            )
        else:
            lines.append(rf"\addplot[color={color}, mark={mark}, thick] coordinates {{{coords}}};")
            lines.append(rf"\addlegendentry{{{name}}}")
    lines += [
        r"\end{loglogaxis}",
        r"\end{tikzpicture}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\end{figure}",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_krylov_residual_fig(out_path: Path, kry_fp64: list, kry_fp32: list):
    """Write residual vs outer iteration plot for static star_solid 3-5."""
    def parse_hist(row):
        raw = row["history"].strip("[]")
        if not raw:
            return []
        return [float(x) for x in raw.split(";") if x]

    picks = []
    specs = [
        (kry_fp64, "staircase_orig", "pcg", "Staircase orig PCG (FP64)", "myblue", "*"),
        (kry_fp32, "static_solid", "pcg", "True cut PCG (FP32)", "black", "x"),
        (kry_fp64, "static_solid", "pcg", "True cut PCG (FP64)", "myred", "square*"),
        (kry_fp64, "static_solid", "bicgstab", "True cut BiCGStab (FP64)", "mygreen", "triangle*"),
        (kry_fp64, "static_solid", "fgmres", "True cut FGMRES(20) (FP64)", "mypurple", "diamond*"),
        (kry_fp64, "static_solid_l4", "pcg", r"True cut PCG $\nu{=}4$ (FP64)", "myyellow", "o"),
    ]
    for rows, prob, kry, name, color, mark in specs:
        match = [r for r in rows if r["problem"] == prob and r["grid"] == "star_solid" and r["l0"] == "3" and r["krylov"] == kry and r["status"] == "OK"]
        if match:
            picks.append((name, color, mark, parse_hist(match[0])))

    lines = [
        r"\begin{figure}[!htbp]",
        r"\centering",
        r"\begin{tikzpicture}",
        r"\begin{semilogyaxis}[",
        r"    width=0.72\textwidth,",
        r"    height=0.48\textwidth,",
        r"    xlabel={Outer iterations},",
        r"    ylabel={Relative Residual $\|r_k\|_2 / \|b\|_2$},",
        r"    grid=major,",
        r"    legend pos=north east,",
        r"    legend style={font=\small},",
        r"]",
    ]
    for name, color, mark, hist in picks:
        coords = " ".join(f"({i+1},{v:.6e})" for i, v in enumerate(hist))
        lines.append(rf"\addplot[color={color}, mark={mark}, thick] coordinates {{{coords}}};")
        lines.append(rf"\addlegendentry{{{name}}}")
    lines += [
        r"\end{semilogyaxis}",
        r"\end{tikzpicture}",
        r"\caption{Residual convergence on static \texttt{star\_solid} ($l_0=3, l_{\max}=5$): original staircased operator vs.\ true cut-cell operator across Krylov solvers and smoothing depth. Note that each outer BiCGStab iteration applies the preconditioner $\mathbf{M}^{-1}$ twice, whereas PCG and FGMRES(20) apply $\mathbf{M}^{-1}$ once per outer iteration.}",
        r"\label{fig:static-cutcell-krylov}",
        r"\end{figure}",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_roofline_fig(out_path: Path, kern_rows: list):
    """Write empirical FP32 roofline figure from perf_kernels.csv on RTX 3080."""
    stream_bw = float(kern_rows[0]["stream_gbps"]) if kern_rows else 677.04
    fp32_peak_gflops = 29800.0  # 29.8 TFLOP/s RTX 3080 FP32 boost
    ridge_ai = fp32_peak_gflops / stream_bw
    ai_min = 0.1
    ai_max = 128.0
    roof_coords = (
        f"({ai_min:.4f},{stream_bw * ai_min:.2f}) "
        f"({ridge_ai:.4f},{fp32_peak_gflops:.2f}) "
        f"({ai_max:.4f},{fp32_peak_gflops:.2f})"
    )

    styles = {
        "RBGS_one_color_Lmax": ("RBGS one-color", "myred", "o"),
        "RBGS_full_sweep_Lmax": ("RBGS full sweep", "myred", "*"),
        "MatVec_Leafs": ("MatVec (leafs)", "myblue", "square*"),
        "ResidualAndRestrict_Lmax": ("Residual + Restrict", "mygreen", "triangle*"),
        "Prolongate_Lmax": ("Prolongate", "mypurple", "diamond*"),
        "Dot_Leafs": ("Dot product", "myyellow", "pentagon*"),
        "AXPY_Leafs": ("AXPY", "mypink", "x"),
    }

    lines = [
        r"\begin{figure}[!htbp]",
        r"\centering",
        r"\begin{tikzpicture}",
        r"\begin{loglogaxis}[",
        r"    width=0.72\textwidth,",
        r"    height=0.48\textwidth,",
        r"    xlabel={Arithmetic Intensity (FLOP/byte)},",
        r"    ylabel={Performance (GFLOP/s)},",
        r"    xmin=0.1, xmax=128,",
        r"    ymin=40, ymax=50000,",
        r"    grid=major,",
        r"    legend pos=south east,",
        r"    legend style={font=\footnotesize},",
        r"]",
        rf"\addplot[color=black, thick] coordinates {{{roof_coords}}};",
        rf"\addlegendentry{{Roofline (STREAM {stream_bw:.0f} GB/s, 29.8 TFLOP/s)}}",
        rf"\addplot[color=black, dashed, thin, forget plot] coordinates {{({ridge_ai:.4f},40) ({ridge_ai:.4f},{fp32_peak_gflops:.2f})}};",
    ]
    for r in kern_rows:
        k = r["kernel"]
        if k == "RBGS_one_color_Lmax":
            continue
        label, col, mk = styles.get(k, (k.replace("_", r"\_"), "black", "*"))
        ai = float(r["ai_flop_per_byte"])
        gf = float(r["gflops"])
        lines.append(rf"\addplot[only marks, color={col}, mark={mk}, mark size=3pt] coordinates {{({ai:.4f},{gf:.2f})}};")
        lines.append(rf"\addlegendentry{{{label} ({gf:.1f} GFLOP/s)}}")
    lines += [
        r"\end{loglogaxis}",
        r"\end{tikzpicture}",
        r"\caption{Empirical FP32 roofline on an NVIDIA RTX 3080 (STREAM Copy bandwidth $677.04~\mathrm{GB/s}$, FP32 peak $29.8~\mathrm{TFLOP/s}$, ridge point $\approx 44~\mathrm{FLOP/byte}$). All six solver and Krylov kernels have arithmetic intensity $0.17$--$0.54~\mathrm{FLOP/byte}$ and lie deep in the memory-bandwidth-bound regime.}",
        r"\label{fig:roofline}",
        r"\end{figure}",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt_sci(v, digits=2):
    try:
        x = float(v)
        return f"{x:.{digits}e}"
    except Exception:
        return str(v)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default=str(RESULTS_ROOT))
    args = parser.parse_args()
    root = Path(args.results_root)
    tex_dir = root / "tex"
    tex_dir.mkdir(parents=True, exist_ok=True)

    # Load all datasets
    fp32_diag_p = root / "fp32" / "diagnose_cutcell" / "diagnose.csv"
    fp64_diag_p = root / "fp64" / "diagnose_cutcell" / "diagnose.csv"
    fp32_extra_p = root / "fp32" / "diagnose_cutcell" / "diagnose_extra.csv"
    fp64_extra_p = root / "fp64" / "diagnose_cutcell" / "diagnose_extra.csv"
    fp32_geom_p = root / "fp32" / "diagnose_cutcell" / "geometry.csv"
    fp64_d6_p = root / "fp64" / "diagnose_cutcell" / "d6_consistency.csv"

    fp32_lap_p = root / "fp32" / "laplacian" / "laplacian.csv"
    fp64_lap_p = root / "fp64" / "laplacian" / "laplacian.csv"
    fp32_sin_p = root / "fp32" / "sinus" / "sinus.csv"
    fp64_sin_p = root / "fp64" / "sinus" / "sinus.csv"
    fp32_sym_op_p = root / "fp32" / "symmetry" / "operator_symmetry.csv"
    fp32_sym_pre_p = root / "fp32" / "symmetry" / "precond_symmetry.csv"
    fp64_sym_op_p = root / "fp64" / "symmetry" / "operator_symmetry.csv"
    fp64_sym_pre_p = root / "fp64" / "symmetry" / "precond_symmetry.csv"
    fp32_kry_p = root / "fp32" / "krylov" / "krylov.csv"
    fp64_kry_p = root / "fp64" / "krylov" / "krylov.csv"
    fp32_base_p = root / "fp32" / "baselines" / "baselines.csv"
    fp32_base_star_p = root / "fp32" / "baselines_star" / "baselines.csv"
    fp32_base_plate_p = root / "fp32" / "baselines_plate" / "baselines.csv"
    fp32_depth_p = root / "fp32" / "depth" / "depth.csv"
    fp64_depth_p = root / "fp64" / "depth" / "depth.csv"
    fp32_cut_p = root / "fp32" / "cutcell_accuracy" / "cutcell_accuracy.csv"
    fp64_cut_p = root / "fp64" / "cutcell_accuracy" / "cutcell_accuracy.csv"
    fp32_pf_p = root / "fp32" / "cutcell_accuracy" / "potential_flow_sphere.csv"
    fp64_pf_p = root / "fp64" / "cutcell_accuracy" / "potential_flow_sphere.csv"
    fp32_t1_p = root / "fp32" / "perf" / "perf_table1.csv"
    fp32_cutperf_p = root / "fp32" / "perf" / "perf_phases_cutcell.csv"
    fp32_kern_p = root / "fp32" / "perf" / "perf_kernels.csv"
    fp32_setup_p = root / "fp32" / "perf" / "perf_setup.csv"
    sym_part_fp32_p = root / "symmetric_part.csv"
    sym_part_fp64_p = root / "symmetric_part_fp64.csv"

    fp64_lap = load_csv(fp64_lap_p)
    fp32_lap = load_csv(fp32_lap_p)
    fp64_sin = load_csv(fp64_sin_p)
    fp32_sin = load_csv(fp32_sin_p)
    fp32_cut = load_csv(fp32_cut_p)
    fp64_cut = load_csv(fp64_cut_p)
    fp32_pf = load_csv(fp32_pf_p)
    fp64_pf = load_csv(fp64_pf_p)
    fp32_kry = load_csv(fp32_kry_p)
    fp64_kry = load_csv(fp64_kry_p)
    fp32_base = (
        [r for r in load_csv(fp32_base_p) if r.get("grid") == "sphere_solid"]
        + load_csv(fp32_base_star_p)
        + load_csv(fp32_base_plate_p)
    )
    fp32_depth = load_csv(fp32_depth_p)
    fp64_depth = load_csv(fp64_depth_p)
    fp32_sym_op = load_csv(fp32_sym_op_p)
    fp32_sym_pre = load_csv(fp32_sym_pre_p)
    fp64_sym_op = load_csv(fp64_sym_op_p)
    fp64_sym_pre = load_csv(fp64_sym_pre_p)
    fp32_diag = load_csv(fp32_diag_p)
    fp64_diag = load_csv(fp64_diag_p)
    fp64_extra = load_csv(fp64_extra_p)
    fp32_extra = load_csv(fp32_extra_p)
    fp64_d6 = load_csv(fp64_d6_p)
    fp32_t1 = load_csv(fp32_t1_p)
    fp32_cutperf = load_csv(fp32_cutperf_p)
    fp32_kern = load_csv(fp32_kern_p)
    fp32_setup = load_csv(fp32_setup_p)
    sym_part32 = load_csv(sym_part_fp32_p)
    sym_part64 = load_csv(sym_part_fp64_p)

    # ------------------------------------------------------------------
    # Fig 7 (base-2 log-log, FP64 data): Laplacian truncation error by class
    # ------------------------------------------------------------------
    fig7_series = []
    for g, col, mk, label_g in [
        ("uniform", "myblue", "*", "uniform interior"),
        ("sphere_empty", "mygreen", "square*", "sphere interior"),
        ("star_empty", "mypurple", "triangle*", "star interior"),
        ("uniform", "myred", "o", "uniform boundary"),
        ("sphere_empty", "myyellow", "diamond*", "sphere T-junc"),
        ("star_empty", "mypink", "x", "star T-junc"),
    ]:
        if "interior" in label_g:
            metric = "rms_interior"
        elif "boundary" in label_g:
            metric = "rms_boundary"
        else:
            metric = "rms_tjunc"
        pts = sorted(
            [(root_h(int(r["l0"])), float(r[metric])) for r in fp64_lap if r["grid"] == g and int(r["l0"]) >= 2 and float(r.get(metric, 0)) > 0],
            key=lambda p: p[0],
        )
        if "T-junc" in label_g:
            leg_lbl = f"{label_g} ($\\mathcal{{O}}(1)$)"
        else:
            # Order between the two finest grids (pts[0] is finest h, pts[1] is next finest)
            finest_ord = math.log2(pts[1][1] / pts[0][1]) / math.log2(pts[1][0] / pts[0][0])
            leg_lbl = f"{label_g} ({finest_ord:.2f})"
        fig7_series.append((leg_lbl, col, mk, pts, False))
    write_loglog_fig(
        tex_dir / "fig7_laplacian_loglog.tex",
        fig7_series,
        r"Laplacian Truncation $\mathrm{RMS}_V$",
        r"FP64 Laplacian operator truncation error by cell class versus root cell size $h_0$ (base-2 log-log). Legend values give the observed convergence order between the two finest grids: deep interior cells achieve second-order accuracy ($1.98$ uniform, $1.88$ sphere, $1.85$ star), outer domain boundary-adjacent cells exhibit $\mathcal{O}(h)$ truncation ($0.99$) from one-sided analytical inhomogeneous Neumann fluxes, and T-junction cells remain $\mathcal{O}(1)$ in magnitude.",
        "fig:laplacian-error-vs-dx",
        "south east",
    )

    # ------------------------------------------------------------------
    # Fig 9 (base-2 log-log, FP64 + FP32 l0=5): Sinusoidal Poisson error
    # ------------------------------------------------------------------
    fig9_series = []
    for g, col, mk, label_g in [
        ("uniform", "black", "*", "uniform"),
        ("sphere_empty", "mygreen", "square*", "sphere"),
        ("star_empty", "myyellow", "triangle*", "star"),
    ]:
        pts_d = {int(r["l0"]): float(r["rms_global"]) for r in fp64_sin if r["grid"] == g and r["status"] == "OK" and int(r["l0"]) >= 2}
        # Append FP32 l0=5 where FP64 skipped for >10GB VRAM
        for r in fp32_sin:
            if r["grid"] == g and r["status"] == "OK" and int(r["l0"]) == 5 and 5 not in pts_d:
                pts_d[5] = float(r["rms_global"])
        pts = [(root_h(l0), pts_d[l0]) for l0 in sorted(pts_d)]
        fit_pts = [(h, v) for h, v in pts if round(-math.log2(8 * h)) >= 3]
        slope, _ = log2_fit([h for h, _ in fit_pts], [v for _, v in fit_pts])
        fig9_series.append((f"{label_g} (asymp {slope:.2f})", col, mk, pts, False))
    write_loglog_fig(
        tex_dir / "fig9_sinus_loglog.tex",
        fig9_series,
        r"Solution Error $\mathrm{RMS}_V$",
        r"Grid convergence of the sinusoidal Poisson test (base-2 log-log, FP64 throughout on the uniform grid; FP64 for $l_0 \le 4$ and FP32 at $l_0=5$ on adaptive grids). Legend values (``asymp'') report the least-squares slope in $\log_2$ space over the three finest grids ($l_0 \in \{3,4,5\}$).",
        "fig:athena-sin-grid-convergence",
        "south east",
    )

    # ------------------------------------------------------------------
    # Fig 12 (base-2 log-log): Potential flow band velocity error
    # ------------------------------------------------------------------
    pts_pf = sorted([(root_h(int(r["l0"])), float(r["vel_rms_band"])) for r in fp32_pf], key=lambda p: p[0])
    h_min_pf, h_max_pf = pts_pf[0][0], pts_pf[-1][0]
    ref_scale = 0.032  # cleanly places O(h) reference just below the curve
    fig12_lines = [
        r"\begin{figure}[!htbp]",
        r"\centering",
        r"\begin{tikzpicture}",
        r"\begin{loglogaxis}[",
        r"    width=0.68\textwidth,",
        r"    height=0.46\textwidth,",
        r"    log basis x={2},",
        r"    log basis y={2},",
        r"    xlabel={Root Cell Size $h_0$},",
        r"    ylabel={Near-Boundary Band Velocity Error $\mathrm{RMS}_V$},",
        r"    grid=major,",
        r"    legend pos=south east,",
        r"    legend style={font=\small},",
        r"]",
        r"\addplot[color=mypurple, mark=diamond*, thick] coordinates {" + " ".join(f"({h:.8e},{v:.8e})" for h, v in pts_pf) + r"};",
        r"\addlegendentry{potential flow band velocity (FP32)}",
        rf"\addplot[color=black, dashed, thick] coordinates {{({h_min_pf:.8e},{ref_scale * h_min_pf:.8e}) ({h_max_pf:.8e},{ref_scale * h_max_pf:.8e})}};",
        r"\addlegendentry{$\mathcal{O}(h_0)$ reference}",
        r"\end{loglogaxis}",
        r"\end{tikzpicture}",
        r"\caption{Cut-cell potential flow around a sphere: volume-weighted RMS velocity error in the near-boundary refinement band versus root cell size $h_0$ (base-2 log-log, FP32, PCG relative tolerance $10^{-8}$). The error exhibits first-order convergence consistent with piecewise-constant cut-cell interface apertures.}",
        r"\label{fig:cutcell-potential-flow}",
        r"\end{figure}",
    ]
    (tex_dir / "fig12_cutcell_potential_flow.tex").write_text("\n".join(fig12_lines) + "\n", encoding="utf-8")

    # Krylov residual curve plot and roofline plot
    write_krylov_residual_fig(tex_dir / "fig_static_krylov_res.tex", fp64_kry, fp32_kry)
    write_roofline_fig(tex_dir / "fig_roofline.tex", fp32_kern)

    # ------------------------------------------------------------------
    # Write SUMMARY.md
    # ------------------------------------------------------------------
    md = []
    md.append("# JCP Revision Numerical Experiments Summary\n")
    md.append("Hardware: NVIDIA RTX 3080 (10 GB VRAM, 760.3 GB/s theoretical peak DRAM BW, STREAM copy `677.04 GB/s`), CUDA 12.9.\n")

    # (i) Static cut-cell prominent section
    md.append("## Static cut-cell results: original submission used staircase operator\n")
    md.append("In `tests/SolverTests.cu`, `SolveLinearSystem` unconditionally called `solver.prepareTypesAndCoeffs(grid)` after `CreateLaplacianSystemWithSolidCut`, overwriting all `LEAF` and `GHOST` cut-cell face apertures with uniform staircased `-h`. With the fix (`prepare_coeffs = false`), the true cut-cell discrete operator is solved.\n")
    md.append("Source CSVs: `E:\\JCP_26_Revision\\results\\fp32\\diagnose_cutcell\\diagnose.csv`, `E:\\JCP_26_Revision\\results\\fp64\\diagnose_cutcell\\diagnose.csv`, `E:\\JCP_26_Revision\\results\\fp64\\krylov\\krylov.csv`.\n")
    md.append("| Precision | Case (`3-5`) | Variant | Krylov | `mu, omega, nu` | Outer iters | `M^-1` calls | `rel_res` | `div_rms` |")
    md.append("|---|---|---|---|---|---:|---:|---:|---:|")
    for prec_lbl, diag_rows in [("FP32", fp32_diag), ("FP64", fp64_diag)]:
        for g in ["star_solid", "sphere_solid"]:
            for r in diag_rows:
                if r["grid"] != g:
                    continue
                if r["section"] == "D1_staircase" or (
                    r["section"] == "D2_krylov" and r["mu"] == "2" and r["omega"] == "1.5"
                ):
                    it = int(r["iters"])
                    m_calls = it + 1 if r["krylov"] == "pcg" else (2 * it if r["krylov"] == "bicgstab" else it)
                    md.append(
                        f"| {prec_lbl} | `{g}` | `{r['operator']}` | `{r['krylov']}` | `2, 1.5, 2` | {it} | {m_calls} | {fmt_sci(r['rel_res'])} | {fmt_sci(r['div_rms'])} |"
                    )
    md.append("\nAlso see `krylov.csv` (`staircase_orig` vs `static_solid` vs `static_solid_l4` at `tol=1e-6` FP32 / `1e-10` FP64):\n")
    md.append("| Precision | Problem | Grid | `l0-lmax` | Krylov | Iters | `M^-1` calls | `rel_res` | Time (ms) |")
    md.append("|---|---|---|---|---|---:|---:|---:|---:|")
    for prec_lbl, krows in [("FP32", fp32_kry), ("FP64", fp64_kry)]:
        for r in krows:
            if r["problem"] in ("staircase_orig", "static_solid", "static_solid_l4") and r["l0"] in ("3", "4") and r["status"] == "OK":
                md.append(
                    f"| {prec_lbl} | `{r['problem']}` | `{r['grid']}` | `{r['l0']}-{r['lmax']}` | `{r['krylov']}` | {r['iters']} | {r['precond_apps']} | {fmt_sci(r['rel_res'])} | {r['median_ms']} |"
                )

    # (ii) D6 T-junction consistency floor
    md.append("\n## (ii) Cut-cell T-junction consistency floor (`D6`)\n")
    md.append("Source CSV: `E:\\JCP_26_Revision\\results\\fp64\\diagnose_cutcell\\d6_consistency.csv` (FP64, PCG `tol=1e-10`, `max=200`).\n")
    md.append("| Grid (`3-5`) | Cell class | Count | `\\|div\\| > 1e-10` | `rms_div` | `linf_div` |")
    md.append("|---|---|---:|---:|---:|---:|")
    for r in fp64_d6:
        md.append(f"| `{r['grid']}` | `{r['class']}` | {r['count']} | {r['count_gt_1e10']} | {fmt_sci(r['rms_div'])} | {fmt_sci(r['linf_div'])} |")
    md.append("\n100% of nonzero divergence cells on `star_solid 3-5` (`240` cells) lie inside `cut_tjunc` (`1,856` cells); all remaining `1,836,000` interior cells (`cut_other`, `tjunc_noncut`, `bulk`) and all `1,558,360` cells on `sphere_solid 3-5` (`0` `cut_tjunc` cells) reach `~1e-15` divergence.\n")

    # (iii) FAS vs correction-scheme equivalence (D3b)
    md.append("## (iii) FAS vs. residual-correction (`muCycle`) equivalence (`D3b`)\n")
    md.append("Source CSV: `E:\\JCP_26_Revision\\results\\fp64\\diagnose_cutcell\\diagnose_extra.csv` (`D3b_fasscale`, FP64).\n")
    md.append("| Grid (`3-5`) | `beta` | `mu` | Krylov | `fas` it (`M^-1`) [res] | `mucycle_fasscale` it (`M^-1`) [res] |")
    md.append("|---|---:|---:|---|---|---|")
    by_key = {(r["grid"], r["beta"], r["mu"], r["krylov"], r["precond"]): r for r in fp64_extra if r["section"] == "D3b_fasscale"}
    for g in ["sphere_empty", "star_solid", "sphere_solid"]:
        for b in ["1", "2"]:
            for mu in ["1", "2"]:
                for k in ["pcg", "bicgstab"]:
                    rf = by_key.get((g, b, mu, k, "fas"))
                    rm = by_key.get((g, b, mu, k, "mucycle_fasscale"))
                    if rf and rm:
                        mf = int(rf["iters"]) + 1 if k == "pcg" else 2 * int(rf["iters"])
                        mm = int(rm["iters"]) + 1 if k == "pcg" else 2 * int(rm["iters"])
                        md.append(f"| `{g}` | {b} | {mu} | `{k}` | {rf['iters']} ({mf}) [{fmt_sci(rf['rel_res'])}] | {rm['iters']} ({mm}) [{fmt_sci(rm['rel_res'])}] |")

    # (iv) FP32 FGMRES floor & (ix) FP32 vs FP64 floors
    md.append("\n## (iv) & (ix) FP32 `FGMRES(20)` floor and FP32 vs. FP64 precision floors\n")
    md.append("Source CSVs: `E:\\JCP_26_Revision\\results\\fp32\\diagnose_cutcell\\diagnose.csv`, `E:\\JCP_26_Revision\\results\\fp64\\diagnose_cutcell\\diagnose.csv`, `fp32/sinus/sinus.csv`, `fp64/laplacian/laplacian.csv`.\n")
    md.append("- On `star_solid 3-5` / `sphere_solid 3-5` (`mu=2, w=1.5`): FP32 `FGMRES(20)` stalls at a recomputed true-residual floor of `1.79e-4` / `1.75e-4` (`100` iters) when targeting `1e-8` (and `1.43e-4` / `1.15e-4` in `fp32/krylov/krylov.csv` at `tol=1e-6`), while FP64 `FGMRES(20)` converges to `7.94e-9` (`95` iters) / `7.32e-9` (`70` iters).\n")
    md.append("- On `sphere_empty 3-5` (`sinus`), FP32 `FGMRES(20)` stalls around `~8e-6` while FP64 `FGMRES(20)` converges in `9` iters to `9.58e-12` (`fp64/krylov/krylov.csv`). Thus **BiCGStab** is the primary non-symmetric Krylov baseline.\n")
    md.append("- In `laplacian`, FP32 `(b - Af)/h^3` suffers single-precision cancellation as `h -> 0` (`uniform` `rms_global`: `2.69e-3 -> 9.63e-4 -> 1.01e-3 -> 3.90e-3 -> 1.57e-2`); FP64 eliminates this cancellation (`2.69e-3 -> 9.32e-4 -> 3.27e-4 -> 1.15e-4 -> 4.07e-5`).\n")

    # (v) & (vii) Accuracy & orders
    md.append("## (v) & (vii) Discretization, Solution, and Cut-Cell Accuracy Orders\n")
    md.append("Source CSVs: `E:\\JCP_26_Revision\\results\\fp64\\laplacian\\laplacian.csv`, `E:\\JCP_26_Revision\\results\\fp64\\sinus\\sinus.csv`, `E:\\JCP_26_Revision\\results\\fp32\\sinus\\sinus.csv`, `E:\\JCP_26_Revision\\results\\fp32\\cutcell_accuracy\\cutcell_accuracy.csv`, `E:\\JCP_26_Revision\\results\\fp64\\cutcell_accuracy\\cutcell_accuracy.csv`, `E:\\JCP_26_Revision\\results\\fp32\\cutcell_accuracy\\potential_flow_sphere.csv`.\n")
    md.append("### FP64 Sinusoidal Poisson (`athena_sin`)\n")
    md.append("| Grid | `l0-lmax` | Iters | `rms_global` | Order (`rms_g`) | `rms_bulk` | `rms_tjunc` | `linf_global` |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for g in ["uniform", "sphere_empty", "star_empty"]:
        rows = [r for r in fp64_sin if r["grid"] == g and r["status"] == "OK"]
        for i, r in enumerate(rows):
            ord_s = "-" if i == 0 else f"{math.log2(float(rows[i-1]['rms_global'])/float(r['rms_global'])):.3f}"
            md.append(f"| `{g}` | `{r['l0']}-{r['lmax']}` | {r['iters']} | {fmt_sci(r['rms_global'],3)} | {ord_s} | {fmt_sci(r['rms_bulk'],3)} | {fmt_sci(r['rms_tjunc'],3)} | {fmt_sci(r['linf_global'],3)} |")
        if g != "uniform":
            r5 = [r for r in fp32_sin if r["grid"] == g and r["l0"] == "5" and r["status"] == "OK"]
            if r5 and rows:
                ord_s = f"{math.log2(float(rows[-1]['rms_global'])/float(r5[0]['rms_global'])):.3f} (FP32)"
                md.append(f"| `{g}` | `5-7` | {r5[0]['iters']} | {fmt_sci(r5[0]['rms_global'],3)} | {ord_s} | {fmt_sci(r5[0]['rms_bulk'],3)} | {fmt_sci(r5[0]['rms_tjunc'],3)} | {fmt_sci(r5[0]['linf_global'],3)} |")

    md.append("\n### Laplacian truncation by class (supraconvergence, FP64)\n")
    md.append("Source CSV: `E:\\JCP_26_Revision\\results\\fp64\\laplacian\\laplacian.csv`.\n")
    md.append("| Grid | `l0-lmax` | `rms_interior` | Order (`int`) | `rms_boundary` | Order (`bnd`) | `rms_tjunc` | `rms_global` |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for g in ["uniform", "sphere_empty", "star_empty"]:
        rows = [r for r in fp64_lap if r["grid"] == g]
        for i, r in enumerate(rows):
            oi = "-" if i == 0 else f"{math.log2(float(rows[i-1]['rms_interior'])/float(r['rms_interior'])):.3f}"
            ob = "-" if i == 0 else f"{math.log2(float(rows[i-1]['rms_boundary'])/float(r['rms_boundary'])):.3f}"
            md.append(f"| `{g}` | `{r['l0']}-{r['lmax']}` | {fmt_sci(r['rms_interior'],3)} | {oi} | {fmt_sci(r['rms_boundary'],3)} | {ob} | {fmt_sci(r['rms_tjunc'],3)} | {fmt_sci(r['rms_global'],3)} |")
    md.append("\n- Deep interior cells (`CLASS_BULK`) achieve second-order truncation convergence (**`1.85–2.00`**).\n")
    md.append("- Outer domain boundary-adjacent cells (`CLASS_BOUNDARY`) exhibit **`O(h)`** truncation (`order ~1.00`) due to one-sided analytical inhomogeneous Neumann boundary fluxes (contributing `O(h^{1.5})` to combined `rms_bulk` even on uniform grids).\n")
    md.append("- T-junction cells (`CLASS_TJUNC`) exhibit **`O(1)`** local flux-jump truncation (`~0.42–0.51`), while the global `rms_global` decreases as T-junction volume fraction shrinks and the PDE solution (`sinus`) recovers full **`O(h^2)` (`1.82–2.05`)** supraconvergence.\n")

    md.append("### Static Cut-Cell Divergence (`max_iters=300`) & Potential Flow Band Velocity\n")
    md.append("| Source | Grid | `l0-lmax` | Iters | `rel_res` | `rms_global` | `rms_bulk` | `rms_iface` |")
    md.append("|---|---|---|---:|---:|---:|---:|---:|")
    for src, rows in [("FP32", fp32_cut), ("FP64", fp64_cut)]:
        for r in rows:
            md.append(f"| {src} | `{r['grid']}` | `{r['l0']}-{r['lmax']}` | {r['iters']} | {fmt_sci(r['rel_res'])} | {fmt_sci(r['rms_global'])} | {fmt_sci(r['rms_bulk'])} | {fmt_sci(r['rms_iface'])} |")
    md.append("\nPotential flow around sphere (`E:\\JCP_26_Revision\\results\\fp32\\cutcell_accuracy\\potential_flow_sphere.csv` + `fp64`): `vel_rms_band` converges at ~1st order (`1.13e-3 -> 5.20e-4 -> 3.00e-4 -> 1.46e-4`), while `vel_linf_global` remains `~0.06` and PCG iters grow (`36 -> 56 -> 86 -> 139`).\n")

    # (v) Baselines, Symmetry, Depth
    md.append("## (v) Baselines Comparison\n")
    md.append("Source CSVs: `E:\\JCP_26_Revision\\results\\fp32\\baselines\\baselines.csv`, `fp32\\baselines_star\\baselines.csv`, `fp32\\baselines_plate\\baselines.csv`.\n")
    md.append("| Grid | `l0-lmax` | `mu` | Method | PCG it (`time ms`) | BiCGStab it (`time ms`) | FGMRES it (`time ms`) |")
    md.append("|---|---|---:|---|---|---|---|")
    b_map = {}
    for r in fp32_base:
        b_map[(r["grid"], r["l0"], r["lmax"], r["mu"], r["method"], r["krylov"])] = r
    def fmt_base_cell(row):
        if not row:
            return "-"
        if row["iters"] == "SINGULAR_COARSE":
            return f"`SINGULAR_COARSE` (cnt={row['matvec_diff']})"
        return f"{row['iters']} ({row['median_ms']})"
    for (g, l0, lmax, mu, meth) in sorted({(r["grid"], r["l0"], r["lmax"], r["mu"], r["method"]) for r in fp32_base}):
        c_p = b_map.get((g, l0, lmax, mu, meth, "pcg"))
        c_b = b_map.get((g, l0, lmax, mu, meth, "bicgstab"))
        c_f = b_map.get((g, l0, lmax, mu, meth, "fgmres"))
        md.append(f"| `{g}` | `{l0}-{lmax}` | {mu} | `{meth}` | {fmt_base_cell(c_p)} | {fmt_base_cell(c_b)} | {fmt_base_cell(c_f)} |")
    md.append("\n### Robustness & Memory Limits Observed\n")
    md.append("- (1) **`sdf_rediscretized` produces singular coarse operators on `star_solid`:** `28` `NONLEAF INTERIOR` cells at `3-5` and `36` at `4-6` have zero coarse diagonal (`diag <= 0`) because naive coarse SDF evaluation closes all 6 coarse faces of an active coarse cell whose fine children clip into fluid.\n")
    md.append("- (2) **Leaf cut-cell setup limit on `star_solid 5-7`:** exact `phi == 0` corner evaluations at level 7 trigger `CUDA_ASSERT: diag_coeff > 0`, so `star_solid` is capped at `4-6` (matching original `tests/main.cpp`).\n")
    md.append("- (3) **FP64 10 GB VRAM limits:** FP64 `sinus` and `laplacian` skip `l0=5` on adaptive grids (`sphere_empty`, `star_empty`) and FP64 `cutcell_accuracy` skips `l0=5` because double-precision tile storage exceeds 10 GB VRAM on RTX 3080.\n")

    md.append("## Symmetry, COO Assembly Validation, & Symmetric-Part Spectrum\n")
    md.append("Source CSVs: `E:\\JCP_26_Revision\\results\\fp32\\symmetry\\operator_symmetry.csv`, `fp64/symmetry/operator_symmetry.csv`, `precond_symmetry.csv`, `symmetric_part.csv`, `symmetric_part_fp64.csv`.\n")
    md.append("| Precision | Grid | `l0-lmax` | DOFs | `val_rel_err` | `fro_rel_asym` | `max_row_rel_asym` | `frac_asym_rows` | `dropped` |")
    md.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for src, rows in [("FP32", fp32_sym_op), ("FP64", fp64_sym_op)]:
        for r in rows:
            md.append(f"| {src} | `{r['grid']}` | `{r['l0']}-{r['lmax']}` | {r['num_dofs']} | {fmt_sci(r['validation_rel_err'])} | {fmt_sci(r['fro_rel_asym'])} | {fmt_sci(r['max_row_rel_asym'])} | {float(r['frac_asym_rows']):.4f} | {r['max_drop_count']} |")
    md.append("\nPreconditioner symmetry (`precond_symmetry.csv`): max `sym_err` in FP64/FP32:\n")
    for src, rows in [("FP32", fp32_sym_pre), ("FP64", fp64_sym_pre)]:
        if rows:
            max_s = max(float(r["sym_err"]) for r in rows)
            max_s_sol = max((float(r["sym_err"]) for r in rows if "solid" in r["grid"]), default=0.0)
            md.append(f"- {src}: overall max `sym_err = {max_s:.3e}`, solid max `sym_err = {max_s_sol:.3e}`.\n")
    for src, rows in [("FP32", sym_part32), ("FP64", sym_part64)]:
        for r in rows:
            md.append(f"- Symmetric part `{r['file']}` ({src}): `n={r['n']}`, `lam0={float(r['lam0']):.3e}`, `lam1={float(r['lam1']):.3e}`, `A*1_rel={float(r['A1_rel']):.3e}`, `spd_on_complement={r['spd_on_complement']}`.\n")

    # (vi) Depth sweep
    md.append("\n## (vi) Hierarchy Depth Sweep: Smooth vs. Cut-Cell (`depth.csv`)\n")
    md.append("Source CSVs: `E:\\JCP_26_Revision\\results\\fp32\\depth\\depth.csv`, `E:\\JCP_26_Revision\\results\\fp64\\depth\\depth.csv`.\n")
    md.append("| Precision | Problem | Grid | `l0-lmax` | Total Levels | Krylov | Iters | `asymp_factor` | `rel_res` | Time (ms) |")
    md.append("|---|---|---|---|---:|---|---:|---:|---:|---:|")
    for src, rows in [("FP32", fp32_depth), ("FP64", fp64_depth)]:
        for r in rows:
            if r["status"] == "OK" and r["krylov"] == "pcg":
                md.append(f"| {src} | `{r['prob']}` | `{r['grid']}` | `{r['l0']}-{r['lmax']}` | {r['levels_total']} | `{r['krylov']}` | {r['iters']} | {fmt_sci(r['asymp_factor'],2)} | {fmt_sci(r['rel_res'])} | {r['time_ms']} |")
    md.append("\n`sinus` stays at constant `6` (FP32) / `9` (FP64) PCG iterations up to **9 total levels (`106.5M` cells, FP32)** and **8 levels (`26.7M` cells, FP64)**, whereas `static_solid` PCG iterations grow with refinement (`34 -> 38 -> 52 -> 79` across 4–7 levels in FP32; `33 -> 51 -> 81 -> 100+` across 4–7 levels in FP64).\n")

    # (viii) D5 smoothing
    md.append("## (viii) Smoothing Depth Sensitivity (`D5`, `E:\\JCP_26_Revision\\results\\fp32\\diagnose_cutcell\\diagnose_extra.csv`)\n")
    md.append("Increasing `level_iters` from `2` to `4` (`coarsest_iters=10`, FAS `beta=2, mu=2, omega=1.5`) cuts PCG `M^-1` applications by **45.7%** (`star_solid 3-5`: 81 -> 44) and **51.4%** (`sphere_solid 3-5`: 72 -> 35) and wall time by **23.9%** (981.9 -> 747.3 ms) and **31.2%** (827.1 -> 569.3 ms). At `4-6`, `krylov.csv` confirms `l4` cuts PCG `M^-1` calls from `78 -> 46` (`sphere_solid`) and `94 -> 53` (`star_solid`), and BiCGStab `M^-1` calls from `86 -> 52` and `98 -> 58`.\n")

    # Performance summary
    md.append("## Performance, Phase Breakdown, & Roofline (RTX 3080, `E:\\JCP_26_Revision\\results\\fp32\\perf\\`)\n")
    md.append("Note: `run_ncu.ps1` exited 255 (`ERR_NVGPUCTRPERM`); CUDA event timing (`perf_kernels.csv`) is used.\n")
    md.append("| Benchmark | Config | Throughput / BW | Key Breakdown |")
    md.append("|---|---|---|---|")
    for r in fp32_t1:
        md.append(f"| `perf_table1` | `{r['grid']} {r['l0']}-{r['lmax']}` | `{r['T_mcells_s']} MiCells/s` (`{r['median_ms']} ms`, {r['iters']} it) | smooth {100*float(r['frac_smooth']):.1f}%, matvec {100*float(r['frac_matvec']):.1f}%, coarsest {100*float(r['frac_coarsest']):.1f}% |")
    for r in fp32_cutperf:
        md.append(f"| `perf_phases_cutcell` | `star_solid 4-6` `{r['krylov']}` | `{r['T_mcells_s']} MiCells/s` (`{r['median_ms']} ms`, {r['iters']} it) | smooth {100*float(r['frac_smooth']):.1f}%, coarsest {100*float(r['frac_coarsest']):.1f}%, krylov {100*float(r['frac_krylov']):.1f}% |")
    for r in fp32_kern:
        md.append(f"| `perf_kernels` | `{r['kernel']}` | `{r['dram_gbps']} GB/s` ({r['pct_stream_bw']}% STREAM, {r['gflops']} GFLOP/s) | AI={r['ai_flop_per_byte']} |")
    for r in fp32_setup:
        md.append(f"| `perf_setup` | `{r['grid']} {r['l0']}-{r['lmax']}` | setup `{r['total_setup_ms']} ms` | neighbor `{r['neighbor_ms']}`, leaf_cut `{r['leaf_cut_ms']}`, coarsen `{r['coarsen_ms']}` ms |")

    (root / "SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {root / 'SUMMARY.md'} and {len(list(tex_dir.glob('*.tex')))} tex figures.")


if __name__ == "__main__":
    main()
