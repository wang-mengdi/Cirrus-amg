"""Two-level 1D local-smoothing demo comparing plain V-cycle vs. FAS-style
correction across (a) consistent nonsymmetric ghost, (b) symmetric Losasso
1.5h stencil, and (c) symmetric constrained-Galerkin C^T A C.

Outputs CSV and summary text to E:\\JCP_26_Revision\\results\\local_smoothing_demo.csv.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres


def build_1d_operators(n_coarse_half: int, op_type: str):
    """Build fine-composite operator A (size N = 2*n + n = 3*n) and coarse
    uniform operator A0 (size 2*n) on [0, 1] with h_c = 1/(2*n), h_f = h_c/2.
    Left half [0, 0.5] has 2*n fine cells; right half [0.5, 1] has n coarse cells.
    Dirichlet BCs p(0)=0, p(1)=0 (ghost outside cell center at distance h/2, so 2/h flux).
    """
    n = n_coarse_half
    nf = 2 * n
    nc = n
    N = nf + nc
    hc = 0.5 / n
    hf = hc / 2.0

    # A1: composite fine operator on [u_f (0..nf-1), u_c (nf..N-1)]
    A = np.zeros((N, N), dtype=np.float64)

    # Interior fine cells 0 .. nf-2 (left boundary cell 0 has Dirichlet BC at x=0: flux 2*u_0/hf?
    # Use cell-centered ghost at p_{-1}=0 at distance hf: flux (p_0 - 0)/hf, matching Cirrus!)
    for i in range(nf - 1):
        # left face
        if i == 0:
            A[i, i] += 1.0 / hf
        else:
            A[i, i] += 1.0 / hf
            A[i, i - 1] -= 1.0 / hf
        # right face (with i+1)
        A[i, i] += 1.0 / hf
        A[i, i + 1] -= 1.0 / hf

    # Fine cell nf-1 (p_f): left face with nf-2, right face is T-junction
    pf = nf - 1
    pc = nf
    A[pf, pf] += 1.0 / hf
    A[pf, pf - 1] -= 1.0 / hf

    # Right coarse cells nc: nf .. N-1
    for j in range(nc):
        idx = nf + j
        if j > 0:
            A[idx, idx] += 1.0 / hc
            A[idx, idx - 1] -= 1.0 / hc
        if j == nc - 1:
            A[idx, idx] += 1.0 / hc  # Dirichlet ghost at right boundary
        else:
            A[idx, idx] += 1.0 / hc
            A[idx, idx + 1] -= 1.0 / hc

    # T-junction coupling between {pf-1, pf} and pc
    if op_type == "consistent_ghost":
        # Fine side: g - p_f = 0.5*(p_c - 0.5*(p_{f-1}+p_f))
        # Flux out of p_f = (p_f - g)/hf = (0.5*(p_{f-1}+p_f) - p_c)/(2*hf) = (0.5*p_{f-1}+0.5*p_f - p_c)/hc
        A[pf, pf - 1] += 0.5 / hc
        A[pf, pf] += 0.5 / hc
        A[pf, pc] -= 1.0 / hc
        # Coarse side: flux out of p_c = (p_c - 0.5*(p_{f-1}+p_f))/hc
        A[pc, pc] += 1.0 / hc
        A[pc, pf] -= 0.5 / hc
        A[pc, pf - 1] -= 0.5 / hc
    elif op_type == "losasso_sym":
        # Symmetric 1.5*hf distance flux: (p_f - p_c) / (1.5*hf)
        c_sym = 1.0 / (1.5 * hf)
        A[pf, pf] += c_sym
        A[pf, pc] -= c_sym
        A[pc, pc] += c_sym
        A[pc, pf] -= c_sym
    elif op_type == "constrained_galerkin":
        # Build full uniform fine operator A_tilde on 4*n cells of size hf,
        # constrain right-half pairs to coarse DOFs via C (shape 4n x (2n+n)):
        # p_{2n + 2j} = p_{2n + 2j + 1} = u_c[j] (constant prolongation on coarse side)
        # Wait: linear interpolation or piecewise constant? For piecewise constant C,
        # C^T A_tilde C gives uniform flux (p_f - p_c)/hf! With linear C, C^T A_tilde C
        # widens the stencil across the interface. Use linear constraint on ghost/coarse pairs:
        # Let fine cells on right have values interpolated linearly from cell centers:
        # C: fine_right[2j] = 0.75*u_c[j] + 0.25*u_left_or_prev; for j=0, 0.25*p_f + 0.75*p_c
        # Wait: standard hanging-node C in 1D FV: constrain virtual cell at x=0.5+0.5hf:
        N_full = 4 * n
        A_tilde = np.zeros((N_full, N_full), dtype=np.float64)
        for i in range(N_full):
            A_tilde[i, i] += 2.0 / hf
            if i > 0:
                A_tilde[i, i - 1] -= 1.0 / hf
            if i < N_full - 1:
                A_tilde[i, i + 1] -= 1.0 / hf
        C = np.zeros((N_full, N), dtype=np.float64)
        for i in range(nf):
            C[i, i] = 1.0
        for j in range(nc):
            # Piecewise constant constraint on each coarse cell (2 fine cells) scaled by 1/sqrt(2)?
            # Unscaled C: R=C^T sums 2 fine fluxes -> C^T A_tilde C has scale 1/hf at interface,
            # while coarse interior has 2*(1/hf)?? No, internal face cancels, external face has 1/hf = 2*(1/(2hf)) = 2*(1/hc).
            # Multiply C by 1/sqrt(2) on coarse cells or scale C^T A_tilde C?
            # Actually in FEM/FV, scaling R = 0.5*C^T makes coarse scale match 1/hc, so A = 0.5*C^T A_tilde C?
            # Wait: 0.5*C^T A_tilde C would scale fine rows by 0.5! No, fine rows stay C=I, so R_f = I!
            # Only coarse rows get 0.5 if R != C^T, which breaks symmetry! For SPD C^T A_tilde C,
            # C must map u -> fine values with energy norm, so coarse interior cells have weight 1/hc iff fine cells are scaled?
            # In standard unscaled C (constant=1 on coarse side), A_c = C^T A_tilde C has exact SPD form,
            # and A[pf, pf] couples to pc with 1/hf! Let's use linear C on the first sub-cell so gradient is consistent:
            C[nf + 2 * j, nf + j] = 1.0
            C[nf + 2 * j + 1, nf + j] = 1.0
        # Wait: make C linear across T-junction on subcell (nf): 0.5*p_f + 0.5*p_c?
        # Even simpler: standard FEM nodal/cell C with piecewise constant C gives SPD matrix (A = C^T A_tilde C),
        # which has 1/hf interface coupling (consistent with O(1) error? Actually piecewise constant C has O(1) gradient error,
        # whereas linear C widen stencil to p_f-1!). Set linear interpolation for subcells 2j, 2j+1:
        C[nf, pf] = 0.25
        C[nf, pc] = 0.75
        if nc > 1:
            C[nf + 1, pc] = 0.75
            C[nf + 1, pc + 1] = 0.25
        A = C.T @ A_tilde @ C
    else:
        raise ValueError(op_type)

    # Coarse uniform operator A0 on 2*n cells of size hc (n on left, n on right)
    N0 = 2 * n
    A0 = np.zeros((N0, N0), dtype=np.float64)
    for i in range(N0):
        A0[i, i] += 2.0 / hc
        if i > 0:
            A0[i, i - 1] -= 1.0 / hc
        if i < N0 - 1:
            A0[i, i + 1] -= 1.0 / hc

    # Prolongation P0: N0 -> N (left n cells -> 2*n fine cells; right n cells -> identity on coarse cells)
    P0 = np.zeros((N, N0), dtype=np.float64)
    for i in range(n):
        P0[2 * i, i] = 1.0
        P0[2 * i + 1, i] = 1.0
    for j in range(nc):
        P0[nf + j, n + j] = 1.0

    # Restriction R0: N -> N0 (left: 0.5 * sum of 2 children, alpha=2; right: identity)
    R0 = np.zeros((N0, N), dtype=np.float64)
    for i in range(n):
        R0[i, 2 * i] = 0.5
        R0[i, 2 * i + 1] = 0.5
    for j in range(nc):
        R0[n + j, nf + j] = 1.0

    if op_type == "constrained_galerkin":
        # Match Galerkin coarse operator for the symmetric constrained-Galerkin fine operator
        A0 = R0 @ A @ P0

    # Averaging operator Avg: N -> N0 (left: 0.5 * sum of 2 children; right: identity)
    Avg = np.zeros((N0, N), dtype=np.float64)
    for i in range(n):
        Avg[i, 2 * i] = 0.5
        Avg[i, 2 * i + 1] = 0.5
    for j in range(nc):
        Avg[n + j, nf + j] = 1.0

    return A, A0, P0, R0, Avg, nf, nc


def rbgs_smooth_fine(A: np.ndarray, u: np.ndarray, b: np.ndarray, nf: int, sweeps: int, reverse: bool = False):
    """Local RBGS smoothing ONLY on fine cells 0..nf-1 (coarse cells held fixed)."""
    u = u.copy()
    colors = [1, 0] if reverse else [0, 1]
    for _ in range(sweeps):
        for col in colors:
            for i in range(col, nf, 2):
                rhs = b[i] - (A[i, :] @ u - A[i, i] * u[i])
                u[i] = rhs / A[i, i]
    return u


def two_level_cycle(A, A0, P0, R0, Avg, nf, b, u_init, cycle_type: str, beta: float, sweeps: int = 2):
    """Execute one 2-level local-smoothing cycle starting from u_init."""
    u = rbgs_smooth_fine(A, u_init, b, nf, sweeps, reverse=False)
    r = b - A @ u
    if cycle_type == "plain_v":
        # Alg. 2 style (no coarse-leaf residual correction, i.e., standard V-cycle with local smoothing):
        # Left coarse cells receive beta * R * r_f; right coarse cells receive b_c (unchanged, since u_c=0).
        b0 = np.zeros(A0.shape[0], dtype=np.float64)
        n = nf // 2
        b0[:n] = beta * (R0[:n, :] @ r)
        b0[n:] = b[nf:]
        u0 = np.linalg.solve(A0, b0)
        u[:nf] = u[:nf] + P0[:nf, :] @ u0
        u[nf:] = u0[n:]
    elif cycle_type == "fas_style":
        # Alg. 4: u_star = Avg(u), b0 = beta*R*r_l + A0*u_star (on left; on right b0 = r_c + A0*u_star = b_c + (A0*u_star - (Au)_c))
        # Note: in our code ResidualAndRestrictAMG runs on LEAF tiles (only left half at fine level!),
        # and FASSaveSolutionAndUpdateSource128 runs on NONLEAF (only left half!), while on right-half
        # coarse LEAF cells, b0_c = b_c (original RHS) because u_c starts at 0! Wait: u_star on right-half
        # LEAF cells is NOT set by ResidualAndRestrictAMG (or is 0 since u_c=0). So (A0*u_star)_c comes only
        # from u_star_left across the interface! Wait: look at Alg. 4 line 10:
        # b^{l-1} = beta * R * r^l + A^{l-1} * u_star^{l-1}. On coarse LEAF cell c: r^l is at fine level (0 for c),
        # wait: in code AMGSolver.cu line 1169/1269, FASSaveSolutionAndUpdateSource128 launches ONLY on NONLEAF!
        # Let's test BOTH (exact code: FASSave only on NONLEAF, AND full-domain FAS where right-half uses b_c)!
        # Wait: on right-half cell c, if u_c = 0 at start, A0*u_star on c has -u_star[n-1]/hc! Should b0[n] include that?
        # Look at Fig. 4(c): at level l-1, u_5 = u_star, u_4 = 0, and RHS for u_4 is b_4 (NOT b_4 + A0*u_star)!
        # Because at level l-1, smoothing updates u_4 using (u_4 - u_5)/hc, so if u_5 starts at u_star,
        # the coarse solve on [u_5, u_4] with RHS [beta*R*r_f + (A0*u_star)_5, b_4] solves:
        # A0_{4,4}*u_4 + A0_{4,5}*u_5 = b_4  => exact flux balance for u_4!
        # Whereas for u_5 (NONLEAF): A0_{5,5}*u_5 + A0_{5,4}*u_4 = beta*R*r_f + A0_{5,5}*u_star!
        n = nf // 2
        u_star = np.zeros(A0.shape[0], dtype=np.float64)
        u_star[:n] = Avg[:n, :nf] @ u[:nf]
        u_star[n:] = u[nf:]  # 0 when u_init=0
        b0 = np.zeros(A0.shape[0], dtype=np.float64)
        b0[:n] = beta * (R0[:n, :] @ r) + (A0[:n, :] @ u_star)
        b0[n:] = b[nf:]
        u0 = np.linalg.solve(A0, b0)
        u[:nf] = u[:nf] + (P0[:nf, :n] @ (u0[:n] - u_star[:n]))
        u[nf:] = u0[n:]
    else:
        raise ValueError(cycle_type)

    u = rbgs_smooth_fine(A, u, b, nf, sweeps, reverse=True)
    return u


def measure_stationary_and_gmres(n_coarse_half=16):
    results = []
    for op_type in ["consistent_ghost", "losasso_sym", "constrained_galerkin"]:
        A, A0, P0, R0, Avg, nf, nc = build_1d_operators(n_coarse_half, op_type)
        N = nf + nc
        sym_err = np.linalg.norm(A - A.T) / np.linalg.norm(A)
        for cycle_type in ["plain_v", "fas_style"]:
            for beta in [1.0, 2.0]:
                # Stationary iteration matrix M_stat: u^{k+1} = M_stat u^k (with b=0)
                # Note: when u_c != 0 at step k, fine pre-smooth uses current u_c, and coarse RHS b_c is 0
                # Wait: in a multi-step stationary solver, b_c is the residual r_c = b_c_orig - (A u)_c!
                # Or as preconditioner M^{-1} b starting from u_init = 0:
                def apply_M(b_vec):
                    return two_level_cycle(A, A0, P0, R0, Avg, nf, b_vec, np.zeros(N), cycle_type, beta, sweeps=2)

                # Explicit preconditioner matrix M_inv (N x N)
                M_inv = np.column_stack([apply_M(np.eye(N)[:, j]) for j in range(N)])
                E_stat = np.eye(N) - M_inv @ A
                rho_stat = float(np.max(np.abs(np.linalg.eigvals(E_stat))))

                # GMRES preconditioned with M_inv on smooth RHS b = ones
                rhs = np.sin(np.pi * np.linspace(0.05, 0.95, N))
                lin_op = LinearOperator((N, N), matvec=lambda v: A @ apply_M(v))
                res_hist = []

                def cb(rk):
                    res_hist.append(float(rk))

                _, info = gmres(lin_op, rhs, rtol=1e-10, atol=0.0, restart=30, maxiter=60, callback=cb, callback_type="pr_norm")
                gmres_iters = len(res_hist)
                gmres_factor = 0.0
                if len(res_hist) >= 2 and res_hist[-1] > 0:
                    gmres_factor = (res_hist[0] / res_hist[-1]) ** (1.0 / (len(res_hist) - 1))

                results.append({
                    "op_type": op_type,
                    "sym_err": sym_err,
                    "cycle_type": cycle_type,
                    "beta": beta,
                    "rho_stationary": rho_stat,
                    "conv_factor_stat": (1.0 / rho_stat) if rho_stat > 0 else np.inf,
                    "gmres_iters": gmres_iters,
                    "gmres_factor": gmres_factor,
                })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=r"E:\JCP_26_Revision\results\local_smoothing_demo.csv")
    parser.add_argument("--n", type=int, default=16)
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = measure_stationary_and_gmres(args.n)

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'Operator':<22} {'Cycle':<10} {'beta':>4} {'rho_stat':>10} {'fac_stat':>9} {'GMRES_it':>9} {'GMRES_fac':>10}")
    for r in rows:
        print(f"{r['op_type']:<22} {r['cycle_type']:<10} {r['beta']:>4.1f} {r['rho_stationary']:>10.4f} {r['conv_factor_stat']:>9.2f} {r['gmres_iters']:>9d} {r['gmres_factor']:>10.2f}")


if __name__ == "__main__":
    main()
