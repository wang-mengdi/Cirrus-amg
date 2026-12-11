"""Inspect the symmetric part H = 0.5*(A + A^T) of the assembled composite
operators exported by `jcp_revision_tests --test symmetry`.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def analyze_matrix(npz_path: Path, is_pure_neumann: bool):
    d = np.load(npz_path)
    n = int(d["shape"][0])
    A = sp.coo_matrix((d["data"], (d["row"], d["col"])), shape=(n, n)).tocsc()
    H = 0.5 * (A + A.T)

    # Check A*1 and 1^T*A
    ones = np.ones(n, dtype=np.float64)
    normA = spla.norm(A, ord="fro")
    a1_rel = np.linalg.norm(A @ ones) / normA
    at1_rel = np.linalg.norm(A.T @ ones) / normA

    # Smallest eigenvalues of H via shift-invert around 0
    k = 4
    vals, vecs = spla.eigsh(H, k=k, sigma=-1e-8, which="LM")
    idx = np.argsort(vals)
    vals = vals[idx]
    vecs = vecs[:, idx]

    const_overlap = float(np.abs(vecs[:, 0] @ ones) / (np.linalg.norm(vecs[:, 0]) * np.linalg.norm(ones)))
    return {
        "file": npz_path.name,
        "n": n,
        "nnz": int(A.nnz),
        "is_pure_neumann": is_pure_neumann,
        "A1_rel": a1_rel,
        "AT1_rel": at1_rel,
        "lam0": float(vals[0]),
        "lam1": float(vals[1]),
        "lam2": float(vals[2]),
        "lam3": float(vals[3]),
        "v0_const_overlap": const_overlap,
        "spd_on_complement": bool(vals[1] > 0) if is_pure_neumann else bool(vals[0] > 0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sym-dir", default=r"E:\JCP_26_Revision\results\fp32\symmetry")
    parser.add_argument("--out", default=r"E:\JCP_26_Revision\results\symmetric_part.csv")
    args = parser.parse_args()

    sym_dir = Path(args.sym_dir)
    cases = [
        (sym_dir / "matrix_sphere_empty_2_4.npz", True),
        (sym_dir / "matrix_sphere_solid_2_4.npz", False),
    ]
    rows = []
    for p, pn in cases:
        if not p.exists():
            print(f"Missing {p}, skipping")
            continue
        res = analyze_matrix(p, pn)
        rows.append(res)
        print(res)

    if rows:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
