"""Pure-Python linear algebra & ridge-regularized affine map solver for DraftPort."""

from __future__ import annotations

from typing import List, Sequence, Tuple


def matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> List[List[float]]:
    m, k = len(a), len(a[0])
    n = len(b[0])
    out = [[0.0] * n for _ in range(m)]
    for i in range(m):
        ai = a[i]
        oi = out[i]
        for p in range(k):
            aip = ai[p]
            if aip == 0.0:
                continue
            bp = b[p]
            for j in range(n):
                oi[j] += aip * bp[j]
    return out


def solve_linear_system(a_in: Sequence[Sequence[float]], b_in: Sequence[Sequence[float]]) -> List[List[float]]:
    """Solve A X = B for square A (n x n) and B (n x m) via partial-pivoting Gaussian elimination."""
    n = len(a_in)
    m = len(b_in[0])
    a = [list(row) for row in a_in]
    b = [list(row) for row in b_in]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot_row][col]) < 1e-12:
            raise ValueError("Singular or near-singular matrix in solve_linear_system")
        if pivot_row != col:
            a[col], a[pivot_row] = a[pivot_row], a[col]
            b[col], b[pivot_row] = b[pivot_row], b[col]

        piv = a[col][col]
        inv_piv = 1.0 / piv
        for j in range(col, n):
            a[col][j] *= inv_piv
        for j in range(m):
            b[col][j] *= inv_piv

        for r in range(n):
            if r == col:
                continue
            factor = a[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n):
                a[r][j] -= factor * a[col][j]
            for j in range(m):
                b[r][j] -= factor * b[col][j]
    return b


def fit_ridge_affine(
    x_tgt: Sequence[Sequence[float]],
    y_src: Sequence[Sequence[float]],
    ridge: float = 1e-2,
) -> Tuple[List[List[float]], List[float]]:
    """Fit affine map y_src ≈ x_tgt @ W + b with L2 ridge penalty on W (not b)."""
    n = len(x_tgt)
    if n == 0:
        raise ValueError("Empty calibration set")
    d_in = len(x_tgt[0])
    d_out = len(y_src[0])
    p = d_in + 1

    # Build X^T X (p x p) and X^T Y (p x d_out) with bias column 1.0
    xtx = [[0.0] * p for _ in range(p)]
    xty = [[0.0] * d_out for _ in range(p)]
    for i in range(n):
        xi = list(x_tgt[i]) + [1.0]
        yi = y_src[i]
        for r in range(p):
            xir = xi[r]
            for c in range(r, p):
                xtx[r][c] += xir * xi[c]
            for j in range(d_out):
                xty[r][j] += xir * yi[j]

    for r in range(p):
        for c in range(r):
            xtx[r][c] = xtx[c][r]
    for r in range(d_in):
        xtx[r][r] += ridge
    xtx[d_in][d_in] += 1e-9  # numerical stability on bias

    sol = solve_linear_system(xtx, xty)
    w = sol[:d_in]
    b = sol[d_in]
    return w, b


def apply_affine(
    x: Sequence[Sequence[float]],
    w: Sequence[Sequence[float]],
    b: Sequence[float],
) -> List[List[float]]:
    d_in = len(w)
    d_out = len(b)
    out = []
    for row in x:
        y = list(b)
        for i in range(d_in):
            ri = row[i]
            wi = w[i]
            for j in range(d_out):
                y[j] += ri * wi[j]
        out.append(y)
    return out
