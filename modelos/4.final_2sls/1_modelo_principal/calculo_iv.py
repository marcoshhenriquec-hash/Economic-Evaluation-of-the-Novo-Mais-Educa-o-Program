"""OLS HC1 e 2SLS HC1, conferidos contra os resultados originais de linearmodels."""
import numpy as np

def ols_hc1(y, x):
    n, k = x.shape
    if np.linalg.matrix_rank(x) != k:
        raise ValueError('Matriz de regressores sem posto completo')
    q, r = np.linalg.qr(x, mode='reduced')
    b = np.linalg.solve(r, q.T @ y)
    u = y - x @ b
    ri = np.linalg.solve(r, np.eye(k))
    bread = ri @ ri.T
    score = x * u[:, None]
    v = bread @ (score.T @ score) @ bread * n / (n-k)
    se = np.sqrt(np.diag(v))
    return b, se, v


def iv_hc1(y, d, w, z):
    x = np.column_stack([w, d])
    instruments = np.column_stack([w, z])
    n, k = x.shape
    if np.linalg.matrix_rank(instruments) != k or np.linalg.matrix_rank(x) != k:
        raise ValueError('Matriz IV sem posto completo')
    qz, _ = np.linalg.qr(instruments, mode='reduced')
    xhat = qz @ (qz.T @ x)
    q, r = np.linalg.qr(xhat, mode='reduced')
    b = np.linalg.solve(r, q.T @ y)
    u = y - x @ b
    ri = np.linalg.solve(r, np.eye(k))
    bread = ri @ ri.T
    scores = xhat * u[:, None]
    v = bread @ (scores.T @ scores) @ bread * n / (n-k)
    se = np.sqrt(np.diag(v))
    # Formula escalar independente para o coeficiente e sua variancia robusta.
    qw, _ = np.linalg.qr(w, mode='reduced')
    zr = z - qw @ (qw.T @ z)
    scalar_b = (zr @ y) / (zr @ d)
    scalar_v = np.sum((zr*u)**2) / (zr @ d)**2 * n / (n-k)
    if not np.allclose([b[-1], v[-1,-1]], [scalar_b, scalar_v], rtol=1e-7, atol=1e-9):
        raise ValueError('Divergencia na conferencia IV por residualizacao')
    return b, se, v


