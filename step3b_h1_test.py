import numpy as np
import pandas as pd
from pathlib import Path

Z = pd.read_csv(Path("output") / "std_residuals_final.csv",
                index_col=0, parse_dates=True)
zz = Z.values
T, N = zz.shape
Qbar = zz.T @ zz / T
d = 1 / np.sqrt(np.diag(Qbar))
R = Qbar * np.outer(d, d)          # constant-correlation matrix
_, logdet = np.linalg.slogdet(R)
Ri = np.linalg.inv(R)
ll_ccc = -0.5 * sum(logdet + z @ Ri @ z - z @ z for z in zz)

# from your Table 3 output
ll_dcc = 1663.3316
lr = 2 * (ll_dcc - ll_ccc)
iu = np.triu_indices(N, 1)
print(f"Obs = {T}")
print(f"Constant-correlation log-lik = {ll_ccc:.2f}")
print(f"DCC log-lik = {ll_dcc:.2f}")
print(f"LR (DCC vs constant correlation) = {lr:.2f}   (2 extra parameters)")
print(
    f"Mean pairwise correlation implied by standardised residuals = {R[iu].mean():.3f}")
print(
    f"Min eigenvalue of Qbar = {np.linalg.eigvalsh(Qbar).min():.4f} (must be > 0)")
