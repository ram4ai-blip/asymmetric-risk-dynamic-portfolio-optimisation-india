import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from scipy import stats
from scipy.optimize import minimize
from arch import arch_model
import numpy as np
import warnings
warnings.filterwarnings("ignore")

OUT = Path("output")
ret = pd.read_csv(OUT / "returns_log_pct.csv", index_col=0, parse_dates=True)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
plt.rcParams.update(
    {"figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight"})

# ---- 1. Final marginal models: GJR t (Bank = GJR(1,2)) ----
ORDER = {"Bank": (1, 1, 2)}                      # (p, o, q)
zs, vs = {}, {}
for c in ret:
    p, o, q = ORDER.get(c, (1, 1, 1))
    f = arch_model(ret[c], mean="AR", lags=1, vol="GARCH",
                   p=p, o=o, q=q, dist="t").fit(disp="off")
    zs[c], vs[c] = f.std_resid, f.conditional_volatility
Z = pd.DataFrame(zs).dropna()
V = pd.DataFrame(vs).loc[Z.index]
Z.to_csv(OUT / "std_residuals_final.csv")
V.to_csv(OUT / "cond_vol_final.csv")
zz = Z.values
T, N = zz.shape
nn = np.minimum(zz, 0)
Qbar, Nbar = zz.T @ zz / T, nn.T @ nn / T
w, v = np.linalg.eigh(Qbar)
Qih = v @ np.diag(w ** -.5) @ v.T
delta = np.max(np.linalg.eigvalsh(Qih @ Nbar @ Qih))
print(f"Obs = {T}, delta = {delta:.4f}")

# ---- 2. (A)DCC correlation log-likelihood ----


def run(par, asym):
    a, b, g = (par[0], par[1], par[2]) if asym else (par[0], par[1], 0.0)
    C = (1 - a - b) * Qbar - g * Nbar
    Q = Qbar.copy()
    R = np.empty((T, N, N))
    ll = 0.0
    for t in range(T):
        if t > 0:
            Q = C + a * np.outer(zz[t-1], zz[t-1]) + \
                b * Q + g * np.outer(nn[t-1], nn[t-1])
        d = 1 / np.sqrt(np.diag(Q))
        Rt = Q * np.outer(d, d)
        R[t] = Rt
        _, logdet = np.linalg.slogdet(Rt)
        ll += -0.5 * (logdet + zz[t] @
                      np.linalg.solve(Rt, zz[t]) - zz[t] @ zz[t])
    return ll, R


def fit(asym):
    starts = [[.02, .95, .005], [.05, .90, .02], [.01, .97, .01]
              ] if asym else [[.02, .95], [.05, .90], [.01, .97]]
    best = None
    for s in starts:
        if asym:
            cons = {"type": "ineq", "fun": lambda x: 1 -
                    x[0] - x[1] - delta * x[2]}
            bnds = [(1e-6, .5), (1e-6, .9999), (0, .5)]
        else:
            cons = {"type": "ineq", "fun": lambda x: 1 - x[0] - x[1]}
            bnds = [(1e-6, .5), (1e-6, .9999)]
        r = minimize(lambda x: -run(x, asym)
                     [0], s, method="SLSQP", bounds=bnds, constraints=[cons])
        if r.success and (best is None or r.fun < best.fun):
            best = r
    return best


print("Fitting DCC...")
rd = fit(False)
print("Fitting ADCC...")
ra = fit(True)
llD, Rd = run(rd.x, False)
llA, Ra = run(ra.x, True)
lr = 2 * (llA - llD)
p_lr = 0.5 * stats.chi2.sf(lr, 1)   # g on the boundary -> 50:50 mixture
t3 = pd.DataFrame({
    "DCC":  {"a": rd.x[0], "b": rd.x[1], "g": 0.0, "Persistence": rd.x[0] + rd.x[1],
             "Log-lik": llD, "AIC": -2 * llD + 4, "BIC": -2 * llD + 2 * np.log(T)},
    "ADCC": {"a": ra.x[0], "b": ra.x[1], "g": ra.x[2], "Persistence": ra.x[0] + ra.x[1] + delta * ra.x[2],
             "Log-lik": llA, "AIC": -2 * llA + 6, "BIC": -2 * llA + 3 * np.log(T)}}).round(4)
t3.to_csv(OUT / "table3_dcc_adcc.csv")
print("\nTABLE 3\n", t3.to_string())
print(f"\nLR test g=0: stat={lr:.3f}, p (boundary-adjusted)={p_lr:.4f}")
np.save(OUT / "R_adcc.npy", Ra)
np.save(OUT / "R_dcc.npy", Rd)

# ---- 3. Figures ----
iu = np.triu_indices(N, 1)
apcD, apcA = pd.Series(Rd[:, iu[0], iu[1]].mean(1), Z.index), pd.Series(
    Ra[:, iu[0], iu[1]].mean(1), Z.index)
print(f"\nMean avg-pairwise corr: DCC={apcD.mean():.3f}, ADCC={apcA.mean():.3f}; "
      f"range ADCC {apcA.min():.3f} to {apcA.max():.3f}")
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(apcD, label="DCC", color="#4c72b0", lw=1.2)
ax.plot(apcA, label="ADCC", color="#c44e52", lw=1.2)
ax.set(title="Fig. 9  Average pairwise conditional correlation", ylabel="Correlation")
ax.legend(frameon=False)
fig.savefig(OUT / "fig9_avg_corr.png")
plt.close()

cols = list(Z.columns)
pairs = [("Bank", "Auto"), ("Bank", "IT"), ("IT", "Pharma")]
fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
for a_, (i, j) in zip(axs, pairs):
    k, m = cols.index(i), cols.index(j)
    a_.plot(Z.index, Rd[:, k, m], label="DCC", color="#4c72b0", lw=1)
    a_.plot(Z.index, Ra[:, k, m], label="ADCC", color="#c44e52", lw=1)
    a_.set_ylabel(f"{i}-{j}")
axs[0].legend(frameon=False, ncol=2)
axs[0].set_title("Fig. 10  Selected pairwise conditional correlations")
fig.savefig(OUT / "fig10_pair_corr.png")
plt.close()
print("\nDone.")
