import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from scipy import sparse
from scipy.optimize import minimize, linprog
from arch import arch_model
import numpy as np
import time
import sys
import warnings
warnings.filterwarnings("ignore")

# ---------------- SETTINGS (edit here only) ----------------
# True = test first 3 rebalances only. Set False for the full run.
QUICK = False
WINDOW = 1260           # rolling estimation window (trading days)
CAP = 0.40              # max weight per sector
ALPHA = 0.95            # CVaR confidence level
COSTS_BPS = [5, 10, 20]
MAIN_COST_BPS = 10
RF_ANNUAL = 0.0         # placeholder: replace with an Indian risk-free proxy later
OOS_START = "2020-12-31"
ORDER = {"Bank": (1, 1, 2)}     # (p, o, q); all others GJR(1,1)
OUT = Path("output")
# ------------------------------------------------------------
ret = pd.read_csv(OUT / "returns_log_pct.csv", index_col=0, parse_dates=True)
sectors = list(ret.columns)
N = len(sectors)
simple = np.exp(ret.values / 100) - 1
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
plt.rcParams.update(
    {"figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight"})


def fit_marginals(win):
    zs, sig = {}, []
    for c in win:
        p, o, q = ORDER.get(c, (1, 1, 1))
        f = arch_model(win[c], mean="AR", lags=1, vol="GARCH",
                       p=p, o=o, q=q, dist="t").fit(disp="off")
        zs[c] = f.std_resid
        sig.append(
            np.sqrt(f.forecast(horizon=1, reindex=False).variance.values[-1, 0]))
    return pd.DataFrame(zs).dropna(), np.array(sig)


def prep(zz):
    T = len(zz)
    nn = np.minimum(zz, 0)
    Qbar, Nbar = zz.T @ zz / T, nn.T @ nn / T
    w, v = np.linalg.eigh(Qbar)
    Qih = v @ np.diag(w ** -.5) @ v.T
    delta = np.max(np.linalg.eigvalsh(Qih @ Nbar @ Qih))
    return dict(zz=zz, T=T, Qbar=Qbar, Nbar=Nbar, delta=delta,
                ZZ=zz[:, :, None] * zz[:, None, :], NN=nn[:, :, None] * nn[:, None, :])


def filt(par, D, asym):
    a, b = par[0], par[1]
    g = par[2] if asym else 0.0
    Qbar, Nbar, ZZ, NN, zz, T = D["Qbar"], D["Nbar"], D["ZZ"], D["NN"], D["zz"], D["T"]
    C = (1 - a - b) * Qbar - g * Nbar
    Qs = np.empty((T, N, N))
    Q = Qbar
    Qs[0] = Q
    for t in range(1, T):
        Q = C + a * ZZ[t - 1] + b * Q + g * NN[t - 1]
        Qs[t] = Q
    dg = np.einsum("tii->ti", Qs)
    if (dg <= 0).any():
        return -1e10, None, C
    d = 1 / np.sqrt(dg)
    R = Qs * d[:, :, None] * d[:, None, :]
    sgn, logdet = np.linalg.slogdet(R)
    if (sgn <= 0).any() or not np.isfinite(logdet).all():
        return -1e10, None, C
    sol = np.linalg.solve(R, zz[:, :, None])[:, :, 0]
    return -0.5 * (logdet + (zz * sol).sum(1) - (zz * zz).sum(1)).sum(), Qs, C


def fit_corr(D, asym, prev):
    dl = D["delta"]
    if asym:
        defaults = [[.02, .95, .005], [.05, .90, .02]]
        bnds = [(1e-6, .5), (1e-6, .9999), (0, .5)]
        con = {"type": "ineq", "fun": lambda x: 1 - x[0] - x[1] - dl * x[2]}
    else:
        defaults = [[.02, .95], [.05, .90]]
        bnds = [(1e-6, .5), (1e-6, .9999)]
        con = {"type": "ineq", "fun": lambda x: 1 - x[0] - x[1]}

    def ok(x): return con["fun"](x) > 0

    def solve(starts):
        best = None
        for s in starts:
            r = minimize(lambda x: -filt(x, D, asym)[0], s, method="SLSQP", bounds=bnds,
                         constraints=[con], options={"maxiter": 100})
            if best is None or r.fun < best.fun:
                best = r
        return best
    r = solve([prev] if prev is not None else defaults)
    if not ok(r.x):
        r = solve(defaults)
    return r.x


def forecast_cov(D, par, asym, sig):
    a, b = par[0], par[1]
    g = par[2] if asym else 0.0
    _, Qs, C = filt(par, D, asym)
    Qn = C + a * D["ZZ"][-1] + b * Qs[-1] + g * D["NN"][-1]
    d = 1 / np.sqrt(np.diag(Qn))
    Rn = Qn * np.outer(d, d)
    return Rn * np.outer(sig, sig), Rn


def min_var(H):
    r = minimize(lambda w: w @ H @ w, np.full(N, 1 / N), jac=lambda w: 2 * H @ w, method="SLSQP",
                 bounds=[(0, CAP)] * N, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    w = np.clip(r.x, 0, CAP)
    return w / w.sum()


def cvar_opt(S):
    n = len(S)
    c = np.r_[np.zeros(N), 1.0, np.full(n, 1 / ((1 - ALPHA) * n))]
    A = sparse.hstack(
        [-sparse.csr_matrix(S), -np.ones((n, 1)), -sparse.identity(n)], format="csr")
    r = linprog(c, A_ub=A, b_ub=np.zeros(n), A_eq=np.r_[np.ones(N), 0, np.zeros(n)][None, :], b_eq=[1],
                bounds=[(0, CAP)] * N + [(None, None)] + [(0, None)] * n, method="highs")
    w = np.clip(r.x[:N], 0, CAP)
    return w / w.sum()


def scenarios(zz, Qbar, Rn, sig):
    u = np.linalg.solve(np.linalg.cholesky(Qbar), zz.T).T
    return (u @ np.linalg.cholesky(Rn).T) * sig


# ---------------- rebalance schedule ----------------
idx = ret.index
mend = pd.Series(np.arange(len(idx)), index=idx).groupby(
    idx.to_period("M")).max().values
rb = [i for i in mend if idx[i] >= pd.Timestamp(OOS_START)]
starts, ends = rb[:-1], rb[1:]
if QUICK:
    starts, ends = starts[:3], ends[:3]
names = ["P1 Equal-weight", "P2 Static MV",
         "P3 DCC-MV", "P4 ADCC-MV", "P5 ADCC-CVaR"]
Wt = {n: [] for n in names}
prevD = prevA = None
prm = []
print(
    f"Rebalances: {len(starts)}  |  first {idx[starts[0]].date()}  last {idx[starts[-1]].date()}")

for k, i in enumerate(starts):
    t0 = time.time()
    win = ret.iloc[max(0, i + 1 - WINDOW): i + 1]
    Z, sig = fit_marginals(win)
    D = prep(Z.values)
    pD, pA = fit_corr(D, False, prevD), fit_corr(D, True, prevA)
    prevD, prevA = pD, pA
    HD, _ = forecast_cov(D, pD, False, sig)
    HA, RA = forecast_cov(D, pA, True, sig)
    Wt[names[0]].append(np.full(N, 1 / N))
    Wt[names[1]].append(min_var(win.cov().values))
    Wt[names[2]].append(min_var(HD))
    Wt[names[3]].append(min_var(HA))
    Wt[names[4]].append(cvar_opt(scenarios(D["zz"], D["Qbar"], RA, sig)))
    prm.append(dict(date=idx[i], obs=D["T"], a=pA[0], b=pA[1], g=pA[2]))
    print(f"[{k+1}/{len(starts)}] {idx[i].date()}  obs={D['T']}  ADCC a={pA[0]:.3f} b={pA[1]:.3f} g={pA[2]:.3f}  ({time.time()-t0:.1f}s)")

if QUICK:
    for n in names:
        print("\n", n, "\n", pd.DataFrame(
            Wt[n], index=idx[starts], columns=sectors).round(3).to_string())
    print("\nQUICK test finished. Check weights sum to 1 and none exceed 0.40. Then set QUICK = False.")
    sys.exit(0)

# ---------------- holding-period simulation ----------------
gross, trade, dr = {n: [] for n in names}, {n: []
                                            for n in names}, {n: [] for n in names}
for n in names:
    pre = None
    for k, (i, j) in enumerate(zip(starts, ends)):
        w = Wt[n][k]
        tr = 0.0 if pre is None else np.abs(w - pre).sum()
        seg = simple[i + 1: j + 1]
        wd = w.copy()
        rr = []
        for s in seg:
            r = wd @ s
            rr.append(r)
            wd = wd * (1 + s) / (1 + r)
        pre = wd
        rr = np.array(rr)
        gross[n] += list(rr)
        trade[n] += [tr] + [0.0] * (len(seg) - 1)
        if len(seg) >= 10 and rr.std(ddof=1) > 0:
            dr[n].append((w * seg.std(axis=0, ddof=1)).sum() / rr.std(ddof=1))
dates = idx[starts[0] + 1: ends[-1] + 1]
G = pd.DataFrame(gross, index=dates)
TR = pd.DataFrame(trade, index=dates)
G.to_csv(OUT / "oos_daily_gross.csv")
TR.to_csv(OUT / "oos_trade_abs.csv")
pd.concat({n: pd.DataFrame(Wt[n], index=idx[starts], columns=sectors)
          for n in names}, axis=1).to_csv(OUT / "weights_all.csv")
pd.DataFrame(prm).to_csv(OUT / "adcc_params_rolling.csv", index=False)

# ---------------- metrics ----------------
rf_d = (1 + RF_ANNUAL) ** (1 / 252) - 1


def metrics(x):
    x = np.asarray(x)
    eq = np.cumprod(1 + x)
    dd = eq / np.maximum.accumulate(eq) - 1
    loss = np.sort(-x * 100)[::-1]
    def q(p): return loss[: max(1, int(round(len(x) * (1 - p))))].mean()
    dsd = np.sqrt(np.mean(np.minimum(x - rf_d, 0) ** 2))
    return {"Ann. return (%)": 100 * (eq[-1] ** (252 / len(x)) - 1), "Ann. vol (%)": 100 * x.std(ddof=1) * np.sqrt(252),
            "Sharpe": (x.mean() - rf_d) / x.std(ddof=1) * np.sqrt(252), "Sortino": (x.mean() - rf_d) / dsd * np.sqrt(252),
            "Max drawdown (%)": 100 * dd.min(), "CVaR95 daily (%)": q(.95), "CVaR99 daily (%)": q(.99)}


rows, crow = {}, {}
for n in names:
    net = G[n] - MAIN_COST_BPS / 1e4 * TR[n]
    m = metrics(net.values)
    W = np.array(Wt[n])
    m["Avg monthly turnover (%)"] = 100 * 0.5 * np.mean([np.abs(W[k] - W[k - 1]).sum()
                                                         for k in range(1, len(W))]) if False else 100 * 0.5 * TR[n][TR[n] > 0].mean()
    m["Avg ENH"] = np.mean(1 / (W ** 2).sum(1))
    m["Realised DR"] = np.mean(dr[n])
    rows[n] = m
    crow[n] = {"Sharpe gross": metrics(G[n].values)["Sharpe"], **{f"Sharpe net {c}bp": metrics((G[n] - c / 1e4 * TR[n]).values)["Sharpe"] for c in COSTS_BPS},
               **{f"Ann ret net {c}bp (%)": metrics((G[n] - c / 1e4 * TR[n]).values)["Ann. return (%)"] for c in COSTS_BPS}}
t4 = pd.DataFrame(rows).T.round(3)
t4b = pd.DataFrame(crow).T.round(3)
t4.to_csv(OUT / "table4_performance.csv")
t4b.to_csv(OUT / "table4b_costs.csv")
print(
    f"\nOUT-OF-SAMPLE {dates[0].date()} to {dates[-1].date()}, net of {MAIN_COST_BPS} bp, rf={RF_ANNUAL:.1%}\n", t4.T.to_string())
print("\nCOST SENSITIVITY\n", t4b.T.to_string())

# ---------------- figures ----------------
pal = sns.color_palette("deep", 5)
NET = G.sub(MAIN_COST_BPS / 1e4 * TR)
fig, ax = plt.subplots(figsize=(10, 5))
(100 * (1 + NET).cumprod()).plot(ax=ax, color=pal, lw=1.4)
ax.set(title="Fig. 11  Out-of-sample cumulative value (100 = start), net of costs",
       xlabel="", ylabel="Value")
ax.legend(frameon=False, ncol=2)
fig.savefig(OUT / "fig11_cumulative.png")
plt.close()
eq = (1 + NET).cumprod()
fig, ax = plt.subplots(figsize=(10, 4.5))
(100 * (eq / eq.cummax() - 1)).plot(ax=ax, color=pal, lw=1)
ax.set(title="Fig. 12  Out-of-sample drawdowns (%)", xlabel="")
ax.legend(frameon=False, ncol=2)
fig.savefig(OUT / "fig12_drawdowns.png")
plt.close()
fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
for a, n in zip(axs, ["P4 ADCC-MV", "P5 ADCC-CVaR"]):
    a.stackplot(idx[starts], np.array(Wt[n]).T, labels=sectors, colors=pal)
    a.set_title(n)
    a.set_ylim(0, 1)
axs[0].legend(loc="lower left", ncol=5, frameon=False, fontsize=8)
fig.suptitle("Fig. 13  Portfolio weights over time", y=1.02)
fig.savefig(OUT / "fig13_weights.png")
plt.close()
print("\nDone.")
