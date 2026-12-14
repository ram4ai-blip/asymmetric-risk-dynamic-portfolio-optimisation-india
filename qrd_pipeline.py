#!/usr/bin/env python3
"""
Asymmetric risk modelling and downside-risk-based dynamic portfolio optimisation
in Indian sectoral equity markets (Nifty Bank, IT, Pharma, FMCG, Auto).

End-to-end pipeline (one file, run in stages):

  prep       load CSVs, align dates, log returns, Table 1, Figs 1-6
  marginals  GJR-GARCH(t) per sector: Table 2, diagnostics, model selection,
             IT diagnostic, Figs 7-8
  dcc        DCC vs ADCC (full sample): Table 3, constant-correlation test, Figs 9-10
  backtest   rolling monthly backtest of five portfolios: Table 4, Figs 11-13
  bootstrap  stationary block-bootstrap tests of performance differences: Table 5
  robust     caps 30/50%, 3-year window, drop IT: Table 6

Usage:
  python qrd_pipeline.py --stage all
  python qrd_pipeline.py --stage backtest --quick     # 3 rebalances, sanity check
  python qrd_pipeline.py --stage robust

Notes
  * Inputs are daily PRICE-index CSVs (columns Date, Price; dates dd-mm-YYYY).
    Dividends are therefore excluded. Files whose name contains "total" are ignored.
  * RF_ANNUAL is a 0% PLACEHOLDER. Replace it with a documented Indian proxy
    before reporting Sharpe/Sortino.
  * ADCC follows Cappiello, Engle & Sheppard (2006, J. Financial Econometrics 4(4)):
    Q_t = (1-a-b)Qbar - g*Nbar + a z z' + b Q_{t-1} + g n n',
    admissibility a, b, g >= 0 and a + b + delta*g < 1. Verify before citing.
"""
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from scipy.optimize import linprog, minimize
from scipy import sparse, stats
from arch import arch_model
import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
import re
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

warnings.filterwarnings("ignore")

# ============================== CONFIGURATION ==============================
SECTORS = {"bank": "Bank", "it": "IT",
           "pharma": "Pharma", "fmcg": "FMCG", "auto": "Auto"}
# (p, o, q) of the final GJR model; all others GJR(1,1)
ORDER = {"Bank": (1, 1, 2)}
# rolling estimation window (trading days, about 5 years)
WINDOW = 1260
# max weight per sector (long-only, fully invested)
CAP = 0.40
ALPHA = 0.95                     # CVaR confidence level
COSTS_BPS = [5, 10, 20]
MAIN_COST_BPS = 10
# PLACEHOLDER risk-free rate (annual). Replace with a cited proxy.
RF_ANNUAL = 0.0
# first rebalance date (information up to this date)
OOS_START = "2020-12-31"
BOOT_REPS = 5000
BOOT_BLOCKS = [5, 10, 20]
SEED = 42
PORTFOLIOS = ["P1 Equal-weight", "P2 Static MV",
              "P3 DCC-MV", "P4 ADCC-MV", "P5 ADCC-CVaR"]

sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
plt.rcParams.update(
    {"figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight"})
PAL = sns.color_palette("deep", 5)


# ================================ UTILITIES ================================
def stars(p):
    return "***" if p < .01 else "**" if p < .05 else "*" if p < .10 else ""


def read_returns(out):
    return pd.read_csv(Path(out) / "returns_log_pct.csv", index_col=0, parse_dates=True)


def parse_dates(s):
    best = None
    for fmt in ["%d-%m-%Y", "%m/%d/%Y", "%d/%m/%Y", "%Y-%m-%d", "%b %d, %Y", "%d-%b-%Y"]:
        d = pd.to_datetime(s, format=fmt, errors="coerce")
        score = (d.isna().sum(), d.sort_values().diff().dt.days.max())
        if best is None or score < best[0]:
            best = (score, d, fmt)
    print(
        f"   date format chosen: {best[2]}  (NaT={best[0][0]}, max gap={best[0][1]} days)")
    return best[1]


def load_series(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().strip('"') for c in df.columns]
    dcol = [c for c in df.columns if c.lower().startswith("date")][0]
    pcol = [c for c in df.columns if c.lower() in ("price", "close")][0]
    df["Date"] = parse_dates(df[dcol].astype(str))
    px = pd.to_numeric(df[pcol].astype(
        str).str.replace(",", ""), errors="coerce")
    return pd.Series(px.values, index=df["Date"], name=path.stem).dropna().sort_index()


# ============================ STAGE 1: DATA PREP ============================
def stage_prep(data, out):
    print("\n=== STAGE: prep ===")
    series = {}
    for f in sorted(Path(data).glob("*.csv")):
        low = f.stem.lower()
        if "total" in low:
            print(
                f"Skipping {f.name} (total-returns benchmark, not used in the sector sample)")
            continue
        key = next((v for k, v in SECTORS.items()
                   if re.search(rf"\b{k}\b", low)), None)
        if key is None:
            continue
        print(f"Loading {f.name}")
        series[key] = load_series(f).rename(key)
    missing = set(SECTORS.values()) - set(series)
    if missing:
        raise SystemExit(f"Missing CSV files for: {sorted(missing)}")

    prices = pd.concat(series.values(), axis=1, sort=True)[
        list(SECTORS.values())]
    print("\nMissing before alignment:\n", prices.isna().sum())
    prices = prices.dropna()                 # common trading calendar, no forward-fill
    print(
        f"\nAligned sample: {prices.index.min().date()} to {prices.index.max().date()} ({len(prices)} days)")
    ret = 100 * np.log(prices / prices.shift(1)).dropna()
    ret.to_csv(out / "returns_log_pct.csv")
    prices.to_csv(out / "prices_aligned.csv")
    print("Largest daily moves (%):\n", ret.abs().max().round(2))

    rows = {}
    for c in ret:
        r = ret[c]
        rows[c] = {"Obs": len(r), "Mean (%)": r.mean(), "Std (%)": r.std(), "Min": r.min(), "Max": r.max(),
                   "Skewness": stats.skew(r), "Ex. kurtosis": stats.kurtosis(r),
                   "Jarque-Bera p": stats.jarque_bera(r)[1], "ADF p (returns)": adfuller(r)[1],
                   "LB(10) p, r": acorr_ljungbox(r, [10])["lb_pvalue"].iloc[0],
                   "LB(10) p, r2": acorr_ljungbox(r ** 2, [10])["lb_pvalue"].iloc[0],
                   "ARCH-LM(10) p": het_arch(r - r.mean(), nlags=10)[1],
                   "Ann. return (%)": r.mean() * 252, "Ann. vol (%)": r.std() * np.sqrt(252)}
    t1 = pd.DataFrame(rows).T.round(4)
    t1.to_csv(out / "table1_descriptive.csv")
    print("\nTABLE 1\n", t1.T.to_string())

    fig, ax = plt.subplots(figsize=(10, 5))
    (100 * prices / prices.iloc[0]).plot(ax=ax, color=PAL, lw=1.3)
    ax.set(title="Fig. 1  Sectoral indices rebased to 100",
           xlabel="", ylabel="Index level")
    ax.legend(ncol=5, frameon=False)
    fig.savefig(out / "fig1_prices.png")
    plt.close()

    fig, axs = plt.subplots(5, 1, figsize=(10, 9), sharex=True)
    for a, c, col in zip(axs, ret, PAL):
        a.plot(ret[c], lw=.5, color=col)
        a.set_ylabel(c)
    axs[0].set_title("Fig. 2  Daily log returns (%)")
    fig.savefig(out / "fig2_returns.png")
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(ret.corr(), annot=True, fmt=".2f", cmap="RdBu_r",
                vmin=-1, vmax=1, ax=ax, cbar_kws={"shrink": .8})
    ax.set_title("Fig. 3  Unconditional correlations")
    fig.savefig(out / "fig3_corr_heatmap.png")
    plt.close()

    cols = list(ret)
    pairs = [(a, b) for i, a in enumerate(cols) for b in cols[i + 1:]]
    apc = pd.concat([ret[a].rolling(252).corr(ret[b])
                    for a, b in pairs], axis=1).mean(axis=1).dropna()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(apc, color=PAL[3], lw=1.5)
    ax.fill_between(apc.index, apc, apc.min(), alpha=.15, color=PAL[3])
    ax.set(title="Fig. 4  Average pairwise correlation (252-day rolling)",
           ylabel="Correlation")
    fig.savefig(out / "fig4_rolling_corr.png")
    plt.close()

    dd = 100 * (prices / prices.cummax() - 1)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    dd.plot(ax=ax, color=PAL, lw=1)
    ax.set(title="Fig. 5  Drawdowns (%)", xlabel="")
    ax.legend(ncol=5, frameon=False)
    fig.savefig(out / "fig5_drawdowns.png")
    plt.close()

    fig, axs = plt.subplots(1, 5, figsize=(15, 3))
    for a, c, col in zip(axs, ret, PAL):
        sns.histplot(ret[c], bins=80, stat="density",
                     color=col, ax=a, edgecolor=None)
        x = np.linspace(ret[c].min(), ret[c].max(), 300)
        a.plot(x, stats.norm.pdf(x, ret[c].mean(), ret[c].std()), "k--", lw=1)
        a.set(title=c, xlabel="", ylabel="")
    fig.suptitle("Fig. 6  Return distributions vs normal (dashed)", y=1.05)
    fig.savefig(out / "fig6_distributions.png")
    plt.close()
    print("prep done.")


# ========================= STAGE 2: MARGINAL MODELS =========================
def _fit_gjr(y, spec, dist="t", o=1):
    p, _, q = spec
    return arch_model(y, mean="AR", lags=1, vol="GARCH", p=p, o=o, q=q, dist=dist).fit(disp="off")


def stage_marginals(out):
    print("\n=== STAGE: marginals ===")
    ret = read_returns(out)

    # ---- Table 2: final GJR-GARCH(t) models ----
    fits, coef_rows, diag_rows = {}, {}, {}
    for c in ret:
        spec = ORDER.get(c, (1, 1, 1))
        gjr = _fit_gjr(ret[c], spec)
        sym = _fit_gjr(ret[c], spec, o=0)
        fits[c] = gjr
        pa, se, pv = gjr.params, gjr.std_err, gjr.pvalues
        def lab(k): return "mu" if k == "Const" else (
            "AR(1)" if k == f"{c}[1]" else k)
        row = {
            lab(k): f"{pa[k]:.4f}{stars(pv[k])} ({se[k]:.4f})" for k in pa.index}
        pers = pa.filter(like="alpha").sum(
        ) + pa.filter(like="gamma").sum() / 2 + pa.filter(like="beta").sum()
        lr = 2 * (gjr.loglikelihood - sym.loglikelihood)
        row.update({"Persistence": f"{pers:.4f}", "Half-life (days)": f"{np.log(.5) / np.log(pers):.1f}",
                    "LR test gamma=0 (p)": f"{stats.chi2.sf(lr, 1):.4f}",
                    "AIC GJR": f"{gjr.aic:.1f}", "AIC GARCH": f"{sym.aic:.1f}"})
        coef_rows[c] = row
        z = gjr.std_resid.dropna()
        diag_rows[c] = {"LB(10) p, z": acorr_ljungbox(z, [10])["lb_pvalue"].iloc[0],
                        "LB(10) p, z2": acorr_ljungbox(z ** 2, [10])["lb_pvalue"].iloc[0],
                        "ARCH-LM(10) p": het_arch(z, nlags=10)[1]}
    t2 = pd.DataFrame(coef_rows)
    t2.to_csv(out / "table2_gjr_garch.csv")
    print("\nTABLE 2: coef*** (std err)\n", t2.to_string())
    d2 = pd.DataFrame(diag_rows).round(4)
    d2.to_csv(out / "table2b_diagnostics.csv")
    print("\nDIAGNOSTICS (want p > 0.05)\n", d2.to_string())
    pd.DataFrame({c: fits[c].std_resid for c in ret}).dropna().to_csv(
        out / "std_residuals_final.csv")
    pd.DataFrame({c: fits[c].conditional_volatility for c in ret}).to_csv(
        out / "cond_vol_final.csv")

    # ---- Figs 7-8 ----
    fig, axs = plt.subplots(5, 1, figsize=(10, 10), sharex=True)
    for a, c, col in zip(axs, ret, PAL):
        a.plot(fits[c].conditional_volatility * np.sqrt(252), color=col, lw=.9)
        a.set_ylabel(c)
    axs[0].set_title("Fig. 7  GJR-GARCH conditional volatility (annualised %)")
    fig.savefig(out / "fig7_cond_vol.png")
    plt.close()

    e = np.linspace(-5, 5, 201)
    fig, ax = plt.subplots(figsize=(8, 5))
    for c, col in zip(ret, PAL):
        pa = fits[c].params
        al, ga, be, om = (pa.filter(like="alpha").sum(), pa.filter(like="gamma").sum(),
                          pa.filter(like="beta").sum(), pa["omega"])
        sb = om / (1 - al - ga / 2 - be)
        ax.plot(e, np.sqrt((om + (al + ga * (e < 0)) * e **
                2 + be * sb) * 252), label=c, color=col, lw=1.8)
    ax.set(title="Fig. 8  News impact curves", xlabel="Previous-day shock (%)",
           ylabel="Next-day volatility (annualised %)")
    ax.legend(frameon=False)
    fig.savefig(out / "fig8_news_impact.png")
    plt.close()

    # ---- Model selection (lowest BIC among specs passing both residual tests) ----
    specs = {"GJR(1,1) t": dict(vol="GARCH", p=1, o=1, q=1, dist="t"),
             "GJR(2,1) t": dict(vol="GARCH", p=2, o=1, q=1, dist="t"),
             "GJR(1,2) t": dict(vol="GARCH", p=1, o=1, q=2, dist="t"),
             "GJR(2,2) t": dict(vol="GARCH", p=2, o=1, q=2, dist="t"),
             "GJR(1,1) skew-t": dict(vol="GARCH", p=1, o=1, q=1, dist="skewt"),
             "EGARCH(1,1) t": dict(vol="EGARCH", p=1, o=1, q=1, dist="t")}
    rows = []
    for c in ret:
        for name, kw in specs.items():
            try:
                f = arch_model(ret[c], mean="AR", lags=1, **kw).fit(disp="off")
                z = f.std_resid.dropna()
                lb2 = acorr_ljungbox(z ** 2, [10])["lb_pvalue"].iloc[0]
                lm = het_arch(z, nlags=10)[1]
                rows.append({"Sector": c, "Spec": name, "AIC": f.aic, "BIC": f.bic,
                             "LB z2 p": lb2, "ARCH-LM p": lm, "Pass": (lb2 > .05) and (lm > .05)})
            except Exception as ex:
                print("  model selection failed:", c, name, ex)
    res = pd.DataFrame(rows).round(4)
    res.to_csv(out / "table2c_model_selection.csv", index=False)
    ok = res[res.Pass]
    if len(ok):
        sel = ok.loc[ok.groupby("Sector")["BIC"].idxmin()][[
            "Sector", "Spec", "BIC"]]
        print("\nMODEL SELECTION: lowest BIC among specs that pass both tests\n",
              sel.to_string(index=False))
    print("Sectors with no passing spec:", sorted(
        set(ret.columns) - set(ok.Sector)) or "none")

    # ---- IT diagnostic (lag profile, long-memory alternatives, parameter stability) ----
    if "IT" in ret:
        _it_diagnostic(ret["IT"])
    print("marginals done.")


def _it_diagnostic(y):
    lags = [1, 2, 3, 5, 10, 15, 20]
    def lb(f): return acorr_ljungbox(
        f.std_resid.dropna() ** 2, lags)["lb_pvalue"].round(4)
    base = arch_model(y, mean="AR", lags=1, vol="GARCH", p=1,
                      o=1, q=1, dist="t").fit(disp="off")
    print("\nIT DIAGNOSTIC A) GJR(1,1) t, Ljung-Box p on squared residuals by lag\n",
          lb(base).to_string())
    print("\nIT DIAGNOSTIC B) alternatives (BIC, LB p at lags 5/10/20)")
    fits = {"GJR(1,1) t": base}
    try:
        fits["GJR(1,1,3) t"] = arch_model(y, mean="AR", lags=1,
                                          vol="GARCH", p=1, o=1, q=3, dist="t").fit(disp="off")
        fits["FIGARCH t"] = arch_model(
            y, mean="AR", lags=1, vol="FIGARCH", p=1, q=1, dist="t").fit(disp="off")
        from arch.univariate import ARX, HARCH, StudentsT
        m = ARX(y, lags=1)
        m.volatility = HARCH(lags=[1, 5, 22])
        m.distribution = StudentsT()
        fits["HARCH(1,5,22) t"] = m.fit(disp="off")
    except Exception as ex:
        print("  some alternatives failed:", ex)
    for k, f in fits.items():
        p = lb(f)
        print(
            f"  {k:18s} BIC={f.bic:8.1f}  p5={p[5]:.4f}  p10={p[10]:.4f}  p20={p[20]:.4f}")
    print("\nIT DIAGNOSTIC C) GJR(1,1) t on two halves")
    for name, s in {"2016-2020": y[:"2020-12-31"], "2021-2026": y["2021-01-01":]}.items():
        f = arch_model(s, mean="AR", lags=1, vol="GARCH", p=1,
                       o=1, q=1, dist="t").fit(disp="off")
        pr = f.params
        print(f"  {name}: omega={pr['omega']:.4f} alpha={pr['alpha[1]']:.4f} gamma={pr['gamma[1]']:.4f} "
              f"beta={pr['beta[1]']:.4f} nu={pr['nu']:.2f} | LB p10={lb(f)[10]:.4f}")


# ====================== (A)DCC CORE (shared by dcc + backtest) ======================
def prep_resid(zz):
    T, N = zz.shape
    nn = np.minimum(zz, 0)
    Qbar, Nbar = zz.T @ zz / T, nn.T @ nn / T
    w, v = np.linalg.eigh(Qbar)
    Qih = v @ np.diag(w ** -.5) @ v.T
    delta = np.max(np.linalg.eigvalsh(Qih @ Nbar @ Qih))
    return dict(zz=zz, T=T, N=N, Qbar=Qbar, Nbar=Nbar, delta=delta,
                ZZ=zz[:, :, None] * zz[:, None, :], NN=nn[:, :, None] * nn[:, None, :])


def filt(par, D, asym):
    """Q_t recursion and Gaussian correlation log-likelihood. Returns (loglik, Q path, intercept)."""
    a, b = par[0], par[1]
    g = par[2] if asym else 0.0
    Qbar, Nbar, ZZ, NN, zz, T, N = D["Qbar"], D["Nbar"], D["ZZ"], D["NN"], D["zz"], D["T"], D["N"]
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
    ll = -0.5 * (logdet + (zz * sol).sum(1) - (zz * zz).sum(1)).sum()
    return ll, Qs, C


def q_to_r(Qs):
    d = 1 / np.sqrt(np.einsum("tii->ti", Qs))
    return Qs * d[:, :, None] * d[:, None, :]


def fit_corr(D, asym, prev=None):
    dl = D["delta"]
    if asym:
        defaults = [[.02, .95, .005], [.05, .90, .02]]
        bnds = [(1e-6, .5), (1e-6, .9999), (0, .5)]
        con = {"type": "ineq", "fun": lambda x: 1 - x[0] - x[1] - dl * x[2]}
    else:
        defaults = [[.02, .95], [.05, .90]]
        bnds = [(1e-6, .5), (1e-6, .9999)]
        con = {"type": "ineq", "fun": lambda x: 1 - x[0] - x[1]}

    def solve(starts):
        best = None
        for s in starts:
            r = minimize(lambda x: -filt(x, D, asym)[0], s, method="SLSQP", bounds=bnds,
                         constraints=[con], options={"maxiter": 100})
            if best is None or r.fun < best.fun:
                best = r
        return best

    r = solve([prev] if prev is not None else defaults)
    if con["fun"](r.x) <= 0:
        r = solve(defaults)
    return r.x


def forecast_cov(D, par, asym, sig):
    """One-step-ahead covariance H = diag(sig) R diag(sig) and correlation R."""
    a, b = par[0], par[1]
    g = par[2] if asym else 0.0
    _, Qs, C = filt(par, D, asym)
    Qn = C + a * D["ZZ"][-1] + b * Qs[-1] + g * D["NN"][-1]
    d = 1 / np.sqrt(np.diag(Qn))
    Rn = Qn * np.outer(d, d)
    return Rn * np.outer(sig, sig), Rn


# ======================== STAGE 3: DCC vs ADCC (full) ========================
def stage_dcc(out):
    print("\n=== STAGE: dcc ===")
    Z = pd.read_csv(out / "std_residuals_final.csv",
                    index_col=0, parse_dates=True)
    D = prep_resid(Z.values)
    T, N = D["T"], D["N"]
    print(f"Obs = {T}, delta = {D['delta']:.4f}")
    print("Fitting DCC...")
    xd = fit_corr(D, False)
    print("Fitting ADCC...")
    xa = fit_corr(D, True)
    llD, QD, _ = filt(xd, D, False)
    llA, QA, _ = filt(xa, D, True)
    Rd, Ra = q_to_r(QD), q_to_r(QA)
    lr = 2 * (llA - llD)
    # g on the boundary -> 50:50 chi-square mixture
    p_lr = 0.5 * stats.chi2.sf(lr, 1)
    t3 = pd.DataFrame({
        "DCC": {"a": xd[0], "b": xd[1], "g": 0.0, "Persistence": xd[0] + xd[1], "Log-lik": llD,
                "AIC": -2 * llD + 4, "BIC": -2 * llD + 2 * np.log(T)},
        "ADCC": {"a": xa[0], "b": xa[1], "g": xa[2], "Persistence": xa[0] + xa[1] + D["delta"] * xa[2],
                 "Log-lik": llA, "AIC": -2 * llA + 6, "BIC": -2 * llA + 3 * np.log(T)}}).round(4)
    t3.to_csv(out / "table3_dcc_adcc.csv")
    print("\nTABLE 3\n", t3.to_string())
    print(f"\nLR test g=0: stat={lr:.3f}, p (boundary-adjusted)={p_lr:.4f}")

    # H1: DCC vs constant correlation (b is unidentified under the null: indicative only)
    R0 = D["Qbar"] * np.outer(1 / np.sqrt(np.diag(D["Qbar"])),
                              1 / np.sqrt(np.diag(D["Qbar"])))
    _, logdet = np.linalg.slogdet(R0)
    Ri = np.linalg.inv(R0)
    zz = D["zz"]
    ll_ccc = -0.5 * sum(logdet + z @ Ri @ z - z @ z for z in zz)
    iu = np.triu_indices(N, 1)
    print(
        f"LR (DCC vs constant correlation) = {2 * (llD - ll_ccc):.2f}  (indicative; nonstandard null)")
    print(
        f"Mean pairwise correlation implied by standardised residuals = {R0[iu].mean():.3f}")

    apcD = pd.Series(Rd[:, iu[0], iu[1]].mean(1), Z.index)
    apcA = pd.Series(Ra[:, iu[0], iu[1]].mean(1), Z.index)
    print(f"Mean avg-pairwise corr: DCC={apcD.mean():.3f}, ADCC={apcA.mean():.3f}; "
          f"range ADCC {apcA.min():.3f} to {apcA.max():.3f}")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(apcD, label="DCC", color="#4c72b0", lw=1.2)
    ax.plot(apcA, label="ADCC", color="#c44e52", lw=1.2)
    ax.set(title="Fig. 9  Average pairwise conditional correlation",
           ylabel="Correlation")
    ax.legend(frameon=False)
    fig.savefig(out / "fig9_avg_corr.png")
    plt.close()

    cols = list(Z.columns)
    pairs = [p for p in [("Bank", "Auto"), ("Bank", "IT"),
                         ("IT", "Pharma")] if p[0] in cols and p[1] in cols]
    fig, axs = plt.subplots(len(pairs), 1, figsize=(
        10, 2.7 * len(pairs)), sharex=True, squeeze=False)
    for a_, (i, j) in zip(axs[:, 0], pairs):
        k, m = cols.index(i), cols.index(j)
        a_.plot(Z.index, Rd[:, k, m], label="DCC", color="#4c72b0", lw=1)
        a_.plot(Z.index, Ra[:, k, m], label="ADCC", color="#c44e52", lw=1)
        a_.set_ylabel(f"{i}-{j}")
    axs[0, 0].legend(frameon=False, ncol=2)
    axs[0, 0].set_title("Fig. 10  Selected pairwise conditional correlations")
    fig.savefig(out / "fig10_pair_corr.png")
    plt.close()
    print("dcc done.")


# ============================ STAGE 4: BACKTEST ============================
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


def min_var(H, cap):
    N = len(H)
    r = minimize(lambda w: w @ H @ w, np.full(N, 1 / N), jac=lambda w: 2 * H @ w, method="SLSQP",
                 bounds=[(0, cap)] * N, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    w = np.clip(r.x, 0, cap)
    return w / w.sum()


def cvar_opt(S, cap, alpha):
    """Rockafellar-Uryasev CVaR minimisation on scenario matrix S (n x N of returns)."""
    n, N = S.shape
    c = np.r_[np.zeros(N), 1.0, np.full(n, 1 / ((1 - alpha) * n))]
    A = sparse.hstack(
        [-sparse.csr_matrix(S), -np.ones((n, 1)), -sparse.identity(n)], format="csr")
    r = linprog(c, A_ub=A, b_ub=np.zeros(n), A_eq=np.r_[np.ones(N), 0, np.zeros(n)][None, :], b_eq=[1],
                bounds=[(0, cap)] * N + [(None, None)] + [(0, None)] * n, method="highs")
    w = np.clip(r.x[:N], 0, cap)
    return w / w.sum()


def scenarios(zz, Qbar, Rn, sig):
    """Filtered historical simulation: past joint residual vectors re-coloured to the forecast covariance."""
    u = np.linalg.solve(np.linalg.cholesky(Qbar), zz.T).T
    return (u @ np.linalg.cholesky(Rn).T) * sig


def metrics(x, rf_d):
    x = np.asarray(x)
    eq = np.cumprod(1 + x)
    dd = eq / np.maximum.accumulate(eq) - 1
    loss = np.sort(-x * 100)[::-1]
    def q(p): return loss[: max(1, int(round(len(x) * (1 - p))))].mean()
    dsd = np.sqrt(np.mean(np.minimum(x - rf_d, 0) ** 2))
    return {"Ann. return (%)": 100 * (eq[-1] ** (252 / len(x)) - 1),
            "Ann. vol (%)": 100 * x.std(ddof=1) * np.sqrt(252),
            "Sharpe": (x.mean() - rf_d) / x.std(ddof=1) * np.sqrt(252),
            "Sortino": (x.mean() - rf_d) / dsd * np.sqrt(252),
            "Max drawdown (%)": 100 * dd.min(), "CVaR95 daily (%)": q(.95), "CVaR99 daily (%)": q(.99)}


def run_backtest(ret, out, cap=CAP, window=WINDOW, oos_start=OOS_START, quick=False, make_figs=True):
    out.mkdir(exist_ok=True)
    sectors = list(ret.columns)
    N = len(sectors)
    simple = np.exp(ret.values / 100) - 1
    idx = ret.index
    mend = pd.Series(np.arange(len(idx)), index=idx).groupby(
        idx.to_period("M")).max().values
    rb = [i for i in mend if idx[i] >= pd.Timestamp(oos_start)]
    starts, ends = rb[:-1], rb[1:]
    if quick:
        starts, ends = starts[:3], ends[:3]
    Wt = {n: [] for n in PORTFOLIOS}
    prevD = prevA = None
    prm = []
    print(f"Rebalances: {len(starts)} | first {idx[starts[0]].date()} last {idx[starts[-1]].date()} "
          f"| cap={cap} window={window} sectors={sectors}")

    for k, i in enumerate(starts):
        t0 = time.time()
        win = ret.iloc[max(0, i + 1 - window): i + 1]
        Z, sig = fit_marginals(win)
        D = prep_resid(Z.values)
        pD, pA = fit_corr(D, False, prevD), fit_corr(D, True, prevA)
        prevD, prevA = pD, pA
        HD, _ = forecast_cov(D, pD, False, sig)
        HA, RA = forecast_cov(D, pA, True, sig)
        Wt[PORTFOLIOS[0]].append(np.full(N, 1 / N))
        Wt[PORTFOLIOS[1]].append(min_var(win.cov().values, cap))
        Wt[PORTFOLIOS[2]].append(min_var(HD, cap))
        Wt[PORTFOLIOS[3]].append(min_var(HA, cap))
        Wt[PORTFOLIOS[4]].append(
            cvar_opt(scenarios(D["zz"], D["Qbar"], RA, sig), cap, ALPHA))
        prm.append(dict(date=idx[i], obs=D["T"], a=pA[0], b=pA[1], g=pA[2]))
        print(f"[{k + 1}/{len(starts)}] {idx[i].date()} obs={D['T']} ADCC a={pA[0]:.3f} b={pA[1]:.3f} "
              f"g={pA[2]:.3f} ({time.time() - t0:.1f}s)")

    if quick:
        for n in PORTFOLIOS:
            print("\n", n, "\n", pd.DataFrame(
                Wt[n], index=idx[starts], columns=sectors).round(3).to_string())
        print("\nQUICK test finished. Check weights sum to 1 and none exceed the cap.")
        return None

    # ---- holding-period simulation (weights drift between rebalances) ----
    gross, trade, dr = {n: [] for n in PORTFOLIOS}, {n: []
                                                     for n in PORTFOLIOS}, {n: [] for n in PORTFOLIOS}
    for n in PORTFOLIOS:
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
                dr[n].append((w * seg.std(axis=0, ddof=1)
                              ).sum() / rr.std(ddof=1))
    dates = idx[starts[0] + 1: ends[-1] + 1]
    G = pd.DataFrame(gross, index=dates)
    TR = pd.DataFrame(trade, index=dates)
    G.to_csv(out / "oos_daily_gross.csv")
    TR.to_csv(out / "oos_trade_abs.csv")
    pd.concat({n: pd.DataFrame(Wt[n], index=idx[starts], columns=sectors) for n in PORTFOLIOS},
              axis=1).to_csv(out / "weights_all.csv")
    pd.DataFrame(prm).to_csv(out / "adcc_params_rolling.csv", index=False)

    # ---- Table 4 ----
    rf_d = (1 + RF_ANNUAL) ** (1 / 252) - 1
    rows, crow = {}, {}
    for n in PORTFOLIOS:
        net = G[n] - MAIN_COST_BPS / 1e4 * TR[n]
        m = metrics(net.values, rf_d)
        W = np.array(Wt[n])
        pos = TR[n][TR[n] > 0]
        m["Avg monthly turnover (%)"] = 100 * 0.5 * \
            pos.mean() if len(pos) else 0.0
        m["Avg ENH"] = np.mean(1 / (W ** 2).sum(1))
        m["Realised DR"] = np.mean(dr[n])
        rows[n] = m
        crow[n] = {"Sharpe gross": metrics(G[n].values, rf_d)["Sharpe"],
                   **{f"Sharpe net {c}bp": metrics((G[n] - c / 1e4 * TR[n]).values, rf_d)["Sharpe"] for c in COSTS_BPS},
                   **{f"Ann ret net {c}bp (%)": metrics((G[n] - c / 1e4 * TR[n]).values, rf_d)["Ann. return (%)"]
                      for c in COSTS_BPS}}
    t4 = pd.DataFrame(rows).T.round(3)
    t4b = pd.DataFrame(crow).T.round(3)
    t4.to_csv(out / "table4_performance.csv")
    t4b.to_csv(out / "table4b_costs.csv")
    print(f"\nOUT-OF-SAMPLE {dates[0].date()} to {dates[-1].date()}, net of {MAIN_COST_BPS} bp, rf={RF_ANNUAL:.1%}\n",
          t4.T.to_string())
    print("\nCOST SENSITIVITY\n", t4b.T.to_string())

    if make_figs:
        NET = G.sub(MAIN_COST_BPS / 1e4 * TR)
        fig, ax = plt.subplots(figsize=(10, 5))
        (100 * (1 + NET).cumprod()).plot(ax=ax, color=PAL, lw=1.4)
        ax.set(title="Fig. 11  Out-of-sample cumulative value (100 = start), net of costs",
               xlabel="", ylabel="Value")
        ax.legend(frameon=False, ncol=2)
        fig.savefig(out / "fig11_cumulative.png")
        plt.close()
        eq = (1 + NET).cumprod()
        fig, ax = plt.subplots(figsize=(10, 4.5))
        (100 * (eq / eq.cummax() - 1)).plot(ax=ax, color=PAL, lw=1)
        ax.set(title="Fig. 12  Out-of-sample drawdowns (%)", xlabel="")
        ax.legend(frameon=False, ncol=2)
        fig.savefig(out / "fig12_drawdowns.png")
        plt.close()
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
        for a, n in zip(axs, ["P4 ADCC-MV", "P5 ADCC-CVaR"]):
            a.stackplot(idx[starts], np.array(Wt[n]).T,
                        labels=sectors, colors=PAL[:N])
            a.set_title(n)
            a.set_ylim(0, 1)
        axs[0].legend(loc="lower left", ncol=5, frameon=False, fontsize=8)
        fig.suptitle("Fig. 13  Portfolio weights over time", y=1.02)
        fig.savefig(out / "fig13_weights.png")
        plt.close()
    return t4


def stage_backtest(out, quick, window, oos_start):
    print("\n=== STAGE: backtest ===")
    run_backtest(read_returns(out), out, window=window,
                 oos_start=oos_start, quick=quick)
    print("backtest done.")


# ============================ STAGE 5: BOOTSTRAP ============================
def stage_bootstrap(out, reps):
    print("\n=== STAGE: bootstrap ===")
    G = pd.read_csv(out / "oos_daily_gross.csv", index_col=0, parse_dates=True)
    TR = pd.read_csv(out / "oos_trade_abs.csv", index_col=0, parse_dates=True)
    NET = G - MAIN_COST_BPS / 1e4 * TR
    X, cols = NET.values, list(NET.columns)
    T = len(NET)
    K = int(round(T * 0.05))
    rng = np.random.default_rng(SEED)

    def stationary_idx(L):
        idx = np.empty((reps, T), dtype=np.int32)
        idx[:, 0] = rng.integers(0, T, reps)
        for t in range(1, T):
            new = rng.random(reps) < 1.0 / L
            idx[:, t] = np.where(new, rng.integers(
                0, T, reps), (idx[:, t - 1] + 1) % T)
        return idx

    rf_d = (1 + RF_ANNUAL) ** (1 / 252) - 1
    S = {"Sharpe": lambda x: (x.mean(-1) - rf_d) / x.std(-1, ddof=1) * np.sqrt(252),
         "Ann. vol (%)": lambda x: 100 * x.std(-1, ddof=1) * np.sqrt(252),
         "CVaR95 daily (%)": lambda x: np.partition(-100 * x, T - K, axis=-1)[..., T - K:].mean(-1)}
    pairs = [("P4 ADCC-MV", "P3 DCC-MV"), ("P4 ADCC-MV", "P2 Static MV"), ("P4 ADCC-MV", "P1 Equal-weight"),
             ("P3 DCC-MV", "P2 Static MV"), ("P3 DCC-MV",
                                             "P1 Equal-weight"), ("P2 Static MV", "P1 Equal-weight"),
             ("P5 ADCC-CVaR", "P4 ADCC-MV"), ("P5 ADCC-CVaR", "P2 Static MV")]
    res = {}
    for L in BOOT_BLOCKS:
        idx = stationary_idx(L)
        print(f"block length {L} done")
        for a, b in pairs:
            xa, xb = X[:, cols.index(a)], X[:, cols.index(b)]
            for sn, f in S.items():
                d = f(xa) - f(xb)
                db = f(xa[idx]) - f(xb[idx])
                r = res.setdefault((f"{a} - {b}", sn), {"Diff": d})
                r[f"p (L={L})"] = np.mean(np.abs(db - d) >= abs(d))
                if L == 10:
                    r["CI low"], r["CI high"] = np.percentile(db, [2.5, 97.5])
    t5 = pd.DataFrame(res).T[["Diff", "CI low", "CI high"] +
                             [f"p (L={L})" for L in BOOT_BLOCKS]].round(4)
    t5.to_csv(out / "table5_bootstrap.csv")
    print("\nTABLE 5: differences (first minus second), net of",
          MAIN_COST_BPS, "bp\n", t5.to_string())
    print("bootstrap done.")


# ============================ STAGE 6: ROBUSTNESS ============================
def stage_robust(out, window, oos_start, force):
    print("\n=== STAGE: robust ===")
    ret = read_returns(out)
    configs = {"cap30": dict(cap=0.30, window=window), "cap50": dict(cap=0.50, window=window),
               "window756": dict(cap=CAP, window=756), "no_IT": dict(cap=CAP, window=window, drop=["IT"])}
    frames = {"base": pd.read_csv(out / "table4_performance.csv", index_col=0)}
    for name, kw in configs.items():
        odir = out.parent / f"{out.name}_{name}"
        done = odir / "table4_performance.csv"
        stamp = odir / "rf_used.txt"
        same_rf = stamp.exists() and float(stamp.read_text()) == RF_ANNUAL
        if done.exists() and same_rf and not force:
            print(
                f"{name}: already done at rf={RF_ANNUAL:.4f}, skipping (use --force to rerun)")
            frames[name] = pd.read_csv(done, index_col=0)
            continue
        print(f"Running {name} ...", flush=True)
        r = ret.drop(columns=kw.pop("drop", []))
        run_backtest(r, odir, oos_start=oos_start, make_figs=False, **kw)
        stamp.write_text(str(RF_ANNUAL))
        frames[name] = pd.read_csv(done, index_col=0)
    cols = ["Sharpe", "Ann. vol (%)", "CVaR95 daily (%)",
            "Max drawdown (%)", "Avg monthly turnover (%)"]
    summary = pd.concat({k: v[cols] for k, v in frames.items()}).round(3)
    summary.to_csv(out / "table6_robustness.csv")
    print("\nTABLE 6: robustness (net of", MAIN_COST_BPS, "bp, rf =",
          f"{RF_ANNUAL:.1%} placeholder)\n", summary.to_string())
    print("robust done.")


# ================================== MAIN ==================================
def main():
    global RF_ANNUAL
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all",
                    choices=["all", "prep", "marginals", "dcc", "backtest", "bootstrap", "robust"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="output")
    ap.add_argument("--quick", action="store_true",
                    help="backtest: only the first 3 rebalances (sanity check)")
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--oos-start", default=OOS_START)
    ap.add_argument("--boot-reps", type=int, default=BOOT_REPS)
    ap.add_argument("--force", action="store_true",
                    help="robust: rerun configurations already completed")
    ap.add_argument("--rf", type=float, default=RF_ANNUAL,
                    help="annual risk-free rate as a decimal, e.g. 0.0734 for 7.34%% (default: placeholder 0)")
    a = ap.parse_args()
    RF_ANNUAL = a.rf
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    st = a.stage
    if st in ("all", "prep"):
        stage_prep(a.data, out)
    if st in ("all", "marginals"):
        stage_marginals(out)
    if st in ("all", "dcc"):
        stage_dcc(out)
    if st in ("all", "backtest"):
        stage_backtest(out, a.quick, a.window, a.oos_start)
    if a.quick and st == "all":
        print("\n--quick with --stage all stops after the quick backtest.")
        return
    if st in ("all", "bootstrap"):
        stage_bootstrap(out, a.boot_reps)
    if st in ("all", "robust"):
        stage_robust(out, a.window, a.oos_start, a.force)


if __name__ == "__main__":
    main()
