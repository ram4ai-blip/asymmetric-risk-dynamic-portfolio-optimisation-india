import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from scipy import stats
from arch import arch_model
import numpy as np
import warnings
warnings.filterwarnings("ignore")

OUT = Path("output")
ret = pd.read_csv(OUT / "returns_log_pct.csv", index_col=0, parse_dates=True)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
plt.rcParams.update(
    {"figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight"})
pal = sns.color_palette("deep", 5)


def stars(p): return "***" if p < .01 else "**" if p < .05 else "*" if p < .10 else ""


def clean(n):
    for k in ("alpha", "gamma", "beta", "omega", "nu"):
        if n.startswith(k):
            return k
    return "mu" if n == "Const" else "AR(1)"


fits, coef_rows, diag_rows = {}, {}, {}
for c in ret:
    y = ret[c]
    gjr = arch_model(y, mean="AR", lags=1, vol="GARCH", p=1,
                     o=1, q=1, dist="t").fit(disp="off")
    sym = arch_model(y, mean="AR", lags=1, vol="GARCH", p=1,
                     o=0, q=1, dist="t").fit(disp="off")
    fits[c] = gjr
    p, se, pv = gjr.params.rename(clean), gjr.std_err.rename(
        clean), gjr.pvalues.rename(clean)
    row = {k: f"{p[k]:.4f}{stars(pv[k])} ({se[k]:.4f})" for k in p.index}
    pers = p["alpha"] + p["gamma"] / 2 + p["beta"]
    lr = 2 * (gjr.loglikelihood - sym.loglikelihood)
    row.update({"Persistence": f"{pers:.4f}", "Half-life (days)": f"{np.log(.5) / np.log(pers):.1f}",
                "LR test gamma=0 (p)": f"{stats.chi2.sf(lr, 1):.4f}",
                "AIC GJR": f"{gjr.aic:.1f}", "AIC GARCH": f"{sym.aic:.1f}"})
    coef_rows[c] = row
    z = gjr.std_resid.dropna()
    diag_rows[c] = {"LB(10) p, z": acorr_ljungbox(z, [10])["lb_pvalue"].iloc[0],
                    "LB(10) p, z²": acorr_ljungbox(z**2, [10])["lb_pvalue"].iloc[0],
                    "ARCH-LM(10) p": het_arch(z, nlags=10)[1]}

t2 = pd.DataFrame(coef_rows)
t2.to_csv(OUT / "table2_gjr_garch.csv")
print("\nTABLE 2: coef*** (std err)\n", t2.to_string())
d2 = pd.DataFrame(diag_rows).round(4)
d2.to_csv(OUT / "table2b_diagnostics.csv")
print("\nDIAGNOSTICS (want p > 0.05)\n", d2.to_string())
pd.DataFrame({c: fits[c].std_resid for c in ret}
             ).dropna().to_csv(OUT / "std_residuals.csv")
pd.DataFrame({c: fits[c].conditional_volatility for c in ret}).to_csv(
    OUT / "cond_vol.csv")

# Fig 7: conditional volatility (annualised)
fig, axs = plt.subplots(5, 1, figsize=(10, 10), sharex=True)
for a, c, col in zip(axs, ret, pal):
    a.plot(fits[c].conditional_volatility * np.sqrt(252), color=col, lw=.9)
    a.set_ylabel(c)
axs[0].set_title("Fig. 7  GJR-GARCH conditional volatility (annualised %)")
fig.savefig(OUT / "fig7_cond_vol.png")
plt.close()

# Fig 8: news impact curves (asymmetry)
e = np.linspace(-5, 5, 201)
fig, ax = plt.subplots(figsize=(8, 5))
for c, col in zip(ret, pal):
    p = fits[c].params.rename(clean)
    sb = p["omega"] / (1 - p["alpha"] - p["gamma"] / 2 - p["beta"])
    ax.plot(e, np.sqrt((p["omega"] + (p["alpha"] + p["gamma"] * (e < 0))
            * e**2 + p["beta"] * sb) * 252), label=c, color=col, lw=1.8)
ax.set(title="Fig. 8  News impact curves", xlabel="Previous-day shock (%)",
       ylabel="Next-day volatility (annualised %)")
ax.legend(frameon=False)
fig.savefig(OUT / "fig8_news_impact.png")
plt.close()
print("\nDone.")
