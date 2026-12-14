from pathlib import Path
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller
from scipy import stats
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import glob
import re
import warnings
warnings.filterwarnings("ignore")

DATA, OUT = Path("data"), Path("output")
OUT.mkdir(exist_ok=True)
NAMES = {"bank": "Bank", "it": "IT",
         "pharma": "Pharma", "fmcg": "FMCG", "auto": "Auto"}
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
plt.rcParams.update(
    {"figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight"})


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


def load(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().strip('"') for c in df.columns]
    dcol = [c for c in df.columns if c.lower().startswith("date")][0]
    pcol = [c for c in df.columns if c.lower() in ("price", "close")][0]
    df["Date"] = parse_dates(df[dcol].astype(str))
    px = pd.to_numeric(df[pcol].astype(
        str).str.replace(",", ""), errors="coerce")
    return pd.Series(px.values, index=df["Date"], name=path.stem).dropna().sort_index()


series, market = {}, None
for f in sorted(DATA.glob("*.csv")):
    low = f.stem.lower()
    print(f"Loading {f.name}")
    s = load(f)
    if "total" in low:
        market = s.rename("Market")
        continue
    key = next((v for k, v in NAMES.items()
               if re.search(rf"\b{k}\b", low)), None)
    if key:
        series[key] = s.rename(key)

prices = pd.concat(series.values(), axis=1)[list(NAMES.values())]
print("\nMissing before alignment:\n", prices.isna().sum())
# common trading calendar, no forward-fill
prices = prices.dropna()
print(
    f"\nAligned sample: {prices.index.min().date()} to {prices.index.max().date()}  ({len(prices)} days)")
ret = 100 * np.log(prices / prices.shift(1)).dropna()
ret.to_csv(OUT / "returns_log_pct.csv")
prices.to_csv(OUT / "prices_aligned.csv")
print("Largest daily moves (%):\n", ret.abs().max().round(2))

# ---------- Table 1: descriptive statistics ----------
rows = {}
for c in ret:
    r = ret[c]
    rows[c] = {"Obs": len(r), "Mean (%)": r.mean(), "Std (%)": r.std(), "Min": r.min(), "Max": r.max(),
               "Skewness": stats.skew(r), "Ex. kurtosis": stats.kurtosis(r),
               "Jarque-Bera p": stats.jarque_bera(r)[1], "ADF p (returns)": adfuller(r)[1],
               "LB(10) p, r": acorr_ljungbox(r, [10])["lb_pvalue"].iloc[0],
               "LB(10) p, r²": acorr_ljungbox(r**2, [10])["lb_pvalue"].iloc[0],
               "ARCH-LM(10) p": het_arch(r - r.mean(), nlags=10)[1],
               "Ann. return (%)": r.mean() * 252, "Ann. vol (%)": r.std() * np.sqrt(252)}
t1 = pd.DataFrame(rows).T.round(4)
t1.to_csv(OUT / "table1_descriptive.csv")
print("\n", t1.T)

pal = sns.color_palette("deep", 5)
# Fig 1: normalised prices
fig, ax = plt.subplots(figsize=(10, 5))
(100 * prices / prices.iloc[0]).plot(ax=ax, color=pal, lw=1.3)
ax.set(title="Fig. 1  Sectoral indices rebased to 100",
       xlabel="", ylabel="Index level")
ax.legend(ncol=5, frameon=False)
fig.savefig(OUT / "fig1_prices.png")
plt.close()
# Fig 2: daily returns panels (volatility clustering)
fig, axs = plt.subplots(5, 1, figsize=(10, 9), sharex=True)
for a, c, col in zip(axs, ret, pal):
    a.plot(ret[c], lw=.5, color=col)
    a.set_ylabel(c)
axs[0].set_title("Fig. 2  Daily log returns (%)")
fig.savefig(OUT / "fig2_returns.png")
plt.close()
# Fig 3: correlation heatmap
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(ret.corr(), annot=True, fmt=".2f", cmap="RdBu_r",
            vmin=-1, vmax=1, ax=ax, cbar_kws={"shrink": .8})
ax.set_title("Fig. 3  Unconditional correlations")
fig.savefig(OUT / "fig3_corr_heatmap.png")
plt.close()
# Fig 4: rolling average pairwise correlation (252d)
pairs = [(a, b) for i, a in enumerate(ret) for b in list(ret)[i + 1:]]
apc = pd.concat([ret[a].rolling(252).corr(ret[b])
                for a, b in pairs], axis=1).mean(axis=1).dropna()
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(apc, color=pal[3], lw=1.5)
ax.fill_between(apc.index, apc, apc.min(), alpha=.15, color=pal[3])
ax.set(title="Fig. 4  Average pairwise correlation (252-day rolling)",
       ylabel="Correlation")
fig.savefig(OUT / "fig4_rolling_corr.png")
plt.close()
# Fig 5: drawdowns
dd = 100 * (prices / prices.cummax() - 1)
fig, ax = plt.subplots(figsize=(10, 4.5))
dd.plot(ax=ax, color=pal, lw=1)
ax.set(title="Fig. 5  Drawdowns (%)", xlabel="")
ax.legend(ncol=5, frameon=False)
fig.savefig(OUT / "fig5_drawdowns.png")
plt.close()
# Fig 6: return distributions vs normal
fig, axs = plt.subplots(1, 5, figsize=(15, 3))
for a, c, col in zip(axs, ret, pal):
    sns.histplot(ret[c], bins=80, stat="density",
                 color=col, ax=a, edgecolor=None)
    x = np.linspace(ret[c].min(), ret[c].max(), 300)
    a.plot(x, stats.norm.pdf(x, ret[c].mean(), ret[c].std()), "k--", lw=1)
    a.set(title=c, xlabel="", ylabel="")
fig.suptitle("Fig. 6  Return distributions vs normal (dashed)", y=1.05)
fig.savefig(OUT / "fig6_distributions.png")
plt.close()
print("\nDone. Check the 'output' folder.")
