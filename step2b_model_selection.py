from pathlib import Path
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from arch import arch_model
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

OUT = Path("output")
ret = pd.read_csv(OUT / "returns_log_pct.csv", index_col=0, parse_dates=True)

SPECS = {
    "GJR(1,1) t":     dict(vol="GARCH",  p=1, o=1, q=1, dist="t"),
    "GJR(2,1) t":     dict(vol="GARCH",  p=2, o=1, q=1, dist="t"),
    "GJR(1,2) t":     dict(vol="GARCH",  p=1, o=1, q=2, dist="t"),
    "GJR(2,2) t":     dict(vol="GARCH",  p=2, o=1, q=2, dist="t"),
    "GJR(1,1) skew-t": dict(vol="GARCH", p=1, o=1, q=1, dist="skewt"),
    "EGARCH(1,1) t":  dict(vol="EGARCH", p=1, o=1, q=1, dist="t"),
}

rows = []
for c in ret:
    for name, kw in SPECS.items():
        try:
            f = arch_model(ret[c], mean="AR", lags=1, **kw).fit(disp="off")
            z = f.std_resid.dropna()
            lb2 = acorr_ljungbox(z**2, [10])["lb_pvalue"].iloc[0]
            lm = het_arch(z, nlags=10)[1]
            rows.append({"Sector": c, "Spec": name, "AIC": f.aic, "BIC": f.bic,
                         "LB z2 p": lb2, "ARCH-LM p": lm, "Pass": (lb2 > .05) and (lm > .05)})
        except Exception as e:
            rows.append({"Sector": c, "Spec": name, "AIC": np.nan, "BIC": np.nan,
                         "LB z2 p": np.nan, "ARCH-LM p": np.nan, "Pass": False})
            print("failed:", c, name, e)

res = pd.DataFrame(rows).round(4)
res.to_csv(OUT / "table2c_model_selection.csv", index=False)
for c in ret:
    print(f"\n=== {c} ===")
    print(res[res.Sector == c].drop(columns="Sector").sort_values(
        "BIC").to_string(index=False))

print("\n=== SELECTED (lowest BIC among specs that pass both tests) ===")
ok = res[res.Pass]
sel = ok.loc[ok.groupby("Sector")["BIC"].idxmin()][["Sector", "Spec", "BIC"]]
print(sel.to_string(index=False))
missing = set(ret.columns) - set(sel.Sector)
if missing:
    print("No spec passes for:", missing)
