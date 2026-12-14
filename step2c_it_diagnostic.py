from pathlib import Path
from statsmodels.stats.diagnostic import acorr_ljungbox
from arch.univariate import ARX, HARCH, StudentsT
from arch import arch_model
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

y = pd.read_csv(Path("output") / "returns_log_pct.csv",
                index_col=0, parse_dates=True)["IT"]
LAGS = [1, 2, 3, 5, 10, 15, 20]


def lb(f):
    z = f.std_resid.dropna()
    return acorr_ljungbox(z**2, LAGS)["lb_pvalue"].round(4)


print("A) GJR(1,1) t: Ljung-Box p on squared residuals, by lag")
base = arch_model(y, mean="AR", lags=1, vol="GARCH", p=1,
                  o=1, q=1, dist="t").fit(disp="off")
print(lb(base).to_string())

print("\nB) Alternative specifications (BIC, LB p at lags 5/10/20)")
fits = {"GJR(1,1) t": base,
        "GJR(1,1,3) t": arch_model(y, mean="AR", lags=1, vol="GARCH", p=1, o=1, q=3, dist="t").fit(disp="off"),
        "GJR(3,1,1) t": arch_model(y, mean="AR", lags=1, vol="GARCH", p=3, o=1, q=1, dist="t").fit(disp="off")}
try:
    fits["FIGARCH t"] = arch_model(
        y, mean="AR", lags=1, vol="FIGARCH", p=1, q=1, dist="t").fit(disp="off")
except Exception as e:
    print("FIGARCH failed:", e)
try:
    m = ARX(y, lags=1)
    m.volatility = HARCH(lags=[1, 5, 22])
    m.distribution = StudentsT()
    fits["HARCH(1,5,22) t"] = m.fit(disp="off")
except Exception as e:
    print("HARCH failed:", e)
for k, f in fits.items():
    p = lb(f)
    print(
        f"{k:18s} BIC={f.bic:8.1f}  p5={p[5]:.4f}  p10={p[10]:.4f}  p20={p[20]:.4f}")

print("\nC) GJR(1,1) t on two halves (parameter stability)")
for name, s in {"2016-2020": y[:"2020-12-31"], "2021-2026": y["2021-01-01":]}.items():
    f = arch_model(s, mean="AR", lags=1, vol="GARCH", p=1,
                   o=1, q=1, dist="t").fit(disp="off")
    pr = f.params
    print(f"{name}: omega={pr['omega']:.4f} alpha={pr['alpha[1]']:.4f} gamma={pr['gamma[1]']:.4f} "
          f"beta={pr['beta[1]']:.4f} nu={pr['nu']:.2f} | LB p10={lb(f)[10]:.4f}")
