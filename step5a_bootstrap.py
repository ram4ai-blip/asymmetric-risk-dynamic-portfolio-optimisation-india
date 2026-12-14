import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("output")
G = pd.read_csv(OUT / "oos_daily_gross.csv", index_col=0, parse_dates=True)
TR = pd.read_csv(OUT / "oos_trade_abs.csv", index_col=0, parse_dates=True)
# 10 bp main case, rf = 0 (placeholder)
COST_BPS, B, BLOCKS, SEED = 10, 5000, [5, 10, 20], 42
NET = G - COST_BPS / 1e4 * TR
X, cols = NET.values, list(NET.columns)
T = len(NET)
K = int(round(T * 0.05))
rng = np.random.default_rng(SEED)


def stationary_idx(L):
    idx = np.empty((B, T), dtype=np.int32)
    idx[:, 0] = rng.integers(0, T, B)
    for t in range(1, T):
        new = rng.random(B) < 1.0 / L
        idx[:, t] = np.where(new, rng.integers(
            0, T, B), (idx[:, t - 1] + 1) % T)
    return idx


STATS = {"Sharpe": lambda x: x.mean(-1) / x.std(-1, ddof=1) * np.sqrt(252),
         "Ann. vol (%)": lambda x: 100 * x.std(-1, ddof=1) * np.sqrt(252),
         "CVaR95 daily (%)": lambda x: np.partition(-100 * x, T - K, axis=-1)[..., T - K:].mean(-1)}
PAIRS = [("P4 ADCC-MV", "P3 DCC-MV"), ("P4 ADCC-MV", "P2 Static MV"), ("P4 ADCC-MV", "P1 Equal-weight"),
         ("P3 DCC-MV", "P2 Static MV"), ("P3 DCC-MV", "P1 Equal-weight"),
         ("P5 ADCC-CVaR", "P4 ADCC-MV"), ("P5 ADCC-CVaR", "P2 Static MV")]
res = {}
for L in BLOCKS:
    idx = stationary_idx(L)
    print(f"block length {L} done")
    for a, b in PAIRS:
        xa, xb = X[:, cols.index(a)], X[:, cols.index(b)]
        for sn, f in STATS.items():
            d = f(xa) - f(xb)
            db = f(xa[idx]) - f(xb[idx])
            p = np.mean(np.abs(db - d) >= abs(d))
            r = res.setdefault((f"{a} - {b}", sn), {"Diff": d})
            r[f"p (L={L})"] = p
            if L == 10:
                r["CI low"], r["CI high"] = np.percentile(db, [2.5, 97.5])
t5 = pd.DataFrame(res).T[["Diff", "CI low", "CI high"] +
                         [f"p (L={L})" for L in BLOCKS]].round(4)
t5.to_csv(OUT / "table5_bootstrap.csv")
print("\nTABLE 5: differences (first minus second), net of 10 bp\n", t5.to_string())
