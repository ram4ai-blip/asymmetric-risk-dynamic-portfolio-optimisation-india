import io
import re
import contextlib
import traceback
from pathlib import Path
import pandas as pd

src0 = Path("step4_backtest.py").read_text(encoding="utf-8")
assert "QUICK = False" in src0, "Set QUICK = False in step4_backtest.py first"
CONFIGS = {"cap30": {"CAP = 0.40": "CAP = 0.30"}, "cap50": {"CAP = 0.40": "CAP = 0.50"},
           "window756": {"WINDOW = 1260": "WINDOW = 756"}, "no_IT": {}}


def patch(src, old, new):
    assert old in src, f"patch target not found: {old}"
    return src.replace(old, new)


frames = {"base": pd.read_csv("output/table4_performance.csv", index_col=0)}
for name, edits in CONFIGS.items():
    done = Path(f"output_{name}") / "table4_performance.csv"
    if done.exists():
        print(f"{name}: already done, skipping", flush=True)
        frames[name] = pd.read_csv(done, index_col=0)
        continue
    print(f"Running {name} ...", flush=True)
    src = patch(src0, 'OUT = Path("output")',
                f'OUT = Path("output_{name}"); OUT.mkdir(exist_ok=True)')
    src = patch(src, 'pd.read_csv(OUT / "returns_log_pct.csv"',
                'pd.read_csv(Path("output") / "returns_log_pct.csv"')
    for old, new in edits.items():
        src = patch(src, old, new)
    if name == "no_IT":
        src, n = re.subn(r"(sectors\s*=\s*list\(ret\.columns\))",
                         r'ret = ret.drop(columns=["IT"]); \1', src, count=1)
        if n == 0:
            print(
                "Could not find the sectors line. Lines in step4_backtest.py that mention ret.columns:")
            for line in src0.splitlines():
                if "ret.columns" in line:
                    print("   ", repr(line))
            raise SystemExit
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(src, f"step4_{name}", "exec"), {
                 "__name__": "__main__"})
        frames[name] = pd.read_csv(done, index_col=0)
    except Exception:
        print(f"  {name} FAILED:\n", traceback.format_exc()[-1200:])
    Path(f"output_{name}").mkdir(exist_ok=True)
    (Path(f"output_{name}") /
     "log.txt").write_text(buf.getvalue(), encoding="utf-8")

cols = ["Sharpe", "Ann. vol (%)", "CVaR95 daily (%)",
        "Max drawdown (%)", "Avg monthly turnover (%)"]
summary = pd.concat({k: v[cols] for k, v in frames.items()}).round(3)
summary.to_csv("output/table6_robustness.csv")
print("\nTABLE 6: robustness (net of 10 bp, rf = 0 placeholder)\n", summary.to_string())
