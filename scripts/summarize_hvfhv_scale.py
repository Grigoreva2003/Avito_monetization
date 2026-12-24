"""Publish all executed scenarios; cohort contrasts remain descriptive."""

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from taxi.hvfhv_analysis import analyze, read_rows
from taxi.hvfhv_experiment import save_csv
from taxi.hvfhv_data import write_json

p = argparse.ArgumentParser()
p.add_argument("--output", default="results/hvfhv_scale")
p.add_argument("--figures", default="figures/hvfhv_scale")
a = p.parse_args()
root = Path(a.output)
figs = Path(a.figures)
decision = json.loads((root / "stopping_decision.json").read_text())
sizes = [1000] + decision["tested_train_sizes"]
for n in sizes:
    out = root / f"n{n}"
    with contextlib.redirect_stdout(io.StringIO()):
        analyze(out, figs / f"n{n}")
    hs = json.loads((out / "hypotheses.json").read_text())
    for h in hs:
        h["role"] = "secondary_descriptive"
    write_json(out / "hypotheses.json", hs)
    save_csv(out / "hypotheses.csv", hs)
rs = []
for n in sizes[1:]:
    rs += read_rows(root / f"n{n}/sample_size_effect.csv")
fig, ax = plt.subplots(figsize=(9, 5))
delta = np.array([float(r["difference"]) for r in rs])
lo = np.array([float(r["ci_low"]) for r in rs])
hi = np.array([float(r["ci_high"]) for r in rs])
ax.errorbar(
    delta, np.arange(len(rs)), xerr=[delta - lo, hi - delta], fmt="o", color="#00aa66", capsize=4
)
ax.set_yticks(np.arange(len(rs)), [f"{r['scenario']}; K={r['menu_size']}" for r in rs])
ax.invert_yaxis()
ax.axvline(0, color="grey", linestyle="--")
ax.grid(axis="x", alpha=0.15)
ax.set_title(
    "ДП: 100 000 против 1 000 обучающих поездок\n97.5% парные интервалы Monte Carlo; основной сценарий — q₀=0.2, K=1"
)
ax.set_xlabel("Разница дохода, USD за моделируемую смену")
fig.tight_layout()
fig.savefig(figs / "sample_size_effect.png", dpi=180)
plt.close(fig)
print(json.dumps(decision, ensure_ascii=False))
