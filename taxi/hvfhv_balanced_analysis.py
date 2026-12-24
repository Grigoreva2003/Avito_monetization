"""Paired sample-size comparison; primary endpoint fixed before March."""

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .hvfhv_analysis import analyze, read_rows, compare
from .hvfhv_experiment import save_csv
from .hvfhv_data import write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/hvfhv_balanced")
    p.add_argument("--figures", default="figures/hvfhv_balanced")
    a = p.parse_args()
    root = Path(a.output)
    figs = Path(a.figures)
    for cohort in ["large", "control"]:
        analyze(root / cohort, figs / cohort)
        # The reused per-cohort contrasts are diagnostics; only root G1 is primary.
        hs = json.loads((root / cohort / "hypotheses.json").read_text())
        for h in hs:
            h["role"] = "secondary_descriptive"
        write_json(root / cohort / "hypotheses.json", hs)
        save_csv(root / cohort / "hypotheses.csv", hs)
    c = json.loads((root / "large/frozen.json").read_text())["config"]
    cf = json.loads((root / "control/frozen.json").read_text())
    lf = json.loads((root / "large/frozen.json").read_text())
    assert lf["data_sha256"]["2024-02"] == cf["data_sha256"]["2024-02"]
    assert lf["target_sha256"] == cf["target_sha256"]
    assert (
        json.loads((root / "large/test_complete.json").read_text())["test_pool_sha256"]
        == json.loads((root / "control/test_complete.json").read_text())["test_pool_sha256"]
    )
    rows = {co: read_rows(root / co / "test_episodes.csv") for co in ["large", "control"]}

    def rewards(co, s, k, m):
        rs = sorted(
            (
                r
                for r in rows[co]
                if r["scenario"] == s and int(r["menu_size"]) == k and r["method"] == m
            ),
            key=lambda r: int(r["seed"]),
        )
        assert [int(r["seed"]) for r in rs] == list(range(c["test_episodes"]))
        return np.array([float(r["reward"]) for r in rs])

    idx = np.random.default_rng(c["bootstrap_seed"]).integers(
        0, c["test_episodes"], (c["bootstrap_repetitions"], c["test_episodes"])
    )
    effects = []
    for s in c["arrival_scenarios"]:
        for k in c["menu_sizes"]:
            effects.append(
                compare(
                    rewards("large", s["name"], k, "dp"),
                    rewards("control", s["name"], k, "dp"),
                    idx,
                    scenario=s["name"],
                    menu_size=k,
                    contrast="DP train 10000 - DP train 1000",
                )
            )
    save_csv(root / "sample_size_effect.csv", effects)
    r = lambda co, k, m: rewards(co, "volume_q020", k, m)
    specs = [
        (
            "G1",
            "DP train 10000 - DP train 1000",
            "primary",
            r("large", 1, "dp"),
            r("control", 1, "dp"),
        ),
        (
            "G2",
            "Large DP - tuned USD/min",
            "secondary_descriptive",
            r("large", 1, "dp"),
            r("large", 1, "per_minute"),
        ),
        (
            "G3",
            "Large DP - pooled DP",
            "secondary_descriptive",
            r("large", 1, "dp"),
            r("large", 1, "dp_no_zone"),
        ),
        (
            "G4",
            "Large DP K=3 - K=1",
            "secondary_descriptive",
            r("large", 3, "dp"),
            r("large", 1, "dp"),
        ),
    ]
    hs = [
        compare(x, y, idx, hypothesis=h, contrast=label, role=role)
        for h, label, role, x, y in specs
    ]
    write_json(root / "hypotheses.json", hs)
    save_csv(root / "hypotheses.csv", hs)
    fig, ax = plt.subplots(figsize=(9, 5))
    delta = np.array([r["difference"] for r in effects])
    low = np.array([r["ci_low"] for r in effects])
    high = np.array([r["ci_high"] for r in effects])
    ax.errorbar(
        delta, np.arange(8), xerr=[delta - low, high - delta], fmt="o", capsize=4, color="#00aa66"
    )
    ax.set_yticks(np.arange(8), [r["scenario"] + "; K=" + str(r["menu_size"]) for r in effects])
    ax.invert_yaxis()
    ax.axvline(0, color="grey", linestyle="--")
    ax.grid(axis="x", alpha=0.15)
    ax.set_xlabel("ДП: 10 000 − 1 000 обучающих поездок, USD за смену")
    ax.set_title(
        "Одинаковые 3 зоны, доли маршрутов и мартовские предложения\n95% парные интервалы Monte Carlo"
    )
    fig.tight_layout()
    fig.savefig(figs / "sample_size_effect.png", dpi=180)
    plt.close(fig)
    print("PRIMARY_AND_SECONDARY", json.dumps(hs, ensure_ascii=False))


if __name__ == "__main__":
    main()
