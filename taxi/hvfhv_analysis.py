"""Conditional paired inference for the compact empirical HVFHV simulator."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .hvfhv_experiment import save_csv
from .hvfhv_data import write_json

NAMES = {
    "all": "Первый допустимый",
    "per_minute": "Порог $/мин",
    "per_km": "Порог $/км",
    "dp": "ДП",
    "dp_no_zone": "ДП без района",
    "dp_beta1": "ДП, β=1",
}


def read_rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def compare(a, b, indices, **labels):
    a = np.asarray(a)
    b = np.asarray(b)
    delta = a - b
    low, high = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
    return dict(
        **labels,
        n=len(a),
        a_mean=float(a.mean()),
        b_mean=float(b.mean()),
        difference=float(delta.mean()),
        difference_sd=float(delta.std(ddof=1)),
        ci_low=float(low),
        ci_high=float(high),
        relative_percent=float(100 * delta.mean() / b.mean()),
        supported=bool(low > 0),
        uncertainty="Monte Carlo conditional on fixed trip pools, frequencies and fitted models",
    )


def analyze(out, figures):
    f = json.loads((out / "frozen.json").read_text())
    c = f["config"]
    test = read_rows(out / "test_episodes.csv")
    val = read_rows(out / "validation_episodes.csv")
    summary = []
    grouped = {}
    for row in val + test:
        key = (row["split"], row["scenario"], int(row["menu_size"]), row["method"])
        grouped.setdefault(key, []).append(row)
    for (split, scenario, k, method), rows in sorted(grouped.items()):
        rows.sort(key=lambda r: int(r["seed"]))
        rec = dict(split=split, scenario=scenario, menu_size=k, method=method, n=len(rows))
        for metric in [
            "reward",
            "income_per_hour",
            "pay",
            "rides",
            "waiting_minutes",
            "km",
            "distance_rounded",
            "time_violation",
            "distance_violation",
        ]:
            x = np.array([float(r[metric]) for r in rows])
            rec[metric + "_mean"] = float(x.mean())
            rec[metric + "_sd"] = float(x.std(ddof=1))
            rec[metric + "_max"] = float(x.max())
        summary.append(rec)
    save_csv(out / "summary.csv", summary)
    write_json(out / "summary.json", summary)

    def rewards(scenario, k, method):
        return np.array([float(r["reward"]) for r in grouped["test", scenario, k, method]])

    idx = np.random.default_rng(c["bootstrap_seed"]).integers(
        0, c["test_episodes"], (c["bootstrap_repetitions"], c["test_episodes"])
    )
    comparisons = []
    for scenario in c["arrival_scenarios"]:
        name = scenario["name"]
        for k in c["menu_sizes"]:
            for baseline in ["all", "per_minute", "per_km", "dp_no_zone", "dp_beta1"]:
                comparisons.append(
                    compare(
                        rewards(name, k, "dp"),
                        rewards(name, k, baseline),
                        idx,
                        scenario=name,
                        menu_size=k,
                        baseline=baseline,
                    )
                )
    save_csv(out / "comparisons.csv", comparisons)
    write_json(out / "comparisons.json", comparisons)
    h1 = compare(
        rewards("volume_q020", 1, "dp"),
        rewards("volume_q020", 1, "per_minute"),
        idx,
        hypothesis="H1",
        contrast="DP - tuned per-minute; K=1; volume_q020",
        role="primary",
    )
    h2 = compare(
        rewards("volume_q020", 1, "dp"),
        rewards("volume_q020", 1, "dp_no_zone"),
        idx,
        hypothesis="H2",
        contrast="DP - pooled DP; K=1; volume_q020",
        role="secondary_descriptive",
    )
    h3 = compare(
        rewards("volume_q020", 3, "dp"),
        rewards("volume_q020", 1, "dp"),
        idx,
        hypothesis="H3",
        contrast="DP K=3 - DP K=1; volume_q020",
        role="secondary_descriptive",
    )
    write_json(out / "hypotheses.json", [h1, h2, h3])
    save_csv(out / "hypotheses.csv", [h1, h2, h3])
    menus = [
        compare(
            rewards(s["name"], 3, "dp"),
            rewards(s["name"], 1, "dp"),
            idx,
            scenario=s["name"],
            contrast="DP K=3 - K=1",
        )
        for s in c["arrival_scenarios"]
    ]
    save_csv(out / "alternative_gain.csv", menus)
    violations = sum(
        float(r["time_violation"]) > 0 or float(r["distance_violation"]) > 0 for r in test
    )
    checks = dict(
        policy_episodes=len(test),
        independent_random_fields=c["test_episodes"],
        raw_test_trips=c["month_sample_sizes"]["2024-03"],
        violations=violations,
        no_test_tuning=True,
        all_comparisons_published=True,
        uncertainty="conditional Monte Carlo; excludes dataset sampling, availability assumptions and forecast error",
    )
    write_json(out / "checks.json", checks)
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    scenarios = [x["name"] for x in c["arrival_scenarios"]]
    labels = {
        "volume_q010": "q₀=0.1, объём",
        "volume_q020": "q₀=0.2, объём",
        "volume_q040": "q₀=0.4, объём",
        "flat_q020": "q=0.2, постоянная",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, k in zip(axes, [1, 3]):
        rows = [r for r in comparisons if r["menu_size"] == k and r["baseline"] == "per_minute"]
        x = np.array([r["difference"] for r in rows])
        lo = np.array([r["ci_low"] for r in rows])
        hi = np.array([r["ci_high"] for r in rows])
        ax.errorbar(x, np.arange(4), xerr=[x - lo, hi - x], fmt="o", color="#00aa66", capsize=4)
        ax.axvline(0, color="#777777", linestyle="--")
        ax.set_yticks(np.arange(4), [labels[s] for s in scenarios])
        ax.invert_yaxis()
        ax.set_title(f"{k} кандидат(а)")
        ax.set_xlabel("ДП − порог $/мин, USD за смену")
        ax.grid(axis="x", alpha=0.15)
    fig.suptitle("Март: парные 95% интервалы Monte Carlo при фиксированной выборке")
    fig.tight_layout()
    fig.savefig(figures / "paired_intervals.png", dpi=180)
    plt.close(fig)
    methods = list(NAMES)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, k in zip(axes, [1, 3]):
        rows = {
            r["method"]: r
            for r in summary
            if r["split"] == "test" and r["scenario"] == "volume_q020" and r["menu_size"] == k
        }
        y = [rows[m]["reward_mean"] for m in methods]
        bars = ax.barh(
            np.arange(len(methods)),
            y,
            color=["#c9d0d5" if m != "dp" else "#00cc66" for m in methods],
        )
        ax.set_yticks(np.arange(len(methods)), [NAMES[m] for m in methods])
        ax.invert_yaxis()
        ax.set_xlim(0, max(y) * 1.25)
        ax.bar_label(bars, fmt="%.1f", padding=3)
        ax.set_title(f"K={k}; q₀=0.2, масштабирование по объёму")
        ax.set_xlabel("Средний чистый доход, USD за 8 часов")
    fig.tight_layout()
    fig.savefig(figures / "reward_by_policy.png", dpi=180)
    plt.close(fig)
    tuning = read_rows(out / "validation_tuning.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, method in zip(axes, ["per_minute", "per_km", "dp"]):
        for k in [1, 3]:
            rows = [
                r
                for r in tuning
                if r["scenario"] == "volume_q020"
                and int(r["menu_size"]) == k
                and r["method"] == method
            ]
            ax.plot(
                [float(r["parameter"]) for r in rows],
                [float(r["mean_reward"]) for r in rows],
                marker=".",
                label=f"K={k}",
            )
        ax.set_title(NAMES[method])
        ax.set_xlabel("Параметр")
        ax.grid(alpha=0.15)
        ax.legend()
    axes[0].set_ylabel("Февраль: средний доход, USD")
    fig.tight_layout()
    fig.savefig(figures / "validation_tuning.png", dpi=180)
    plt.close(fig)
    print(json.dumps([h1, h2, h3], ensure_ascii=False, indent=2))
    print("Violations:", violations)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/hvfhv_small")
    p.add_argument("--figures", default="figures/hvfhv_small")
    a = p.parse_args()
    analyze(Path(a.output), Path(a.figures))


if __name__ == "__main__":
    main()
