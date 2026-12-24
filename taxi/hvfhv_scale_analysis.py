"""Two-look, Bonferroni-adjusted conditional paired bootstrap inference."""

import argparse
import json
from pathlib import Path
import numpy as np
from .hvfhv_analysis import read_rows
from .hvfhv_experiment import save_csv
from .hvfhv_data import write_json


def paired_interval(a, b, indices, alpha=0.025):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Paired one-dimensional outcomes required")
    d = a - b
    low, high = np.quantile(d[indices].mean(axis=1), [alpha / 2, 1 - alpha / 2])
    return dict(
        n=len(a),
        a_mean=float(a.mean()),
        b_mean=float(b.mean()),
        difference=float(d.mean()),
        difference_sd=float(d.std(ddof=1)),
        ci_low=float(low),
        ci_high=float(high),
        confidence=1 - alpha,
        relative_percent=float(100 * d.mean() / b.mean()),
        supported=bool(low > 0),
    )


def assess(root, n):
    root = Path(root)
    path = root / f"n{n}"
    f = json.loads((path / "frozen.json").read_text())
    c = f["config"]
    ctrl = root / "n1000"
    cf = json.loads((ctrl / "frozen.json").read_text())
    assert f["target_sha256"] == cf["target_sha256"]
    assert f["data_sha256"]["2024-02"] == cf["data_sha256"]["2024-02"]
    assert (
        json.loads((path / "test_complete.json").read_text())["test_pool_sha256"]
        == json.loads((ctrl / "test_complete.json").read_text())["test_pool_sha256"]
    )

    def read(p):
        rows = read_rows(p / "test_episodes.csv")
        groups = {}
        for r in rows:
            groups.setdefault((r["scenario"], int(r["menu_size"]), r["method"]), []).append(r)
        result = {}
        for key, rs in groups.items():
            rs.sort(key=lambda r: int(r["seed"]))
            assert [int(r["seed"]) for r in rs] == list(range(c["test_episodes"]))
            result[key] = np.array([float(r["reward"]) for r in rs])
        return result

    a = read(path)
    b = read(ctrl)
    idx = np.random.default_rng(c["bootstrap_seed"]).integers(
        0, c["test_episodes"], (c["bootstrap_repetitions"], c["test_episodes"])
    )
    key = ("volume_q020", 1, "dp")
    primary = dict(
        train_size=n,
        control_train_size=1000,
        scenario=key[0],
        menu_size=1,
        method="dp",
        role="primary",
        family_tests=2,
        **paired_interval(a[key], b[key], idx),
        uncertainty="Conditional Monte Carlo; not training-sample or causal uncertainty",
    )
    write_json(path / "primary_comparison.json", primary)
    effects = []
    for key in a:
        if key[2] == "dp":
            effects.append(
                dict(
                    train_size=n,
                    scenario=key[0],
                    menu_size=key[1],
                    role="primary" if key == ("volume_q020", 1, "dp") else "secondary_descriptive",
                    **paired_interval(a[key], b[key], idx),
                )
            )
    save_csv(path / "sample_size_effect.csv", effects)
    return primary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/hvfhv_scale")
    p.add_argument("--train-size", type=int, choices=[100000, 300000], required=True)
    a = p.parse_args()
    print(json.dumps(assess(a.output, a.train_size), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
