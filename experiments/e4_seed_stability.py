"""E4: same model, same applicant, different random seed.

LIME and permutation SHAP are both sampling methods. If you run them twice
on the same declined applicant, do you get the same four reasons? A bank
has to be able to reproduce a notice it sent out.

Fold 0 of the 5-fold split, the first 80 applicants each model declines,
10 seeds per setting.
"""

import itertools

import numpy as np
import pandas as pd
from common import RESULTS, Timer, background, data, fit_both, folds, plt, save

from creditxai import explain, metrics

K = 4
N_APPLICANTS = 80
N_PERM_APPLICANTS = 40
SEEDS = range(10)
LIME_SAMPLES = [500, 1000, 5000, 20000]
PERM_EVALS = [100, 500, 2000]


def stability(reason_sets):
    """reason_sets: list over seeds of reason lists for one applicant."""
    pairs = list(itertools.combinations(reason_sets, 2))
    tops = [r[0] if r else -1 for r in reason_sets]
    modal = max(set(tops), key=tops.count)
    return {
        "pairwise_jaccard": np.mean([metrics.jaccard(a, b) for a, b in pairs]),
        "top_reason_stable": float(len(set(tops)) == 1),
        "top_reason_modal_share": tops.count(modal) / len(tops),
        "distinct_reason_sets": len({tuple(sorted(r)) for r in reason_sets}),
    }


def main():
    d = data.load()
    tr, te = folds(d.y)[0]
    Xtr, ytr = d.X[tr], d.y[tr]
    bg = background(Xtr, seed=0)
    fitted = fit_both(Xtr, ytr, seed=0)
    rows = []

    with Timer():
        for name, model in fitted.items():
            p = model.predict_proba(d.X[te])
            dec = te[p > data.COST_THRESHOLD][:N_APPLICANTS]
            for variant, disc in [("lime", True), ("lime_nodisc", False)]:
                lime = explain.Lime(Xtr, discretize=disc, seed=0)
                for ns in LIME_SAMPLES:
                    for idx in dec:
                        sets, r2 = [], []
                        for s in SEEDS:
                            lime.reseed(s)
                            sets.append(metrics.reason_codes(lime.explain(model, d.X[idx], ns), K))
                            r2.append(lime.last_score)
                        rows.append(
                            {"model": name, "method": variant, "budget": ns,
                             "applicant": idx, "lime_r2": np.mean(r2), **stability(sets)}
                        )
                    print(f"  {name} {variant} {ns} done", flush=True)

            if name == "gbm":
                for ev in PERM_EVALS:
                    for idx in dec[:N_PERM_APPLICANTS]:
                        sets = [
                            metrics.reason_codes(
                                explain.permutation_shap(model, d.X[idx], bg, seed=s, max_evals=ev)[0], K
                            )
                            for s in SEEDS
                        ]
                        rows.append({"model": name, "method": "permutation_shap", "budget": ev,
                                     "applicant": idx, "lime_r2": np.nan, **stability(sets)})
                    print(f"  gbm permutation_shap {ev} done", flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(RESULTS / "e4_raw.csv", index=False)
    summary = (
        raw.groupby(["model", "method", "budget"], sort=False)
        .agg(
            n=("applicant", "size"),
            pairwise_jaccard=("pairwise_jaccard", "mean"),
            top_reason_stable=("top_reason_stable", "mean"),
            distinct_reason_sets=("distinct_reason_sets", "mean"),
            lime_r2=("lime_r2", "mean"),
        )
        .reset_index()
    )
    save(summary, "e4_summary")
    print(summary.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 3.6))
    for (model, method), g in summary.groupby(["model", "method"], sort=False):
        ax.plot(g.budget, g.pairwise_jaccard, marker="o", label=f"{model} / {method}")
    ax.set_xscale("log")
    ax.set_xlabel("samples (LIME) or max_evals (permutation SHAP)")
    ax.set_ylabel("mean pairwise Jaccard, 10 seeds")
    ax.set_ylim(0, 1.02)
    ax.set_title("E4: do reruns give the same 4 reasons?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "e4_seed_stability.png")


if __name__ == "__main__":
    main()
