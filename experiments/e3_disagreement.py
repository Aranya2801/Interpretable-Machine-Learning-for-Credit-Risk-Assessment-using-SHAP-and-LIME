"""E3: do SHAP and LIME agree on the gradient boosted model?

There is no ground truth here, so this is the "disagreement problem"
setting of Krishna et al. (2022): several reasonable explainers, one
model, one applicant. If they name different reasons for the same decline,
which one goes on the letter?

Also compares across models: the logistic regression and the GBM have
almost the same AUC (e1). Do they decline people for the same reasons?
"""

import itertools

import numpy as np
import pandas as pd
from common import RESULTS, Timer, attributions, data, plt, save

from creditxai import metrics

K = 4


def pair_rows(model, A, B, name_a, name_b):
    rows = []
    for a, b in zip(A, B, strict=True):
        ra, rb = metrics.reason_codes(a, K), metrics.reason_codes(b, K)
        rows.append(
            {
                "model": model,
                "pair": f"{name_a} vs {name_b}",
                "feature_agreement": metrics.feature_agreement(a, b, K),
                "sign_agreement": metrics.sign_agreement(a, b, K),
                "rank_corr": metrics.rank_correlation(a, b),
                "reason_jaccard": metrics.jaccard(ra, rb),
                "top_reason_match": float(bool(ra) and bool(rb) and ra[0] == rb[0]),
            }
        )
    return rows


def main():
    with Timer():
        att = attributions()
    rows = []
    for model, methods in [
        ("gbm", ["tree_shap", "permutation_shap", "lime", "lime_nodisc"]),
        ("logit", ["exact_shap", "lime", "lime_nodisc"]),
    ]:
        a = att[model]
        for m1, m2 in itertools.combinations(methods, 2):
            rows += pair_rows(model, a[m1], a[m2], m1, m2)

    # same applicant, two models: logit exact SHAP vs GBM TreeSHAP,
    # restricted to applicants both models decline
    lg, gb = att["logit"], att["gbm"]
    common_idx, i_l, i_g = np.intersect1d(lg["idx"], gb["idx"], return_indices=True)
    rows += pair_rows(
        "both", lg["exact_shap"][i_l], gb["tree_shap"][i_g], "logit exact_shap", "gbm tree_shap"
    )
    rows += pair_rows(
        "both", lg["exact_shap"][i_l], gb["permutation_shap"][i_g], "logit exact_shap", "gbm permutation_shap"
    )

    raw = pd.DataFrame(rows)
    summary = raw.groupby(["model", "pair"], sort=False).mean(numeric_only=True).reset_index()
    summary.insert(2, "n", raw.groupby(["model", "pair"], sort=False).size().to_numpy())
    save(summary, "e3_summary")
    print(summary.to_string(index=False))

    # how many distinct top reasons do the four GBM explainers give per applicant?
    g = att["gbm"]
    tops = np.stack(
        [
            [metrics.reason_codes(v, 1)[0] if metrics.reason_codes(v, 1) else -1 for v in g[m]]
            for m in ["tree_shap", "permutation_shap", "lime", "lime_nodisc"]
        ],
        axis=1,
    )
    n_distinct = np.array([len(set(r)) for r in tops])
    dist = pd.DataFrame(
        {
            "distinct_top_reasons": [1, 2, 3, 4],
            "share_of_applicants": [np.mean(n_distinct == k) for k in [1, 2, 3, 4]],
        }
    )
    save(dist, "e3_top_reason_spread")
    print(dist.to_string(index=False))
    print(f"  applicants declined by both models: {len(common_idx)}")

    # how often each attribute is named as one of the four reasons
    freq = pd.DataFrame({"attribute": data.ATTRIBUTES})
    for model, methods in [("gbm", ["tree_shap", "permutation_shap", "lime", "lime_nodisc"]),
                           ("logit", ["exact_shap", "lime"])]:
        for m in methods:
            hits = np.zeros(len(data.ATTRIBUTES))
            for v in att[model][m]:
                hits[metrics.reason_codes(v, K)] += 1
            freq[f"{model}_{m}"] = hits / len(att[model][m])
    freq = freq.sort_values("gbm_tree_shap", ascending=False)
    save(freq, "e3_reason_frequency", floatfmt="{:.2f}")

    fw = data.ATTRIBUTES.index("foreign_worker")
    X = data.load().X
    print(f"  foreign workers: {X[:, fw].mean():.3f} share coded 'no' (code 1)")

    # one worked example for the README: the declined applicant where the
    # explainers disagree most on the GBM
    jac = [
        metrics.jaccard(metrics.reason_codes(a, K), metrics.reason_codes(b, K))
        for a, b in zip(g["tree_shap"], g["lime"], strict=True)
    ]
    i = int(np.argmin(jac))
    lines = [f"applicant row {int(g['idx'][i])}, GBM P(bad) = {g['p'][i]:.2f}", ""]
    for m in ["tree_shap", "permutation_shap", "lime", "lime_nodisc"]:
        rc = metrics.reason_codes(g[m][i], K)
        lines.append(f"{m:17s}: " + "; ".join(data.PRETTY_NAMES[data.ATTRIBUTES[j]] for j in rc))
    x = data.load().X[int(g["idx"][i])]
    lines += ["", "applicant:"] + [
        "  " + data.describe_value(a, x[j]) for j, a in enumerate(data.ATTRIBUTES)
    ]
    (RESULTS / "e3_example.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:6]))

    # heatmap of reason-code Jaccard for the GBM
    names = ["tree_shap", "permutation_shap", "lime", "lime_nodisc"]
    M = np.eye(len(names))
    for (i1, m1), (i2, m2) in itertools.combinations(enumerate(names), 2):
        v = summary.loc[(summary.model == "gbm") & (summary.pair == f"{m1} vs {m2}"), "reason_jaccard"]
        M[i1, i2] = M[i2, i1] = float(v.iloc[0])
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    for i1 in range(len(names)):
        for i2 in range(len(names)):
            ax.text(i2, i1, f"{M[i1, i2]:.2f}", ha="center", va="center",
                    color="white" if M[i1, i2] < 0.6 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("E3: reason-code Jaccard, GBM")
    fig.tight_layout()
    fig.savefig(RESULTS / "e3_disagreement.png")


if __name__ == "__main__":
    main()
