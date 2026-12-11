"""E2: LIME and sampled SHAP against a known answer.

For the logistic regression the exact interventional SHAP values are
available in closed form (creditxai.explain.linear_shap), so we can check
how close the approximate explainers get on a model where we know the truth.

Every applicant appears once in a test fold (5-fold CV). Only applicants
the model declines (P(bad) > 1/6) are explained, since those are the ones
who would receive reason codes.

Second question: even with the exact model, reason codes depend on what an
attribute is compared against. SHAP compares with the average applicant.
Scorecard practice often uses "points lost against the best possible
value" instead. We compare the two.
"""

import numpy as np
import pandas as pd
from common import RESULTS, Timer, background, data, folds, models, plt, save

from creditxai import explain, metrics

K = 4
LIME_SAMPLES = 5000
DEFAULT_KW = 0.75 * np.sqrt(len(data.ATTRIBUTES))

LIME_VARIANTS = {
    "lime": dict(discretize=True, kernel_width=None),
    "lime_kw1": dict(discretize=True, kernel_width=1.0),
    "lime_kw10": dict(discretize=True, kernel_width=10.0),
    "lime_kw100": dict(discretize=True, kernel_width=100.0),
    "lime_nodisc": dict(discretize=False, kernel_width=None),
}


def best_value_points(model, X, X_train):
    """Points lost on each attribute against the best value seen in training.

    'Best' means lowest contribution to the log-odds of default. The model
    is additive, so this is computed per attribute.
    """
    w = model.clf_.coef_.ravel()
    out = np.zeros((len(X), len(data.ATTRIBUTES)))
    Z = model.transform(X)
    Ztr = model.transform(X_train)
    for j in range(len(data.ATTRIBUTES)):
        cols = model.col_attr_ == j
        term = Z[:, cols] @ w[cols]
        best = (Ztr[:, cols] @ w[cols]).min()
        out[:, j] = term - best
    return out


def compare(name, a, truth, rows, fold, idx, score=np.nan):
    rt = metrics.reason_codes(truth, K)
    ra = metrics.reason_codes(a, K)
    rows.append(
        {
            "fold": fold,
            "applicant": idx,
            "method": name,
            "feature_agreement": metrics.feature_agreement(a, truth, K),
            "sign_agreement": metrics.sign_agreement(a, truth, K),
            "rank_agreement": metrics.rank_agreement(a, truth, K),
            "rank_corr": metrics.rank_correlation(a, truth),
            "reason_jaccard": metrics.jaccard(ra, rt),
            "top_reason_match": float(len(ra) > 0 and len(rt) > 0 and ra[0] == rt[0]),
            "numeric_in_top4": float(np.mean([j in data.NUM_IDX for j in metrics.top_k(a, K)])),
            "lime_r2": score,
            "reasons": " ".join(data.ATTRIBUTES[j] for j in ra),
        }
    )


def main():
    d = data.load()
    rows = []
    with Timer():
        for f, (tr, te) in enumerate(folds(d.y)):
            Xtr, ytr = d.X[tr], d.y[tr]
            model = models.Logit().fit(Xtr, ytr)
            bg = background(Xtr, seed=f)
            p = model.predict_proba(d.X[te])
            dec = te[p > data.COST_THRESHOLD]
            Xd = d.X[dec]

            truth = explain.linear_shap(model, Xd, bg)
            perm = explain.permutation_shap(model, Xd, bg, seed=f)
            best = best_value_points(model, Xd, Xtr)
            limes = {
                name: explain.Lime(Xtr, seed=f, **kw) for name, kw in LIME_VARIANTS.items()
            }

            for i, idx in enumerate(dec):
                compare("truth", truth[i], truth[i], rows, f, idx)
                compare("permutation_shap", perm[i], truth[i], rows, f, idx)
                compare("best_value_reference", best[i], truth[i], rows, f, idx)
                for name, lime in limes.items():
                    w = lime.explain(model, d.X[idx], num_samples=LIME_SAMPLES)
                    compare(name, w, truth[i], rows, f, idx, score=lime.last_score)
            print(f"  fold {f}: {len(dec)} declined applicants", flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(RESULTS / "e2_raw.csv.gz", index=False)
    order = ["truth", "permutation_shap", "best_value_reference", *LIME_VARIANTS]
    summary = (
        raw.groupby("method")
        .mean(numeric_only=True)
        .drop(columns=["fold", "applicant"])
        .reindex(order)
        .reset_index()
    )
    summary.insert(1, "n", raw.groupby("method").size().reindex(order).to_numpy())
    save(summary, "e2_summary")
    print(summary.to_string(index=False))

    # how often each attribute is one of the four reasons, per method
    cols = ["truth", "best_value_reference", "lime", "lime_nodisc"]
    freq = pd.DataFrame({"attribute": data.ATTRIBUTES})
    for m in cols:
        reasons = raw.loc[raw.method == m, "reasons"].fillna("").str.split()
        freq[m] = [reasons.apply(lambda r, a=a: a in r).mean() for a in data.ATTRIBUTES]
    freq = freq.sort_values("truth", ascending=False)
    save(freq, "e2_reason_frequency", floatfmt="{:.2f}")

    show = ["permutation_shap", "best_value_reference", *LIME_VARIANTS]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    s = summary.set_index("method").loc[show]
    x = np.arange(len(show))
    ax.bar(x - 0.2, s.feature_agreement, 0.4, label="top-4 feature agreement")
    ax.bar(x + 0.2, s.reason_jaccard, 0.4, label="reason-code Jaccard")
    ax.set_xticks(x, show, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("agreement with exact SHAP")
    ax.set_title("E2: logistic regression, declined applicants")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "e2_ground_truth.png")


if __name__ == "__main__":
    main()
