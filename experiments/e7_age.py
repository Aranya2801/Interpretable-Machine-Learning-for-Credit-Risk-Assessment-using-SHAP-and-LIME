"""E7: age, and what happens when you take it out.

Age is a protected characteristic under ECOA (with some exceptions for
scoring systems), and the German data also has a personal status/sex
attribute. The common shortcut is "fairness through unawareness": drop the
sensitive columns. Two questions:

1. Does dropping age and personal_status close the gap in decline rates
   between applicants aged <= 25 and the rest?
2. If not, which attributes pick up the age signal? SHAP makes this easy
   to see: compare mean attributions for young and older applicants in the
   model that never saw age.

5 x 5-fold repeated CV, out-of-fold predictions.
"""

import pandas as pd
from common import RESULTS, Timer, background, data, models, plt, save
from sklearn.model_selection import RepeatedStratifiedKFold

from creditxai import explain, metrics

DROP = ["age", "personal_status"]


def blind(X):
    X = X.copy()
    for a in DROP:
        X[:, data.ATTRIBUTES.index(a)] = 0.0
    return X


def main():
    d = data.load()
    young = data.age_group(d.X)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=7)
    rows, shap_rows = [], []
    with Timer():
        for i, (tr, te) in enumerate(cv.split(d.X, d.y)):
            for variant in ["all", "unaware"]:
                X = d.X if variant == "all" else blind(d.X)
                for name in ["logit", "gbm"]:
                    m = models.make(name, seed=i).fit(X[tr], d.y[tr])
                    p = m.predict_proba(X[te])
                    dec = p > data.COST_THRESHOLD
                    yt, gt = d.y[te], young[te]
                    good = yt == 0
                    rows.append(
                        {
                            "fold": i, "variant": variant, "model": name,
                            "auc": metrics.scores(yt, p)["auc"],
                            "decline_young": dec[gt == 1].mean(),
                            "decline_older": dec[gt == 0].mean(),
                            # declines among applicants who in fact repaid
                            "good_declined_young": dec[good & (gt == 1)].mean(),
                            "good_declined_older": dec[good & (gt == 0)].mean(),
                        }
                    )
                    if variant == "unaware":
                        if name == "logit":
                            a = explain.linear_shap(m, X[te], background(X[tr], seed=i))
                        else:
                            a = explain.tree_shap(m, X[te])
                        diff = a[gt == 1].mean(axis=0) - a[gt == 0].mean(axis=0)
                        for j, attr in enumerate(data.ATTRIBUTES):
                            shap_rows.append(
                                {"fold": i, "model": name, "attribute": attr, "young_minus_older": diff[j]}
                            )
            if i % 5 == 4:
                print(f"  {i + 1}/25 folds", flush=True)

    raw = pd.DataFrame(rows)
    raw["decline_gap"] = raw.decline_young - raw.decline_older
    raw["good_declined_gap"] = raw.good_declined_young - raw.good_declined_older
    summary = (
        raw.groupby(["model", "variant"], sort=False)
        .mean(numeric_only=True)
        .drop(columns="fold")
        .reset_index()
    )
    save(summary, "e7_summary")
    print(summary.to_string(index=False))
    print(f"  applicants aged <= 25: {young.sum()} of {len(young)}; "
          f"bad rate young {d.y[young == 1].mean():.3f}, older {d.y[young == 0].mean():.3f}")

    sh = pd.DataFrame(shap_rows).groupby(["model", "attribute"]).young_minus_older.mean().reset_index()
    proxies = (
        sh.assign(abs_diff=sh.young_minus_older.abs())
        .sort_values(["model", "abs_diff"], ascending=[True, False])
        .groupby("model")
        .head(5)
        .drop(columns="abs_diff")
    )
    save(proxies, "e7_proxies")
    print(proxies.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 3.4))
    labels, vals, errs = [], [], []
    for (name, variant), g in raw.groupby(["model", "variant"], sort=False):
        labels.append(f"{name}\n{variant}")
        vals.append(g.decline_gap.mean())
        errs.append(g.decline_gap.std())
    ax.bar(range(len(vals)), vals, yerr=errs, capsize=3)
    ax.set_xticks(range(len(vals)), labels)
    ax.set_ylabel("decline rate: age <= 25 minus older")
    ax.set_title("E7: dropping age and personal status")
    fig.tight_layout()
    fig.savefig(RESULTS / "e7_age_gap.png")


if __name__ == "__main__":
    main()
