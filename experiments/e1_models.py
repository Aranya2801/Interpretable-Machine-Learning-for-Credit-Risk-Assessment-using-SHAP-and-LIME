"""E1: how much does a black box buy on German Credit?

10 x 5-fold repeated stratified CV. Before spending effort explaining a
gradient boosted model, check that it is actually better than a logistic
regression, which needs no post-hoc explanation at all.
"""

import numpy as np
import pandas as pd
from common import RESULTS, Timer, data, models, plt, save
from sklearn.model_selection import RepeatedStratifiedKFold

from creditxai import metrics

N_SPLITS, N_REPEATS = 5, 10

CANDIDATES = {
    "logit": lambda s: models.Logit(),
    "gbm": lambda s: models.GBM(seed=s),
    "gbm_defaults": lambda s: models.GBM(
        seed=s,
        n_estimators=100,
        learning_rate=0.1,
        num_leaves=31,
        min_child_samples=20,
        subsample=1.0,
        colsample_bytree=1.0,
        reg_lambda=0.0,
        cat_smooth=10,
        min_data_per_group=100,
        max_cat_threshold=32,
    ),
    "forest": lambda s: models.Forest(seed=s),
}


def main():
    d = data.load()
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=42)
    rows = []
    with Timer():
        for i, (tr, te) in enumerate(cv.split(d.X, d.y)):
            for name, make in CANDIDATES.items():
                m = make(i).fit(d.X[tr], d.y[tr])
                p = m.predict_proba(d.X[te])
                rows.append({"fold": i, "model": name, **metrics.scores(d.y[te], p)})
            if i % 10 == 9:
                print(f"  {i + 1}/{N_SPLITS * N_REPEATS} folds", flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(RESULTS / "e1_raw.csv", index=False)

    summary = (
        raw.groupby("model")
        .agg(
            auc=("auc", "mean"),
            auc_sd=("auc", "std"),
            brier=("brier", "mean"),
            cost=("cost", "mean"),
            cost_sd=("cost", "std"),
            decline_rate=("decline_rate", "mean"),
        )
        .reindex(list(CANDIDATES))
        .reset_index()
    )
    save(summary, "e1_summary")
    print(summary.to_string(index=False))

    # corrected resampled t-tests against logistic regression
    n_test = len(d.y) // N_SPLITS
    n_train = len(d.y) - n_test
    tests = []
    base = raw[raw.model == "logit"].set_index("fold")
    for name in CANDIDATES:
        if name == "logit":
            continue
        other = raw[raw.model == name].set_index("fold")
        for metric in ["auc", "cost"]:
            diff = (other[metric] - base[metric]).to_numpy()
            t, p = metrics.corrected_ttest(diff, n_train, n_test)
            tests.append(
                {"model": name, "metric": metric, "diff_vs_logit": diff.mean(), "t": t, "p": p}
            )
    tests = pd.DataFrame(tests)
    save(tests, "e1_tests")
    print(tests.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 3.2))
    order = list(CANDIDATES)
    ax.boxplot([raw[raw.model == m].auc for m in order], showfliers=False)
    ax.set_xticks(range(1, len(order) + 1), order)
    ax.set_ylabel("test AUC (50 folds)")
    ax.set_title("E1: German Credit, 10 x 5-fold CV")
    fig.tight_layout()
    fig.savefig(RESULTS / "e1_auc.png")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
