"""E5: retrain the model, keep the applicant. Do the reasons survive?

Banks retrain scorecards on fresh samples. Here the "fresh sample" is a
bootstrap of the same 800 training rows, which is a mild version of that.
For the GBM we also retrain on identical data with a different random seed
(row and column subsampling), which is pure algorithmic noise.

The explanations are exact for each model (linear SHAP / TreeSHAP), so any
change in the reasons comes from the model, not from the explainer.
"""

import numpy as np
import pandas as pd
from common import RESULTS, Timer, background, data, folds, models, plt, save

from creditxai import explain, metrics

K = 4
B = 50


def explain_model(model, X, bg):
    if isinstance(model, models.Logit):
        return explain.linear_shap(model, X, bg)
    return explain.tree_shap(model, X)


def main():
    d = data.load()
    rows = []
    with Timer():
        for f, (tr, te) in enumerate(folds(d.y)):
            Xtr, ytr = d.X[tr], d.y[tr]
            bg = background(Xtr, seed=f)
            Xte = d.X[te]
            refs = {"logit": models.Logit().fit(Xtr, ytr), "gbm": models.GBM(seed=0).fit(Xtr, ytr)}
            for scheme in ["bootstrap", "seed_only"]:
                for name, ref in refs.items():
                    if scheme == "seed_only" and name == "logit":
                        continue  # deterministic, nothing to vary
                    p_ref = ref.predict_proba(Xte)
                    dec = p_ref > data.COST_THRESHOLD
                    a_ref = explain_model(ref, Xte[dec], bg)
                    r_ref = [metrics.reason_codes(a, K) for a in a_ref]

                    kept = np.zeros(dec.sum())
                    jac = np.zeros(dec.sum())
                    top = np.zeros(dec.sum())
                    same = np.zeros(dec.sum())
                    for b in range(B):
                        rng = np.random.default_rng(1000 * f + b)
                        if scheme == "bootstrap":
                            s = rng.integers(0, len(tr), len(tr))
                        else:
                            s = np.arange(len(tr))
                        if name == "logit":
                            m = models.Logit()
                        elif scheme == "bootstrap":
                            m = models.GBM(seed=0)  # only the data changes
                        else:
                            m = models.GBM(seed=b + 1)  # only the seed changes
                        m.fit(Xtr[s], ytr[s])
                        kept += m.predict_proba(Xte[dec]) > data.COST_THRESHOLD
                        a = explain_model(m, Xte[dec], bg)
                        for i, ai in enumerate(a):
                            r = metrics.reason_codes(ai, K)
                            jac[i] += metrics.jaccard(r, r_ref[i])
                            top[i] += float(bool(r) and bool(r_ref[i]) and r[0] == r_ref[i][0])
                            same[i] += float(set(r) == set(r_ref[i]))
                    for i, idx in enumerate(te[dec]):
                        rows.append(
                            {
                                "fold": f,
                                "scheme": scheme,
                                "model": name,
                                "applicant": idx,
                                "p_ref": p_ref[dec][i],
                                "decision_kept": kept[i] / B,
                                "reason_jaccard": jac[i] / B,
                                "top_reason_kept": top[i] / B,
                                "same_four_reasons": same[i] / B,
                            }
                        )
            print(f"  fold {f} done", flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(RESULTS / "e5_raw.csv", index=False)

    raw["band"] = pd.cut(
        raw.p_ref, [data.COST_THRESHOLD, 0.3, 0.5, 1.0], labels=["1/6-0.3", "0.3-0.5", ">0.5"]
    )
    summary = (
        raw.groupby(["scheme", "model"], sort=False)
        .agg(
            n=("applicant", "size"),
            decision_kept=("decision_kept", "mean"),
            reason_jaccard=("reason_jaccard", "mean"),
            top_reason_kept=("top_reason_kept", "mean"),
            same_four_reasons=("same_four_reasons", "mean"),
        )
        .reset_index()
    )
    save(summary, "e5_summary")
    print(summary.to_string(index=False))

    bands = (
        raw[raw.scheme == "bootstrap"]
        .groupby(["model", "band"], observed=True)
        .agg(n=("applicant", "size"), decision_kept=("decision_kept", "mean"),
             reason_jaccard=("reason_jaccard", "mean"), top_reason_kept=("top_reason_kept", "mean"),
             same_four_reasons=("same_four_reasons", "mean"))
        .reset_index()
    )
    save(bands, "e5_by_risk_band")
    print(bands.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 3.6))
    for (scheme, name), g in raw.groupby(["scheme", "model"], sort=False):
        ax.hist(g.reason_jaccard, bins=np.linspace(0, 1, 21), histtype="step", lw=1.6,
                density=True, label=f"{name}, {scheme}")
    ax.set_xlabel("mean Jaccard of the 4 reasons vs. the reference model")
    ax.set_ylabel("density (declined applicants)")
    ax.set_title(f"E5: reasons after retraining ({B} retrains)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "e5_retrain_churn.png")


if __name__ == "__main__":
    main()
