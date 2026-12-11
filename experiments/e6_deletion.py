"""E6: are the named reasons the ones that actually drive the decline?

Deletion test. Take a declined applicant, "remove" the top-k reasons an
explainer gives by replacing those attributes with values from 100
background applicants, and see how far P(bad) falls. A faithful explainer
should pick the attributes whose removal lowers the risk the most.

Two outputs per k:
  drop     mean fall in P(bad)
  flipped  share of applicants who would be approved (P(bad) < 1/6) once
           the top-k reasons are removed

Caveat, stated up front: replacing features with draws from the marginal
distribution is exactly what interventional SHAP averages over, so this
test is tilted towards permutation SHAP. LIME's discretised attributions
and TreeSHAP's path-dependent ones are defined against other references.
"""

import numpy as np
import pandas as pd
from common import ATTR_METHODS, RESULTS, Timer, attributions, background, data, fit_both, folds, plt, save

KS = [1, 2, 3, 4]
N_RANDOM = 20


def deleted_risk(model, x, cols, bg):
    Z = np.repeat(x[None, :], len(bg), axis=0)
    Z[:, cols] = bg[:, cols]
    return model.predict_proba(Z).mean()


def main():
    d = data.load()
    with Timer():
        att = attributions()
    rows = []
    rng = np.random.default_rng(0)
    with Timer():
        for f, (tr, _te) in enumerate(folds(d.y)):
            Xtr, ytr = d.X[tr], d.y[tr]
            bg = background(Xtr, seed=f)
            fitted = fit_both(Xtr, ytr, seed=f)
            for name, model in fitted.items():
                a = att[name]
                sel = a["fold"] == f
                primary = ATTR_METHODS[name][0]
                global_order = np.argsort(-np.abs(a[primary][sel]).mean(axis=0))
                for i in np.flatnonzero(sel):
                    x = d.X[int(a["idx"][i])]
                    p0 = a["p"][i]
                    orders = {m: np.argsort(-a[m][i], kind="stable") for m in ATTR_METHODS[name]}
                    orders["global_importance"] = global_order
                    for m, order in orders.items():
                        for k in KS:
                            p = deleted_risk(model, x, order[:k], bg)
                            rows.append({"model": name, "method": m, "k": k, "drop": p0 - p,
                                         "flipped": float(p < data.COST_THRESHOLD)})
                    for k in KS:
                        ps = [deleted_risk(model, x, rng.permutation(20)[:k], bg) for _ in range(N_RANDOM)]
                        rows.append({"model": name, "method": "random", "k": k,
                                     "drop": p0 - np.mean(ps),
                                     "flipped": np.mean(np.array(ps) < data.COST_THRESHOLD)})
            print(f"  fold {f} done", flush=True)

    raw = pd.DataFrame(rows)
    summary = raw.groupby(["model", "method", "k"], sort=False).mean().reset_index()
    wide = summary.pivot_table(index=["model", "method"], columns="k", values=["drop", "flipped"], sort=False)
    wide.columns = [f"{v}@{k}" for v, k in wide.columns]
    wide = wide.reset_index()
    save(wide, "e6_summary")
    print(wide.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, name in zip(axes, ["logit", "gbm"], strict=True):
        for m, g in summary[summary.model == name].groupby("method", sort=False):
            style = "--" if m in ("random", "global_importance") else "-"
            ax.plot(g.k, g["drop"], style, marker="o", label=m)
        ax.set_title(name)
        ax.set_xlabel("top-k reasons removed")
        ax.set_xticks(KS)
    axes[0].set_ylabel("mean fall in P(bad)")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.suptitle("E6: deletion test on declined applicants")
    fig.tight_layout()
    fig.savefig(RESULTS / "e6_deletion.png")


if __name__ == "__main__":
    main()
