"""Shared setup for the experiments: folds, background samples, output."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from creditxai import data, models  # noqa: E402

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

N_BACKGROUND = 100

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 10,
    }
)


def folds(y, seed: int = 0, k: int = 5):
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def background(X_train, seed: int = 0, n: int = N_BACKGROUND):
    rng = np.random.default_rng(seed)
    return X_train[rng.choice(len(X_train), size=n, replace=False)]


def fit_both(X, y, seed: int = 0):
    return {"logit": models.Logit().fit(X, y), "gbm": models.GBM(seed=seed).fit(X, y)}


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    # itertuples keeps each column's dtype; iterrows would turn ints into floats
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append(floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def save(df: pd.DataFrame, name: str, floatfmt: str = "{:.3f}", md: bool = True):
    df.to_csv(RESULTS / f"{name}.csv", index=False)
    if md:
        (RESULTS / f"{name}.md").write_text(md_table(df, floatfmt))


def short_names(idx):
    return [data.ATTRIBUTES[i] for i in idx]


class Timer:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *exc):
        print(f"  done in {time.time() - self.t:.1f}s", flush=True)


ATTR_METHODS = {
    "logit": ["exact_shap", "permutation_shap", "lime", "lime_nodisc"],
    "gbm": ["tree_shap", "permutation_shap", "lime", "lime_nodisc"],
}


def attributions(lime_samples: int = 5000, refresh: bool = False):
    """Attributions for every declined applicant, 5-fold CV, both models.

    Returns a dict keyed by model name with arrays:
      idx (applicant row), fold, p (P(bad)), and one (n, 20) array per
      method in ATTR_METHODS. Cached in results/cache since e3 and e6 both
      need it and LIME + permutation SHAP take a few minutes.
    """
    from creditxai import explain

    cache = RESULTS / "cache" / f"attributions_{lime_samples}.npz"
    if cache.exists() and not refresh:
        z = np.load(cache)
        out = {}
        for key in z.files:
            m, field = key.split("__", 1)
            out.setdefault(m, {})[field] = z[key]
        return out

    d = data.load()
    out = {m: {k: [] for k in ["idx", "fold", "p", *ATTR_METHODS[m]]} for m in ATTR_METHODS}
    for f, (tr, te) in enumerate(folds(d.y)):
        Xtr, ytr = d.X[tr], d.y[tr]
        bg = background(Xtr, seed=f)
        fitted = fit_both(Xtr, ytr, seed=f)
        lime_d = explain.Lime(Xtr, discretize=True, seed=f)
        lime_c = explain.Lime(Xtr, discretize=False, seed=f)
        for m, model in fitted.items():
            p = model.predict_proba(d.X[te])
            dec = te[p > data.COST_THRESHOLD]
            Xd = d.X[dec]
            o = out[m]
            o["idx"].append(dec)
            o["fold"].append(np.full(len(dec), f))
            o["p"].append(p[p > data.COST_THRESHOLD])
            if m == "logit":
                o["exact_shap"].append(explain.linear_shap(model, Xd, bg))
            else:
                o["tree_shap"].append(explain.tree_shap(model, Xd))
            o["permutation_shap"].append(explain.permutation_shap(model, Xd, bg, seed=f))
            o["lime"].append(np.array([lime_d.explain(model, x, lime_samples) for x in Xd]))
            o["lime_nodisc"].append(np.array([lime_c.explain(model, x, lime_samples) for x in Xd]))
        print(f"  attributions: fold {f} done", flush=True)

    flat = {}
    for m, o in out.items():
        for k, v in o.items():
            o[k] = np.concatenate(v)
            flat[f"{m}__{k}"] = o[k]
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, **flat)
    return out
