"""Command line: score one applicant and print reason codes.

    python -m creditxai explain 17
    python -m creditxai explain 17 --model logit
    python -m creditxai compare 17

The applicant is left out of training, so the score is an honest
out-of-sample one.
"""

from __future__ import annotations

import argparse

import numpy as np

from . import data, explain, metrics, models


def _fit_without(row: int, model_name: str):
    d = data.load()
    if not 0 <= row < d.n:
        raise SystemExit(f"row must be between 0 and {d.n - 1}")
    keep = np.arange(d.n) != row
    Xtr, ytr = d.X[keep], d.y[keep]
    model = models.make(model_name).fit(Xtr, ytr)
    bg = Xtr[np.random.default_rng(0).choice(len(Xtr), 100, replace=False)]
    return d, model, Xtr, bg


def _attributions(method, model, x, Xtr, bg):
    if method == "shap":
        if isinstance(model, models.Logit):
            return explain.linear_shap(model, x[None], bg)[0]
        return explain.tree_shap(model, x[None])[0]
    if method == "permutation_shap":
        return explain.permutation_shap(model, x, bg)[0]
    if method == "lime":
        return explain.Lime(Xtr).explain(model, x)
    raise ValueError(method)


def cmd_explain(args):
    d, model, Xtr, bg = _fit_without(args.row, args.model)
    x = d.X[args.row]
    p = float(model.predict_proba(x[None])[0])
    decline = p > data.COST_THRESHOLD
    print(f"applicant {args.row}  (actual outcome: {'bad' if d.y[args.row] else 'good'})")
    print(f"model {args.model}: P(bad) = {p:.3f} -> {'DECLINE' if decline else 'approve'}"
          f"  (threshold {data.COST_THRESHOLD:.3f})")
    a = _attributions(args.method, model, x, Xtr, bg)
    if not decline:
        print("approved, so no adverse action reasons")
        return
    print(f"\nprincipal reasons ({args.method}):")
    for rank, j in enumerate(metrics.reason_codes(a, 4), 1):
        print(f"  {rank}. {data.describe_value(data.ATTRIBUTES[j], x[j])}   [{a[j]:+.3f}]")


def cmd_compare(args):
    d, model, Xtr, bg = _fit_without(args.row, args.model)
    x = d.X[args.row]
    p = float(model.predict_proba(x[None])[0])
    print(f"applicant {args.row}, model {args.model}, P(bad) = {p:.3f}\n")
    for method in ["shap", "permutation_shap", "lime"]:
        a = _attributions(method, model, x, Xtr, bg)
        names = [data.PRETTY_NAMES[data.ATTRIBUTES[j]] for j in metrics.reason_codes(a, 4)]
        print(f"{method:17s} " + "; ".join(names))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="creditxai")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in [("explain", cmd_explain), ("compare", cmd_compare)]:
        s = sub.add_parser(name)
        s.add_argument("row", type=int, help="row in german.data (0-999)")
        s.add_argument("--model", choices=["logit", "gbm"], default="gbm")
        if name == "explain":
            s.add_argument("--method", choices=["shap", "permutation_shap", "lime"], default="shap")
        s.set_defaults(func=fn)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
