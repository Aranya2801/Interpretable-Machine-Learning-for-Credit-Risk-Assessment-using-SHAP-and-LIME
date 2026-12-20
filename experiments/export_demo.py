"""Write docs/data/applicants.json for the GitHub Pages demo.

Uses the same cross-validated attributions as e3 and e6 (cached in
results/cache), so every applicant on the page is scored by a model that
never saw them. Only applicants declined by at least one model are kept,
since approved applicants get no reasons.

    cd experiments && python export_demo.py
"""

from __future__ import annotations

import json

from common import ATTR_METHODS, ROOT, attributions

from creditxai import data, metrics

OUT = ROOT / "docs" / "data" / "applicants.json"


def value_label(attr: str, v: float) -> str:
    return data.describe_value(attr, v).split(": ", 1)[1]


def main():
    d = data.load()
    att = attributions()

    people: dict[int, dict] = {}
    for m, o in att.items():
        for i, row in enumerate(o["idx"]):
            row = int(row)
            p = people.setdefault(
                row,
                {
                    "row": row,
                    "outcome": "bad" if d.y[row] else "good",
                    "values": [value_label(a, d.X[row, j]) for j, a in enumerate(data.ATTRIBUTES)],
                    "models": {},
                },
            )
            p["models"][m] = {
                "fold": int(o["fold"][i]),
                "p": round(float(o["p"][i]), 4),
                # rounded for the bar chart only; reasons are computed here at full
                # precision, since rounding can flip near-ties for 4th place
                "attr": {meth: [round(float(x), 4) for x in o[meth][i]] for meth in ATTR_METHODS[m]},
                "reasons": {meth: metrics.reason_codes(o[meth][i], 4) for meth in ATTR_METHODS[m]},
            }

    payload = {
        "attributes": [data.PRETTY_NAMES[a] for a in data.ATTRIBUTES],
        "numeric": [data.ATTRIBUTES.index(a) for a in data.NUMERIC],
        "threshold": data.COST_THRESHOLD,
        "methods": ATTR_METHODS,
        "applicants": [people[k] for k in sorted(people)],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, separators=(",", ":")))
    n_both = sum(len(p["models"]) == 2 for p in people.values())
    print(f"wrote {OUT.relative_to(ROOT)}: {len(people)} applicants, {n_both} declined by both models")
    # sanity check against the example quoted in the README
    if 44 in people and "gbm" in people[44]["models"]:
        top = people[44]["models"]["gbm"]["reasons"]["tree_shap"]
        print("row 44, tree_shap:", "; ".join(payload["attributes"][j] for j in top))


if __name__ == "__main__":
    main()
