# Can you trust SHAP and LIME to write a credit decline letter?

![tests](https://github.com/Aranya2801/Interpretable-Machine-Learning-for-Credit-Risk-Assessment-using-SHAP-and-LIME/actions/workflows/tests.yml/badge.svg)

Demo: [pick a declined applicant and compare the reasons each explainer gives](https://aranya2801.github.io/Interpretable-Machine-Learning-for-Credit-Risk-Assessment-using-SHAP-and-LIME/) (GitHub Pages, static, built from the E3 attributions).

When a lender turns down a loan application in the US, the applicant has to be told the principal reasons (ECOA / Regulation B, and FCRA when a credit score is involved). With a scorecard those reasons fall straight out of the points table. With a gradient boosted model, people reach for SHAP or LIME, take the top few features and put them in the letter.

This repo checks whether that is a sound thing to do. It uses the German Credit data (1000 applicants, 20 attributes) and asks:

1. Does a black-box model beat logistic regression here at all?
2. On a model where the true attributions are known, how close do LIME and sampled SHAP get?
3. On a gradient boosted model, do SHAP and LIME name the same reasons for the same applicant?
4. If you rerun LIME with another random seed, do the reasons change?
5. If the bank retrains the model on a slightly different sample, do the reasons change?
6. Are the named reasons the ones that actually drive the decline?
7. Does dropping age and sex from the inputs remove the age effect?

Everything is computed at the level of the 20 original attributes ("checking account status"), not one-hot columns, because that is the level a decline letter talks about. A "reason code" here means one of the four attributes with the largest positive push towards default. Four because the Regulation B commentary says more than four reasons is unlikely to help the applicant.

An earlier version of this repo had only a README describing a much bigger platform (dashboard, API, drift monitoring, four datasets) with results that had never been produced. None of that code existed. I deleted it and kept the part I could do properly. Every number below comes from the scripts in `experiments/` and is saved in `results/`.

## Setup

- Data: Statlog German Credit, original UCI file, in `data/` (see `data/README.md` for the source, checksum and some known problems with the coding).
- Models: L2 logistic regression on one-hot attributes (`logit`), and LightGBM with native categorical splits and small trees (`gbm`). A random forest appears only in E1.
- Decision rule: decline if P(bad) > 1/6. That comes from the cost matrix shipped with the data (accepting a bad loan costs 5, rejecting a good one costs 1). It declines a lot of people, about 62-65%, which is what that cost matrix implies.
- Explainers, all returning one value per attribute:
  - `exact_shap`: closed-form interventional SHAP for the logistic model. The model is additive in the attributes, so each attribute's Shapley value is its own term minus its average over 100 background applicants. This is the ground truth in E2.
  - `tree_shap`: TreeSHAP (path-dependent) for the GBM, via LightGBM's `pred_contrib`. A test checks it equals `shap.TreeExplainer`.
  - `permutation_shap`: interventional SHAP for any model, `shap.PermutationExplainer`, 500 evaluations, same 100 background rows.
  - `lime`: `LimeTabularExplainer` with default settings (quartile discretisation, kernel width 0.75 * sqrt(20)), 5000 samples.
  - `lime_nodisc`: LIME without discretisation. Numeric attributions are weight times the scaled value, so they are relative to the training mean like SHAP.
- Agreement metrics follow Krishna et al. (2022): top-k feature agreement, sign agreement, Spearman correlation of |attribution| ranks. On top of that, the Jaccard overlap of the two sets of four reasons and whether the first reason matches.

One thing I ran into: shap's interventional `TreeExplainer` fails its own additivity check on LightGBM models with categorical splits (shap 0.54.1). That is why the interventional values for the GBM come from the permutation explainer.

## E1: the black box doesn't buy much

`experiments/e1_models.py`, 10 x 5-fold repeated stratified CV.

| model | AUC | AUC sd | Brier | cost per applicant | decline rate |
|---|---|---|---|---|---|
| logit | 0.789 | 0.031 | 0.164 | 0.542 | 0.652 |
| gbm | 0.793 | 0.033 | 0.162 | 0.534 | 0.615 |
| gbm, LightGBM defaults | 0.772 | 0.033 | 0.178 | 0.630 | 0.462 |
| random forest | 0.798 | 0.033 | 0.160 | 0.553 | 0.682 |

The tuned GBM is 0.004 AUC better than logistic regression. With the Nadeau-Bengio corrected t-test (the plain paired t-test is far too optimistic with overlapping CV training sets) that difference has p = 0.58, and the cost difference p = 0.78. LightGBM with default settings is worse than the logit on cost (p = 0.04). With 1000 rows there is not much nonlinearity to find. This is in line with the large credit scoring benchmark of Lessmann et al. (2015), where the gains of complex models over logistic regression were real but small.

So on this data the first answer to "how do I explain my GBM" is "use the logistic regression". The rest of the experiments ask what you get if you use the GBM anyway.

![e1](results/e1_auc.png)

## E2: checking LIME against a known answer

`experiments/e2_ground_truth.py`. Logistic regression, 5-fold CV, all 643 applicants the model declines in their test fold. Exact SHAP is the reference.

| method | top-4 feature agreement | reason Jaccard | top reason matches | numeric attrs in top 4 | LIME R² |
|---|---|---|---|---|---|
| exact SHAP | 1.00 | 1.00 | 1.00 | 0.33 | |
| permutation SHAP | 1.00 | 1.00 | 1.00 | 0.33 | |
| best-value reference | 0.54 | 0.59 | 0.69 | 0.35 | |
| LIME (default) | 0.56 | 0.57 | 0.63 | 0.45 | 0.45 |
| LIME, kernel width 1 | 0.63 | 0.71 | 0.64 | 0.44 | 0.50 |
| LIME, kernel width 10 | 0.56 | 0.58 | 0.63 | 0.45 | 0.45 |
| LIME, kernel width 100 | 0.56 | 0.58 | 0.63 | 0.44 | 0.45 |
| LIME, no discretisation | 0.55 | 0.50 | 0.65 | 0.09 | 0.58 |

Full table: `results/e2_summary.md`.

- Permutation SHAP recovers the exact values to machine precision. That is expected for an additive model and is also a unit test.
- Default LIME gets a little over half of the four reasons right, and the first reason wrong for 37% of declined applicants. This is on a linear model, the easiest case there is.
- LIME's own fit statistic is poor: the local surrogate explains 45% of the variance of the model output on LIME's samples. The old README of this repo claimed "R² > 0.85". It was never measured.
- Changing the kernel width from the default 3.35 to 10 or 100 changes nothing. After discretisation every perturbed sample is a binary vector, so its distance from the applicant is at most sqrt(20) = 4.5, and any width above about 3 weights all samples almost equally. A narrow kernel (width 1) helps a bit.
- Discretised LIME puts numeric attributes (duration, amount, age...) into the top four 45% of the time, against 33% for the truth. Without discretisation it swings the other way, to 9%.

The best-value row is the same exact model with a different convention. Scorecard reason codes are often computed as "points lost against the best possible value of that attribute" instead of against the average applicant. The two conventions share only 59% of reasons. So even with a fully transparent model, the reason list depends on a choice of reference point that the regulation doesn't make for you.

### The foreign worker problem

How often each attribute is named as one of the four reasons (`results/e2_reason_frequency.md`):

| attribute | exact SHAP | best-value reference | LIME | LIME, no discretisation |
|---|---|---|---|---|
| checking account | 0.75 | 0.81 | 0.62 | 0.72 |
| installment rate | 0.48 | 0.55 | 0.47 | 0.11 |
| savings | 0.44 | 0.62 | 0.65 | 0.70 |
| personal status/sex | 0.29 | 0.04 | 0.12 | 0.17 |
| age | 0.14 | 0.37 | 0.06 | 0.02 |
| foreign worker | 0.00 | 0.21 | 0.63 | 0.86 |

LIME names "foreign worker" as a reason for 63% of declined applicants. Exact SHAP names it for none of them. 96.3% of the applicants are coded as foreign workers, so being one tells you almost nothing relative to the average applicant, and SHAP gives it close to zero. LIME instead encodes a categorical attribute as "is the applicant in their own category", and the comparison is with the other category, which here is the 3.7% of non-foreign workers. Their default rate is 11% against 31%, the logit puts 0.54 log-odds between the two categories, and LIME reports that whole gap as if it applied to the applicant.

On the GBM the same mechanism shows up with `other_debtors` (91% of applicants have no co-applicant or guarantor): LIME names it for 18% of declines, 37% without discretisation, TreeSHAP for 1% (`results/e3_reason_frequency.md`). The GBM barely splits on foreign worker, so there LIME doesn't pick it up.

On a decline letter, "foreign worker" is close to national origin, which ECOA protects. A reason that the model hardly relies on, which one explainer prints for most applicants and another never prints, is the kind of thing that should stop someone from shipping LIME reason codes without checking them.

Also visible in the table: the exact SHAP explanation of the logit names personal status/sex as a reason for 29% of declines. That is a property of the model, not of the explainer, and is the motivation for E7.

![e2](results/e2_ground_truth.png)

## E3: SHAP vs LIME on the GBM

`experiments/e3_disagreement.py`. Same folds, 625 applicants declined by the GBM. No ground truth here, only agreement.

| pair | top-4 feature agreement | reason Jaccard | top reason matches |
|---|---|---|---|
| TreeSHAP vs permutation SHAP | 0.94 | 0.90 | 0.94 |
| TreeSHAP vs LIME | 0.67 | 0.68 | 0.73 |
| TreeSHAP vs LIME, no discretisation | 0.62 | 0.60 | 0.75 |
| permutation SHAP vs LIME | 0.66 | 0.67 | 0.72 |
| logit exact SHAP vs GBM TreeSHAP (586 applicants both decline) | 0.70 | 0.63 | 0.78 |

- The two SHAP variants mostly agree. TreeSHAP's path-dependent values and the interventional ones differ when attributes are correlated (duration and amount have r = 0.62), and that moves about one reason in ten.
- SHAP and LIME share about two thirds of the reasons. Looking at the four GBM explainers together, 37% of declined applicants get at least two different "main reasons" depending on which one you run (`results/e3_top_reason_spread.md`).
- The logistic regression and the GBM have almost the same AUC (E1) and decline mostly the same people, but for the same applicant they give different reasons about as often as SHAP and LIME do on one model. This is the explanation side of what Marx et al. (2020) call predictive multiplicity.

A real case, applicant 44 (`results/e3_example.txt`), GBM P(bad) = 0.52:

```
tree_shap        : loan duration; checking account; other installment plans; installment rate
permutation_shap : loan duration; checking account; other installment plans; installment rate
lime             : checking account; loan duration; loan amount; savings
lime_nodisc      : checking account; loan duration; savings; other debtors
```

![e3](results/e3_disagreement.png)

## E4: rerunning with another seed

`experiments/e4_seed_stability.py`. Fold 0, the first 80 declined applicants per model, 10 seeds each.

| model | method | samples | mean pairwise Jaccard | same top reason in all 10 runs | distinct reason sets in 10 runs |
|---|---|---|---|---|---|
| logit | LIME | 500 | 0.66 | 0.35 | 4.8 |
| logit | LIME | 5000 | 0.89 | 0.70 | 2.0 |
| logit | LIME | 20000 | 0.96 | 0.90 | 1.4 |
| gbm | LIME | 500 | 0.67 | 0.39 | 5.0 |
| gbm | LIME | 5000 | 0.90 | 0.85 | 1.8 |
| gbm | LIME | 20000 | 0.97 | 0.80 | 1.2 |
| gbm | permutation SHAP | 100 evals | 0.98 | 1.00 | 1.2 |
| gbm | permutation SHAP | 500 evals | 1.00 | 1.00 | 1.0 |

At LIME's default of 5000 samples, for 15-30% of applicants at least one of ten reruns (same applicant, same model) gives a different first reason, and the ten runs produce two different sets of four reasons on average. Even at 20000 samples the first reason is not fully stable, because for many applicants two attributes are close and sampling noise decides the order. Permutation SHAP is stable from 500 evaluations. Full table in `results/e4_summary.md`.

A side note for anyone using LIME in code: it keeps three separate random generators (explainer, discretiser, `LimeBase`), and setting only `explainer.random_state` does not make runs reproducible. `creditxai.explain.Lime.reseed` resets all three, and a test checks it.

![e4](results/e4_seed_stability.png)

## E5: retraining the model

`experiments/e5_retrain_churn.py`. For each of the 5 folds, the held-out applicants are explained by a reference model and by 50 retrained models. Explanations here are exact (linear SHAP, TreeSHAP), so any change comes from the model.

| retraining | model | decision kept | reason Jaccard | top reason kept | identical 4 reasons |
|---|---|---|---|---|---|
| bootstrap of the training data | logit | 0.92 | 0.68 | 0.70 | 0.30 |
| bootstrap of the training data | gbm | 0.89 | 0.65 | 0.72 | 0.25 |
| same data, new random seed | gbm | 0.98 | 0.90 | 0.94 | 0.74 |

After a bootstrap retrain, an applicant who is still declined gets exactly the same four reasons only 25-30% of the time, and keeps the same top reason about 70% of the time. The overlap with the old reasons (Jaccard 0.65-0.68) is about the same as between SHAP and LIME in E3. With 800 training rows, sampling noise in the model is as big a source of reason churn as the choice of explainer.

The logistic regression is not more stable than the GBM here. Being interpretable doesn't protect against this: the coefficients themselves move from sample to sample.

Breaking it down by risk (`results/e5_by_risk_band.md`): borderline applicants (P(bad) between 1/6 and 0.3) are the ones whose decision flips, 71-78% keep the decline. The reasons churn about as much for applicants with P(bad) > 0.5, whose decline is never in doubt.

The GBM's own randomness (row and column subsampling) changes a quarter of the reason sets on identical data. Fixing the seed hides that, it doesn't remove it.

![e5](results/e5_retrain_churn.png)

## E6: do the reasons drive the decision?

`experiments/e6_deletion.py`. For each declined applicant, the top-k reasons from each explainer are "removed" by replacing them with the values of 100 background applicants, and P(bad) is recomputed.

| model | method | fall in P(bad), k=1 | k=4 | approved after removing top 4 |
|---|---|---|---|---|
| logit | exact SHAP | 0.106 | 0.231 | 0.50 |
| logit | LIME | 0.095 | 0.207 | 0.42 |
| logit | LIME, no discretisation | 0.095 | 0.197 | 0.39 |
| logit | global importance order | 0.044 | 0.072 | 0.04 |
| logit | random attributes | 0.006 | 0.023 | 0.05 |
| gbm | TreeSHAP | 0.117 | 0.238 | 0.48 |
| gbm | permutation SHAP | 0.118 | 0.239 | 0.49 |
| gbm | LIME | 0.107 | 0.222 | 0.43 |
| gbm | global importance order | 0.057 | 0.084 | 0.03 |
| gbm | random attributes | 0.007 | 0.026 | 0.05 |

All the per-applicant explainers are far better than giving everyone the model's global feature ranking. SHAP-based reasons are the most faithful, LIME's are about 10% weaker. Removing the four SHAP reasons would turn about half of the declines into approvals.

This test is tilted towards interventional SHAP: replacing attributes with background values is exactly the operation that permutation SHAP averages over. TreeSHAP, which uses a different reference, scores the same as permutation SHAP anyway. LIME's lower score could partly be a different reference rather than a worse explanation.

![e6](results/e6_deletion.png)

## E7: age, with and without the sensitive columns

`experiments/e7_age.py`. 5 x 5-fold CV. "Unaware" means age and personal status/sex are removed from the inputs. Applicants aged 25 or younger are 190 of the 1000, and their observed default rate is 42% against 27% for the rest, so a gap in decline rates is partly a real difference in outcomes.

| model | inputs | AUC | declined, age <= 25 | declined, older | gap | gap among applicants who repaid |
|---|---|---|---|---|---|---|
| logit | all | 0.790 | 0.81 | 0.61 | 0.20 | 0.21 |
| logit | unaware | 0.787 | 0.79 | 0.63 | 0.15 | 0.14 |
| gbm | all | 0.794 | 0.82 | 0.57 | 0.25 | 0.27 |
| gbm | unaware | 0.794 | 0.73 | 0.59 | 0.14 | 0.15 |

Dropping the two columns costs almost nothing in AUC and narrows the gap in decline rates by about a quarter for the logit and about 40% for the GBM. It doesn't close it. Among applicants who did repay, young ones are still declined 14-15 points more often.

SHAP shows where the age signal went. In the unaware models, the attributes whose mean attribution differs most between young and older applicants are checking account status, housing (42% of young applicants rent, against 12% of the rest), credit history and employment length (`results/e7_proxies.md`). Some of that is legitimate risk and some is age by another name, and the data can't separate the two. What SHAP does is make the question visible, which is more than the "we don't use age" argument does.

![e7](results/e7_age_gap.png)

## What I take from all this

- On German Credit the GBM is not better than logistic regression, so the explanation problem is self-inflicted. With a linear model the reasons are exact, though the reference point (average applicant vs best value) still has to be chosen and documented.
- If you do use a tree model, use TreeSHAP or interventional SHAP for reason codes, not LIME. LIME's reasons disagree with the exact answer on a linear model, change with the random seed at default settings, and can surface rare categorical contrasts (foreign worker) that the model barely uses.
- The bigger issue is model noise: retraining on a resample changes the reasons about as much as switching from SHAP to LIME. A reason code is a property of one fitted model, and with small data that model is noisy. If reasons need to be stable across model versions, that has to be measured, and probably constrained, when the model is built.

## Limitations

- One small, old dataset (1000 rows, 1973-75 data from a German bank). Grömping (2019) showed parts of its code table are wrong. Larger data would make the models more stable, and E5 in particular would look better.
- The decline threshold of 1/6 comes from the dataset's cost matrix and declines over 60% of applicants. A different threshold changes which applicants are explained, not the method comparisons.
- "Ground truth" in E2 means interventional SHAP. Other definitions (conditional SHAP, scorecard points) give other answers, as the best-value row shows.
- E6 uses marginal replacement, which favours interventional SHAP.
- E7 looks at one protected attribute with one threshold, and only at decline rates. It is a look at what SHAP shows, not a fairness audit.

## Running it

```bash
pip install -e ".[dev]"      # or: pip install -r requirements.txt
pytest -q

# one applicant, leave-one-out model
python -m creditxai explain 44
python -m creditxai explain 44 --model logit --method lime
python -m creditxai compare 44

# experiments, from the experiments/ folder
cd experiments
python e1_models.py          # ~1 min
python e2_ground_truth.py    # ~2 min
python e3_disagreement.py    # ~6 min, caches attributions for e6
python e4_seed_stability.py  # ~25 min
python e5_retrain_churn.py   # ~1 min
python e6_deletion.py        # ~6 min
python e7_age.py             # <1 min
python export_demo.py        # writes docs/data/applicants.json for the demo page
```

Times are on a 2-core machine. Results were produced with the versions in `requirements.txt`.

```
creditxai/      data loading, models, explainers, agreement metrics, CLI
experiments/    one script per experiment, plus common.py
results/        tables (.csv and .md) and figures for every experiment
docs/           the demo page served on GitHub Pages
tests/          pytest suite (exactness of SHAP, LIME seeding, metrics, data)
data/           german.data and notes on it
```

## References

- Lundberg, S. & Lee, S.-I. (2017). A unified approach to interpreting model predictions. NeurIPS.
- Lundberg, S. et al. (2020). From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence 2, 56-67.
- Ribeiro, M. T., Singh, S. & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. KDD.
- Krishna, S. et al. (2022). The disagreement problem in explainable machine learning: a practitioner's perspective. arXiv:2202.01602.
- Alvarez-Melis, D. & Jaakkola, T. (2018). On the robustness of interpretability methods. arXiv:1806.08049.
- Janzing, D., Minorics, L. & Blöbaum, P. (2020). Feature relevance quantification in explainable AI: a causal problem. AISTATS.
- Marx, C., Calmon, F. & Ustun, B. (2020). Predictive multiplicity in classification. ICML.
- Nadeau, C. & Bengio, Y. (2003). Inference for the generalization error. Machine Learning 52, 239-281.
- Lessmann, S., Baesens, B., Seow, H.-V. & Thomas, L. (2015). Benchmarking state-of-the-art classification algorithms for credit scoring: an update of research. European Journal of Operational Research 247(1), 124-136.
- Kamiran, F. & Calders, T. (2009). Classifying without discriminating. IEEE IC4.
- Grömping, U. (2019). South German Credit Data: correcting a widely used data set. Report 4/2019, Beuth University of Applied Sciences Berlin.
- Hofmann, H. (1994). Statlog (German Credit Data). UCI Machine Learning Repository.
- 12 CFR 1002.9 (Regulation B), notifications, and its official interpretation (comment 9(b)(2)-1).

## License

MIT for the code. The German Credit data is from the UCI repository under CC BY 4.0.
