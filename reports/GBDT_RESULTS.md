# GBDT results

Verified: 2026-11-29T14:41:59

Execution: Current machine; XGBoost/CatBoost device=cuda; LightGBM device=cpu.
Features: `src.features:create_v1_features`; 10-fold, seeds [42].
Training rows: 699,960; test rows: 299,984.
Only train.csv was used for fitting. Original data was excluded; test was used only for inference.
This run uses the supplied v1 features. Full v2 training on Kaggle remains a separate step after Minh supplies v2.

## CatBoost Fold-1 ablation (5-fold split, seed 42)

| Candidate | ROC-AUC | Average precision | Best iteration | Seconds |
| --- | ---: | ---: | ---: | ---: |
| baseline_d4_ctr4 | 0.94714901 | 0.51316167 | 4003 | 230.8 |
| symmetric_d2_ctr1 | 0.94753575 | 0.51330970 | 6298 | 161.8 |
| symmetric_d2_ctr2 | 0.94737751 | 0.51339434 | 5909 | 209.9 |
| symmetric_d3_ctr1 | 0.94755067 | 0.51406647 | 5768 | 133.5 |
| symmetric_d3_ctr2 | 0.94701255 | 0.51306209 | 3416 | 147.2 |
| lossguide_l3_ctr1 | 0.94819807 | 0.51398890 | 3776 | 97.3 |
| lossguide_l3_ctr2 | 0.94813856 | 0.51371835 | 3178 | 84.9 |
| lossguide_l4_ctr1 | 0.94809955 | 0.51211710 | 2648 | 74.0 |
| lossguide_l4_ctr2 | 0.94821189 | 0.51242508 | 2649 | 71.4 |

Selected: `lossguide_l4_ctr2`, parameters `{"depth": 6, "grow_policy": "Lossguide", "max_ctr_complexity": 2, "max_leaves": 4}`.
Fold-1 AUC change vs CatBoost baseline: +0.00106288.

Same-fold references:

- `xgb_d2`: AUC 0.94830891; AP 0.51165247.
- `lgb_l3`: AUC 0.94841529; AP 0.51318475.

The ablation scores were used for selection and are exploratory, not an independent holdout score.

## Full OOF results

| Model | OOF ROC-AUC | OOF AP | Mean fold AUC | Fold AUC std |
| --- | ---: | ---: | ---: | ---: |
| lgb_l2 | 0.94887246 | 0.52271458 | 0.94898351 | 0.00524087 |
| lgb_l3 | 0.94948654 | 0.52525810 | 0.94959265 | 0.00514576 |
| lgb_et | 0.94896937 | 0.52184146 | 0.94902817 | 0.00510796 |
| xgb_d2 | 0.94938185 | 0.52557100 | 0.94944562 | 0.00524651 |
| xgb_lg | 0.94949523 | 0.52583016 | 0.94954798 | 0.00523605 |
| cat_shallow | 0.94931256 | 0.52323342 | 0.94939808 | 0.00530911 |

Fixed logit blend of saved OOF: AUC 0.94949969; AP 0.52555113.

These are OOF scores computed from train.csv, not Kaggle leaderboard scores.

## Verified submission

File: `submission/submission.csv`.
Columns: `id,is_fraud`; rows: 299,984; original test ID order preserved.
Probability range: 0.0000019303 to 0.9993716579.
Unique probabilities: 299,107.
Fold predictions are averaged in logit space; model weights: `{"cat_shallow": 0.16666666666666666, "lgb_et": 0.16666666666666666, "lgb_l2": 0.16666666666666666, "lgb_l3": 0.16666666666666666, "xgb_d2": 0.16666666666666666, "xgb_lg": 0.16666666666666666}`.
All 12 OOF/test NPY files passed float64, shape, finite-value and probability-range checks.
CSV probabilities match recomputation from saved model outputs within CSV rounding precision.
