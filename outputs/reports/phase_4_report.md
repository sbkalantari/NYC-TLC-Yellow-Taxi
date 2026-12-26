# Phase 4 — Interpretability, temporal analysis, and decisions

## Executive summary

This phase interprets the existing one-step-ahead daily-demand experiment. The model and feature choices were made with January–February training and March validation. April remains the locked test period and is used here for subgroup and case review only. The project-provided daily aggregation was used; this report does not independently re-read the source Parquet rows.

The seven-day seasonal-naive baseline remains the overall April choice under equal per-day absolute-error cost (MAE 7,750.50); Random Forest MAE is 7,859.92. The gap is 109.42 trips/day, so added model complexity does not earn a citywide accuracy advantage. Subgroups differ: Random Forest weekday MAE is 6,921.73 versus 7,241.50 for the seasonal baseline, while weekend MAE is 10,439.95 versus 9,150.25. This pattern is descriptive and has only 8 weekend test days.

## Question and decision context

Can the daily demand forecast support short-horizon fleet-capacity planning, and where should an operator distrust it? The appropriate operational unit is a daily planning signal, not an individual driver or trip. The evidence supports a simple weekly seasonal benchmark as the default citywide forecast, with model-assisted weekday estimates considered only after monitoring; this is a candidate workflow, not a causal or deployment claim.

## Data, protocol, and leakage controls

The input is 120 consecutive citywide daily pickup counts from 2026-01-01 through 2026-04-30. Features reproduce Phase 3: lags 1, 2, 3, 7, 14; rolling means 7 and 14; calendar fields; and trend. Training is 2026-01-15–02-28; validation is March; locked evaluation is April. Predictions are one-step-ahead and use prior observed counts. Hyperparameters are selected only on March MAE. Global feature importance and feature ablations are evaluated on March with models fitted only on Jan–Feb. No feature or threshold is selected from April results.

## Global interpretability

Permutation importance measures the increase in March validation MAE after shuffling one feature at a time (30 repeats, seed 42). It is a predictive reliance diagnostic, not a causal effect. Correlated lags and rolling means can substitute for each other, so low individual importance does not mean the underlying temporal signal is irrelevant. See `outputs/phase4/permutation_importance_validation.csv` and [the figure](../figures/phase4/permutation_importance.png).

## Sensitivity and ablation

Four fixed feature sets were fitted with the Phase 3-selected Random Forest settings and evaluated on March. The best validation MAE among these was `without_trend` (11,515.36; 11 features). This is a sensitivity check, not a new April model selection. The full table is `outputs/phase4/feature_ablation_validation.csv`. The ranking can change with a different month; only one 31-day validation window is available.

## Temporal shift and event analysis

April mean demand was 127,708 trips/day compared with 124,627 over Jan 15–Mar 31, a descriptive change of +2.47%. Monthly and weekday/weekend summaries are in `outputs/phase4/monthly_temporal_profile.csv` and `outputs/phase4/temporal_shift_summary.csv`. A single April month cannot establish a recurring seasonal shift.

![Observed April demand and forecasts](../figures/phase4/april_forecasts.png)

The source audit previously flagged January 25 (44,858) and February 23 (26,039) as unusually low totals. Seven-day windows and same-weekday historical medians are exported in `outputs/phase4/flagged_event_windows.csv`. The plot shows surrounding observations; the aggregate series cannot determine whether these lows reflect service disruption, weather, incomplete extraction, or another cause. They remain flagged rather than being silently deleted. Their coincidence with a date does not establish an event effect.

![Context around the flagged low-count dates](../figures/phase4/flagged_event_windows.png)

## Subgroups and case review

April subgroup MAE is reported separately for weekdays (22 days) and weekends (8 days) for seasonal-naive, Random Forest, and previous-day baselines in `outputs/phase4/subgroup_evaluation.csv`. Random Forest is better by 319.77 trips/day on weekdays; the seasonal baseline is better by 1,289.70 on weekends. Small subgroup sizes and one month limit confidence. `outputs/phase4/case_review_april.csv` lists every date, both forecasts, signed errors, and the lowest/highest Random Forest error cases for audit.

Examples: on April 13, Random Forest predicted 109,130 against 108,924 actual trips (a close case); on April 10 it underpredicted by 21,598; on April 25 it underpredicted by 22,046. The large misses show the model's lag-based predictions can trail abrupt demand changes.

## Decision scenario and error costs

For a daily planning desk that assigns equal cost to one trip/day of absolute error, choose the seven-day seasonal-naive baseline citywide: it has lower April MAE and is transparent. Under-capacity can be more costly than over-capacity, but no cost ratio or operational capacity data were supplied; therefore this analysis does not manufacture an asymmetric staffing threshold. A future decision rule should estimate asymmetric costs with operational partners and validate on additional future months. Forecasts should be treated as planning ranges, with manual checks around abrupt demand changes and data-quality alerts.

## Correlation, causality, limitations, and governance

Feature importance, subgroup gaps, and the April mean difference are associations/predictive diagnostics. They do not show that calendar features cause demand or that a model intervention changes trips. Daily aggregation hides neighborhood and within-day inequity; no driver-level information is analyzed. Forecast errors are not evidence of operator behavior. The dataset contains only four months, the test covers one month, only 8 weekend test dates are available, and flagged lows lack source-level contextual explanation. The bootstrap interval resamples 30 daily errors and does not create independent months.

## Reproducibility

Run from the repository root with `python src/phase4/advanced_analysis.py` after installing `requirements.txt` and placing the committed daily series at `outputs/tables/daily_demand_2026_jan_apr.csv`. Seed: 42. The script writes the CSV tables, report, and publication-ready PNG figures under `outputs/`. Exact selected RF parameters are recorded in `outputs/phase4/run_metadata.json`.

![Random Forest permutation importance](../figures/phase4/permutation_importance.png)

