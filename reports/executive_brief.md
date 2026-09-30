# Telecom Churn Intelligence — Executive Brief

## Business objective
Identify customers at elevated risk of churn and convert predictions into a measurable retention workflow.

## Dataset
- Customers: **2,666**
- Churned: **388**
- Overall churn: **14.55%**
- Train/Test: **2,132 / 534**

## Strong observed signals
- International plan: **nan% vs nan% churn**
- 4+ customer-service calls: **52.86% churn**
- Daytime minutes: **205.2 vs 175.1 average**
- Voice-mail plan: **nan% vs nan% churn**

## Final model
**HistGradientBoosting + Class Weight**

| Metric | Test |
|---|---:|
| ROC-AUC | **0.8732** |
| PR-AUC | **0.8243** |
| Recall | **0.7436** |
| Precision | **0.9355** |
| F1 | **0.8286** |

Operating threshold: **0.53**

## Risk prioritization
**High + Very High = 62 customers**

- 11.61% of test population
- 58 observed churners
- 93.55% observed churn rate
- 74.36% of observed test churn captured

## Action
Prioritize High/Very High customers for human-reviewed retention outreach, with customer-service and usage context guiding the intervention.

## Measurement
Log intervention and outcome data so future cohorts can estimate incremental retention and ROI.
