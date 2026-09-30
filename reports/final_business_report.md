# Telecom Customer Churn Intelligence
## Phase 12 — Final Business Report

---

## 1. Executive Summary

This project develops an end-to-end **Telecom Customer Churn Intelligence** workflow, moving from data-quality auditing and exploratory analysis through statistical inference, feature engineering, predictive modeling, customer risk segmentation, retention strategy, and deployment monitoring.

The source dataset contains **2,666 customers**, with **388 churned customers** and **2,278 retained customers**, giving an overall churn rate of **14.55%**.

The analysis identified several strong churn-associated signals:

- **International plan:** churn was nan% for customers with the plan versus nan% without it.
- **Customer service calls:** customers with **4+ calls** had a churn rate of 52.86%, compared with 11.28% for customers with fewer than four calls.
- **Daytime usage:** average daytime minutes were **205.18** for churned customers versus **175.10** for retained customers.
- **Voice-mail plan:** churn was nan% with the plan versus nan% without it.

The final development model was **HistGradientBoosting with class weighting**. On the untouched holdout test set, it achieved:

| Metric | Final Test |
|---|---:|
| ROC-AUC | **0.8732** |
| PR-AUC | **0.8243** |
| Recall | **0.7436** |
| Precision | **0.9355** |
| F1 | **0.8286** |
| Balanced Accuracy | **0.8674** |
| Brier Score | **0.0437** |

The frozen operating threshold was **0.53**.

Phase 9 translated predictions into four risk tiers. The **High + Very High** priority pool contains **62 customers (11.61% of the test population)** and captured **74.36% of observed test churn**.

---

## 2. Business Objective

The objective was to build a reproducible churn-intelligence workflow that can:

1. Establish data quality and structural validity.
2. Identify churn-associated customer and usage patterns.
3. Quantify statistical evidence for important differences.
4. Engineer leakage-safe predictive features.
5. Develop and validate churn models without contaminating the test set.
6. Produce customer-level churn probabilities.
7. Convert probabilities into actionable risk tiers.
8. Translate risk into a retention operating framework.
9. Define deployment monitoring and future measurement requirements.

---

## 3. Data & Quality

The dataset contains **2,666 rows and 22 original columns**.

Phase 1/2 established:

- No missing values.
- No duplicate rows.
- Churn is the binary target.
- Plan fields were encoded consistently.
- Area code was treated as categorical rather than continuous.
- A `customer_row` traceability identifier was retained.
- Charge variables were recognized as highly deterministic transformations of their corresponding minute variables.
- `total_charge` was retained as an analysis-only revenue proxy because the billing period is undocumented.

The project used a frozen stratified train/test split:

- Training: **2,132 rows**
- Test: **534 rows**
- Random state: **42**
- The test partition was protected until Phase 8.

---

## 4. Exploratory & Statistical Findings

### 4.1 International Plan

The dataset shows a large difference in observed churn rates between international-plan groups.

This was formally supported in Phase 4 by categorical association testing and odds-ratio analysis.

The Phase 4 reported odds ratio for International Plan was approximately **6.11**.

This should be interpreted as an association in this dataset, not proof that the plan itself causes churn.

### 4.2 Customer Service Calls

The **4+ customer-service-call** marker was one of the strongest observed churn-associated signals.

Phase 4 reported an odds ratio of approximately **8.82** for 4+ calls versus fewer than four.

Operationally, this signal is especially useful as a trigger for reviewing unresolved service issues, but contact count alone does not establish customer dissatisfaction or causality.

### 4.3 Daytime Minutes

Churned customers had higher average daytime minutes:

- Retained: **175.10**
- Churned: **205.18**

Phase 4 found a meaningful standardized difference, with Cohen's d approximately **0.566**.

### 4.4 Voice-Mail Plan

Voice-mail plan presence was associated with a lower observed churn rate in this dataset.

This should be treated as a segmentation signal rather than a direct causal retention lever.

### 4.5 Area Code

Area code showed little evidence of a meaningful churn-rate difference in the earlier statistical analysis and was therefore not treated as a major business driver.

---

## 5. Feature Engineering

Phase 5 developed leakage-safe features including:

- `has_vmail`
- `cs_calls_4plus`
- `cs_calls_log`
- `total_minutes`
- `avg_day_min_per_call`
- `intl_min_per_call`
- `intl_plan_x_day_minutes`
- `intl_plan_x_cs_calls`

The modeling policy excluded the charge columns from ML because they are nearly deterministic functions of minutes.

The analysis also avoided using customer identifiers or target-derived information.

---

## 6. Segmentation Analysis

Phase 6 evaluated K-means clustering with K=2 through K=8.

The clustering gate required both acceptable silhouette quality and stability.

No candidate K satisfied the project's combined gate.

Therefore, the project **did not force a natural-cluster solution**.

Instead, later phases used supervised churn probabilities to create risk tiers. This is more directly aligned with the business objective of prioritizing churn risk.

---

## 7. Predictive Modeling

Phase 7 compared:

- Dummy baseline
- Logistic Regression
- Random Forest
- HistGradientBoosting
- Class weighting
- SMOTENC
- Repeated stratified cross-validation

The primary development metric was **PR-AUC**, because churn is a minority class.

The development process kept the holdout test partition untouched.

The final selected development family was **HistGradientBoosting + class weight**.

The development threshold was selected from training out-of-fold predictions and then frozen before Phase 8.

---

## 8. Final Holdout Evaluation

Phase 8 evaluated the frozen model once on the untouched 534-row test partition.

At the frozen operating threshold:

- True negatives: **452**
- False positives: **4**
- False negatives: **20**
- True positives: **58**

The final test metrics were:

- ROC-AUC: **0.8732**
- PR-AUC: **0.8243**
- Recall: **0.7436**
- Precision: **0.9355**
- F1: **0.8286**
- Balanced Accuracy: **0.8674**
- Brier: **0.0437**

These are held-out estimates, not guarantees of future production performance.

---

## 9. Churn Risk Segmentation

Phase 9 converted customer probabilities into:

- **Low:** < 0.20
- **Moderate:** 0.20–<0.50
- **High:** 0.50–<0.75
- **Very High:** ≥ 0.75

The resulting test population was:

| Risk Tier | Customers | Share | Observed Churn Rate |
|---|---:|---:|---:|
| Low | 446 | 83.52% | 3.81% |
| Moderate | 26 | 4.87% | 11.54% |
| High | 3 | 0.56% | 33.33% |
| Very High | 59 | 11.05% | 96.61% |

The operational priority pool is **High + Very High**:

- 62 customers
- 11.61% of the test population
- 58 observed churners
- 93.55% observed churn rate
- 74.36% of observed test churn captured

This segmentation is intended for prioritization, not certainty.

---

## 10. Retention Strategy

Phase 10 established the following operating model:

### Low
Routine monitoring and broad retention activity.

### Moderate
Light-touch engagement and monitoring for escalation.

### High
Proactive retention review, including customer-service and usage context.

### Very High
Priority human review and retention outreach.

The driver playbook focuses on:

- International-plan context
- Customer-service history
- Daytime usage
- Voice-mail status

These are observed associations and should not be treated as causal explanations.

---

## 11. Deployment & Monitoring

Phase 11 prepared the model for operational use.

The frozen production operating point is:

- Model: **HistGradientBoosting + class weight**
- Threshold: **0.53**

Monitoring should cover:

1. Data quality
2. Feature drift
3. Risk-tier distribution
4. Probability distribution
5. Calibration
6. PR-AUC
7. Recall
8. Precision
9. Intervention execution
10. Eventual retention/churn outcomes

Every production prediction should be logged with model version, timestamp, probability, risk tier, threshold, intervention information, and eventual outcome.

---

## 12. Business Measurement

The current dataset does **not** contain enough information to calculate a defensible financial ROI.

Additional data required:

- Customer lifetime value / contribution margin
- Retention-offer cost
- Intervention/contact history
- Billing-period definition
- Actual post-intervention retention outcome
- Service-resolution outcome

Once these are available, the organization can evaluate incremental retention impact and ROI using treatment/control experimentation.

---

## 13. Key Recommendations

### Immediate
1. Operationalize the High + Very High priority list.
2. Review customer-service history before outreach.
3. Log every retention intervention.
4. Preserve the frozen model and threshold.
5. Begin monitoring risk distribution and data quality.

### Next measurement cycle
1. Collect mature churn outcomes.
2. Measure calibration and PR-AUC on the new cohort.
3. Track risk migration.
4. Measure intervention response.
5. Introduce treatment/control testing for retention actions.

### Longer term
Build an automated churn-monitoring pipeline with:

**Data → Validation → Feature Pipeline → Churn Model → Risk Tier → Retention Action → Outcome → Model Monitoring**

---

## 14. Limitations

- The dataset is observational.
- Associations do not establish causality.
- Billing-period semantics are undocumented.
- No intervention history is available.
- No customer lifetime value is available.
- Future production drift cannot be inferred from one holdout cohort.
- ROI cannot be calculated reliably from the current dataset.
- The risk tiers should be periodically revalidated against newly labeled customers.

---

## 15. Final Project Outcome

The project now provides an end-to-end churn intelligence workflow:

**Data Audit → Cleaning → EDA → Statistical Inference → Feature Engineering → Segmentation Gate → Predictive Modeling → Final Holdout Evaluation → Risk Segmentation → Retention Strategy → Deployment & Monitoring**

The final system moves beyond simply predicting churn: it connects customer-level risk probabilities to a defined retention workflow and a monitoring framework while preserving the distinction between statistical association, prediction, and causal business impact.
