# 📡 Telecom Churn Intelligence

A production-oriented **Customer Churn Analytics & Predictive Intelligence Dashboard** built to analyze customer behavior, identify churn drivers, estimate individual churn risk, and support retention prioritization.

The project combines exploratory analysis, statistical inference, feature engineering, supervised machine learning, risk segmentation, retention strategy, and deployment monitoring in one end-to-end workflow.

---

## ✨ Project Overview

Customer churn is a major business challenge for telecom companies. This project transforms customer usage and service information into actionable churn intelligence.

The solution answers four main questions:

1. **Who is churning?**
2. **What customer behaviors are associated with churn?**
3. **Which customers have the highest predicted churn risk?**
4. **How can the resulting risk information support retention workflows?**

The final application provides an interactive dark-purple analytics experience with customer exploration, churn-driver analysis, risk tiers, individual prediction, and model-performance views.

---

## 🎯 Objectives

- Audit and prepare the telecom churn dataset.
- Explore customer behavior and churn patterns.
- Quantify statistical evidence for important churn-related variables.
- Engineer predictive features.
- Compare supervised learning approaches using cross-validation.
- Evaluate the selected model on a frozen holdout set.
- Convert churn probabilities into operational risk tiers.
- Define retention priorities and monitoring requirements.
- Provide an interactive Streamlit dashboard.

---

## 📊 Dataset

The dataset contains **2,666 customer records** and **20 original columns**.

### Main Variables

| Category | Variables |
|---|---|
| Customer | State, Account length, Area code |
| Plans | International plan, Voice mail plan |
| Day usage | Total day minutes, calls, charge |
| Evening usage | Total eve minutes, calls, charge |
| Night usage | Total night minutes, calls, charge |
| International usage | Total intl minutes, calls, charge |
| Service | Customer service calls |
| Target | Churn |

### Data Quality

- Rows: **2,666**
- Original columns: **20**
- Missing values: **None**
- Duplicate rows: **None**
- Churned customers: **388**
- Retained customers: **2,278**
- Overall churn rate: **14.55%**

The charge variables are highly deterministic from their corresponding minute variables and were therefore excluded from the predictive feature set while remaining available for analysis.

---

# 🧠 Project Pipeline

The project follows an end-to-end analytical workflow:

```text
Raw Data
   │
   ▼
Phase 1 — Data Audit
   │
   ▼
Phase 2 — Cleaning & Preparation
   │
   ▼
Phase 3 — Exploratory Churn Analysis
   │
   ▼
Phase 4 — Statistical Inference
   │
   ▼
Phase 5 — Feature Relationships & Engineering
   │
   ▼
Phase 6 — Customer Segmentation
   │
   ▼
Phase 7 — Predictive Modeling & Cross-Validation
   │
   ▼
Phase 8 — Final Holdout Evaluation
   │
   ▼
Phase 9 — Churn Risk Segmentation
   │
   ▼
Phase 10 — Retention Strategy
   │
   ▼
Phase 11 — Deployment & Monitoring
   │
   ▼
Interactive Streamlit Dashboard
```

---

# 🤖 Machine Learning

Several supervised models and imbalance strategies were evaluated using repeated stratified cross-validation.

### Selected Development Model

**HistGradientBoostingClassifier + Class Weight**

The model was selected during the development stage and then evaluated once on the untouched holdout set.

### Frozen Operating Threshold

```text
0.53
```

A customer is treated as a positive churn-risk prediction when the predicted churn probability reaches the operating threshold.

---

## 📈 Final Holdout Performance

The frozen model was evaluated on the untouched Phase 2 test set.

| Metric | Result |
|---|---:|
| ROC-AUC | 0.8732 |
| PR-AUC | 0.8243 |
| Recall | 0.7436 |
| Precision | 0.9355 |
| F1 Score | 0.8286 |
| Balanced Accuracy | 0.8674 |
| Brier Score | 0.0437 |

### Confusion Matrix

```text
                    Predicted
                 Retained  Churn
Actual Retained     452      4
Actual Churn         20     58
```

The model captured **58 of 78 churned customers** in the frozen holdout evaluation.

---

# 🔎 Key Churn Insights

The analysis identified several strong observed associations with churn.

### International Plan

Customers with an international plan showed substantially higher observed churn than customers without one.

### Customer Service Calls

Customers with **4 or more customer service calls** showed a substantially higher observed churn rate.

This cutoff is used as an analytical feature and should not be interpreted as proof that four calls cause churn.

### Daytime Usage

Churned customers had higher average daytime minutes than retained customers.

### Voice Mail Plan

The voice-mail-plan groups showed different observed churn rates, with the relationship incorporated into the analytical and modeling workflow.

These findings represent observed associations and predictive signals, not causal effects.

---

# 🎯 Risk Segmentation

Predicted churn probabilities are grouped into four operational risk tiers:

| Risk Tier | Probability |
|---|---:|
| 🟣 Low | `< 0.20` |
| 🔵 Moderate | `0.20 – < 0.50` |
| 🟡 High | `0.50 – < 0.75` |
| 🩷 Very High | `≥ 0.75` |

### Frozen Holdout Risk Distribution

| Tier | Customers | Share | Observed Churn |
|---|---:|---:|---:|
| Low | 446 | 83.52% | 3.81% |
| Moderate | 26 | 4.87% | 11.54% |
| High | 3 | 0.56% | 33.33% |
| Very High | 59 | 11.05% | 96.61% |

### Priority Pool

The **High + Very High** population contains:

- **62 customers**
- **11.61%** of the holdout population
- **58 observed churners**
- **74.36% churn capture**
- **93.55% observed churn rate within the priority pool**

---

# 💼 Retention Strategy

Risk tiers are translated into operational actions:

| Risk Tier | Suggested Action |
|---|---|
| Low | Routine monitoring |
| Moderate | Light-touch engagement |
| High | Proactive retention + service review |
| Very High | Priority retention + root-cause review |

The project does not claim that these interventions causally reduce churn. A treatment/control experiment is recommended when measuring actual retention impact.

---

# 🖥️ Dashboard

The Streamlit application includes:

### 1. Overview
High-level KPIs, churn patterns, risk distribution, and key insights.

### 2. Customer Analytics
Interactive customer filtering by:

- Customer status
- International plan
- Voice mail plan
- State
- Behavioral metric

### 3. Churn Drivers
Visual analysis of observed churn differences across important customer attributes.

### 4. Risk Tiers
Risk-band distribution, observed churn, and churn capture.

### 5. Risk Predictor
Enter individual customer characteristics and calculate a churn probability using the saved model.

### 6. Model Performance
Review the frozen model's predictive evaluation and performance information.

---

# 🎨 Dashboard Design

The application uses a premium dark-purple visual system:

- Deep black/purple background
- Violet and magenta gradients
- Glass-style cards
- Animated hero section
- Floating telecom logo
- Glow effects
- Interactive navigation
- Responsive layout
- LinkedIn and GitHub profile links
- Project ownership credit

---

# 📁 Project Structure

```text
Telecom_Customer_Churn_Intelligence/
│
├── app/
│   ├── app.py
│   ├── requirements.txt
│   ├── assets/
│   │   ├── logo_telecom.png
│   │   ├── analytics.png
│   │   ├── chart_donut.png
│   │   ├── churn_drivers.png
│   │   ├── customers.png
│   │   ├── prediction.png
│   │   └── segmentation.png
│   └── data/
│       └── customer_risk_register.csv
│
├── data/
│   ├── raw/
│   │   └── churn_dataset.csv
│   └── processed/
│       ├── churn_clean.csv
│       ├── train.csv
│       └── test.csv
│
├── models/
│   └── development_model.joblib
│
├── notebooks/
│   └── Telecom_Customer_Churn_Intelligence_Final.ipynb
│
├── reports/
│   ├── final_business_report.md
│   ├── executive_brief.md
│   └── evidence/
│
├── src/
│   ├── data/
│   ├── analysis/
│   ├── modeling/
│   ├── business/
│   └── app/
│
└── tests/
```

---

# ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/nouramaherelamin/Telecom-Customer-Churn-Intelligence.git
cd Telecom-Customer-Churn-Intelligence
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r app/requirements.txt
```

---

# 🚀 Run the Dashboard

From the project root:

```bash
streamlit run app/app.py
```

The application will open in your browser.

---

# 🧪 Model Compatibility

The saved model contains a custom feature-engineering transformer:

```text
ChurnFeatureEngineer
        ↓
ColumnTransformer
        ↓
HistGradientBoostingClassifier
```

The application recreates the required transformer before loading the serialized model so that the saved pipeline can be loaded correctly.

The engineered features include:

- `has_vmail`
- `cs_calls_4plus`
- `cs_calls_log`
- `total_minutes`
- `avg_day_min_per_call`
- `intl_min_per_call`
- `intl_plan_x_day_minutes`
- `intl_plan_x_cs_calls`

---

# 🔍 Monitoring

The deployment design includes monitoring for:

- Data quality
- Schema changes
- Feature drift
- Population drift
- Risk-score drift
- Calibration
- Brier score
- PR-AUC
- Recall
- Precision
- F1 score
- Business execution metrics

Retraining should be considered when sustained drift, calibration degradation, or predictive-performance degradation is observed on a sufficiently labeled cohort.

---

# ⚠️ Limitations

- The dataset does not contain a real-world customer identifier.
- `customer_row` is used for traceability within the dataset.
- The billing period behind the charge variables is undocumented.
- The model predicts association-based churn risk; it does not establish causality.
- Retention ROI cannot be calculated without intervention costs, customer lifetime value, and reliable financial definitions.
- Risk thresholds are operational bands based on the project workflow and should be revalidated before production use.
- The frozen holdout evaluation should not be repeatedly reused for model selection.

---

# 🧪 Testing

The project includes tests covering important components such as:

- Dataset/schema expectations
- Data preparation
- Model compatibility
- Prediction probability output
- Probability validity

Run tests with:

```bash
pytest
```

---

# 👩‍💻 Author
<div align="center">
  
**Noura Maher Elamin**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Profile-0A66C2?style=for-the-badge\&logo=linkedin\&logoColor=white)](https://www.linkedin.com/in/nouramaherelamin/)
[![GitHub](https://img.shields.io/badge/GitHub-Profile-181717?style=for-the-badge\&logo=github\&logoColor=white)](https://github.com/nouramaherelamin)

---

## 📜 License

This project is intended for educational, portfolio, and analytical demonstration purposes.

---

<div align="center">

### 📡 Telecom Churn Intelligence

**From customer behavior → predictive risk → actionable retention intelligence**

© 2026 Noura Maher

</div>
