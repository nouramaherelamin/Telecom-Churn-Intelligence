"""Phase 1 schema contract for Telecom Customer Churn Intelligence."""
EXPECTED_COLUMNS = [
    "State","Account length","Area code","International plan","Voice mail plan",
    "Number vmail messages","Total day minutes","Total day calls","Total day charge",
    "Total eve minutes","Total eve calls","Total eve charge","Total night minutes",
    "Total night calls","Total night charge","Total intl minutes","Total intl calls",
    "Total intl charge","Customer service calls","Churn"
]

CATEGORICAL_COLUMNS = ["State", "Area code", "International plan", "Voice mail plan"]
TARGET = "Churn"
CHARGE_COLUMNS = [
    "Total day charge","Total eve charge","Total night charge","Total intl charge"
]
