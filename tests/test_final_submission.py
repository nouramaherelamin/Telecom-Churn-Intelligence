from pathlib import Path

ROOT = Path(__file__).parents[1]

def test_raw_data_exists():
    assert (ROOT/"data/raw/churn_dataset.csv").exists()

def test_final_notebook_exists():
    assert (ROOT/"notebooks/Telecom_Customer_Churn_Intelligence_Final.ipynb").exists()

def test_final_model_exists():
    assert (ROOT/"models/development_model.joblib").exists()

def test_final_report_exists():
    assert (ROOT/"reports/final_business_report.md").exists()

def test_app_exists():
    assert (ROOT/"app/app.py").exists()
