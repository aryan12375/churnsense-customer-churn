"""Fast, read-only integrity checks for the checked-in ChurnSense artifacts."""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_DATA_COLUMNS = {
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
}


def test_python_sources_compile() -> None:
    for path in sorted((ROOT / "src").glob("*.py")):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_telco_dataset_schema_and_labels() -> None:
    path = ROOT / "data" / "telco_churn.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames is not None
        assert EXPECTED_DATA_COLUMNS.issubset(reader.fieldnames)

        customer_ids: set[str] = set()
        labels: set[str] = set()
        row_count = 0
        for row in reader:
            row_count += 1
            customer_id = row["customerID"].strip()
            assert customer_id
            assert customer_id not in customer_ids
            customer_ids.add(customer_id)
            labels.add(row["Churn"].strip())

    assert row_count > 0
    assert labels == {"Yes", "No"}


def test_saved_champion_metadata_is_self_consistent() -> None:
    path = ROOT / "models" / "champion_metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    champion = metadata["champion"]
    results = metadata["all_results"]

    assert champion in results
    assert metadata["metrics"] == results[champion]
    assert results[champion]["roc_auc"] == max(
        result["roc_auc"] for result in results.values()
    )
    assert metadata["feature_count"] > 0


def test_dashboard_report_is_valid_json() -> None:
    path = ROOT / "reports" / "high_risk_customers.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(records, list)
    assert records
    assert all(isinstance(record, dict) for record in records)
    assert all("churn_probability" in record for record in records)
