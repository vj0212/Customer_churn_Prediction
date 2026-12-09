"""Shared validated customer contracts for training, scoring and monitoring.

The observed source contains 7,043 cross-sectional records, not a stream.
Strict schemas catch malformed categories and impossible service combinations.
"""
import math
from typing import Literal
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

YesNo = Literal["Yes", "No"]
InternetOption = Literal["Yes", "No", "No internet service"]

class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    customerID: str = Field(min_length=1, max_length=100)
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=72)
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetOption
    OnlineBackup: InternetOption
    DeviceProtection: InternetOption
    TechSupport: InternetOption
    StreamingTV: InternetOption
    StreamingMovies: InternetOption
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check", "Mailed check", "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = Field(ge=0)

    @model_validator(mode="after")
    def validate_services(self):
        if self.TotalCharges is None and self.tenure != 0:
            raise ValueError("Missing TotalCharges allowed only at zero tenure")
        if (self.PhoneService == "No") != (self.MultipleLines == "No phone service"):
            raise ValueError("Inconsistent phone services")
        for name in ("OnlineSecurity", "OnlineBackup", "DeviceProtection",
                     "TechSupport", "StreamingTV", "StreamingMovies"):
            if (self.InternetService == "No") != (getattr(self, name) == "No internet service"):
                raise ValueError("Inconsistent internet services")
        return self


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customers: list[Customer] = Field(min_length=1, max_length=1000)
    capacity: int = Field(ge=0, le=1000)

    @model_validator(mode="after")
    def validate_batch(self):
        if len({c.customerID for c in self.customers}) != len(self.customers):
            raise ValueError("Duplicate customer IDs")
        if self.capacity > len(self.customers):
            raise ValueError("Capacity exceeds batch size")
        return self


MONITOR_FIELDS = ("customerID", "tenure", "MonthlyCharges",
                  "Contract", "InternetService", "PaymentMethod")
MONITOR_DOMAINS = {
    "Contract": {"Month-to-month", "One year", "Two year"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "PaymentMethod": {"Electronic check", "Mailed check",
                      "Bank transfer (automatic)", "Credit card (automatic)"},
}


def validate_customer_source(frame):
    """Validate full labeled training/mart data with the same API customer schema.

    No coercion of labels, categorical values or customer identifiers. The
    historical zero-tenure missing TotalCharges values are intentionally
    represented as None for Pydantic validation.
    """
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Source customer snapshot must be a nonempty DataFrame")
    missing = sorted((set(Customer.model_fields) | {"Churn"}) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing source columns: {missing}")
    if frame.customerID.isna().any() or frame.customerID.duplicated().any():
        raise ValueError("Missing or duplicate customer IDs")
    if frame.Churn.isna().any() or not frame.Churn.isin([0, 1]).all():
        raise ValueError("Target must contain only 0 and 1")
    for idx, record in zip(frame.index, frame[list(Customer.model_fields)].to_dict("records")):
        if pd.isna(record["TotalCharges"]):
            record["TotalCharges"] = None
        try:
            Customer.model_validate(record)
        except ValueError as exc:
            raise ValueError(f"Invalid source row {idx}: {exc}") from exc
    return frame


def validate_monitoring_candidate(frame):
    """Validate unlabeled monitored fields; don't infer unknown values as 'missing'.

    The monitoring CLI accepts *partial* (unlabeled) customer feature batches,
    not their churn labels. It does not claim that those partial records are
    sufficient to score with the full model.
    """
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Candidate monitoring batch must be nonempty")
    missing = sorted(set(MONITOR_FIELDS) - set(frame.columns))
    if missing or "Churn" in frame.columns:
        raise ValueError(f"Invalid monitoring fields; missing {missing}; no Churn label allowed")
    ids = frame["customerID"]
    if ids.isna().any() or ids.duplicated().any() or not ids.map(
        lambda x: isinstance(x, str) and 0 < len(x.strip()) <= 100
    ).all():
        raise ValueError("Candidate must contain nonempty unique string customer IDs")
    for field, allowed in MONITOR_DOMAINS.items():
        if frame[field].isna().any() or not frame[field].isin(allowed).all():
            raise ValueError(f"Unknown or missing candidate {field}")
    tenure = pd.to_numeric(frame["tenure"], errors="coerce")
    charge = pd.to_numeric(frame["MonthlyCharges"], errors="coerce")
    if (tenure.isna().any() or not tenure.between(0, 72).all()
            or not tenure.map(lambda x: float(x).is_integer()).all()):
        raise ValueError("Invalid candidate tenure")
    if charge.isna().any() or not charge.map(
        lambda x: bool(__import__("math").isfinite(float(x)))
    ).all() or charge.lt(0).any():
        raise ValueError("Invalid candidate MonthlyCharges")
    validated = frame.copy()
    validated["tenure"] = tenure.astype(int)
    validated["MonthlyCharges"] = charge.astype(float)
    return validated
