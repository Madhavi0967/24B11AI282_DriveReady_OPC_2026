"""LoanWise inquiry helpers for the human-approval workflow (maths, validation, CSV storage)."""
import csv
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator


def emi_formula(loan_amount: float, annual_interest_rate: float, tenure_months: int) -> dict[str, float]:
    """Return the EMI, total payable and total interest for a fixed-rate, reducing-balance loan.

    EMI = P * r * (1 + r)^n / ((1 + r)^n - 1), where r is the MONTHLY rate (annual % / 12 / 100)
    and n is the number of months. Fees, insurance and taxes are not included.
    """
    monthly_rate = annual_interest_rate / 12 / 100
    if monthly_rate == 0:                                   # 0% interest: simply divide the principal
        emi = loan_amount / tenure_months
    else:
        growth = (1 + monthly_rate) ** tenure_months
        emi = loan_amount * monthly_rate * growth / (growth - 1)
    total_payable = emi * tenure_months
    return {
        "emi": round(emi, 2),
        "total_payable": round(total_payable, 2),
        "total_interest": round(total_payable - loan_amount, 2),
    }


def emi_to_income_percent(new_emi: float, existing_emi: float, monthly_income: float) -> float:
    """Share of monthly income that goes to EMIs (new + existing), as a percentage."""
    return round((new_emi + existing_emi) / monthly_income * 100, 1)


# Illustrative teaching thresholds for this exercise. They are NOT any lender's policy.
BURDEN_BANDS = [(40, "lower repayment burden"), (50, "moderate repayment burden")]


def burden_band(ratio_percent: float) -> str:
    """Describe an EMI-to-income percentage using the illustrative bands above."""
    for limit, label in BURDEN_BANDS:
        if ratio_percent <= limit:
            return label
    return "higher repayment burden"


LOAN_TYPES = ("personal loan", "home loan", "education loan", "vehicle loan", "business loan")


class LoanTerms(BaseModel):
    """The numbers needed to calculate an EMI."""
    loan_amount: float = Field(gt=0, le=1_000_000_000)
    annual_interest_rate: float = Field(ge=0, le=100)
    tenure_months: int = Field(gt=0, le=480)              # up to 40 years


class LoanInquiry(LoanTerms):
    """A complete loan inquiry that may be stored (after the user consents)."""
    applicant_label: str = Field(min_length=1, max_length=60)
    loan_type: Literal["personal loan", "home loan", "education loan", "vehicle loan", "business loan"]
    monthly_income: float = Field(gt=0)
    existing_monthly_emi: float = Field(ge=0)

    @field_validator("applicant_label")
    @classmethod
    def no_id_numbers(cls, value: str) -> str:
        """Refuse labels that look like phone numbers or PAN-style IDs."""
        if sum(ch.isdigit() for ch in value) >= 6 or re.search(r"[A-Za-z]{5}\d{4}[A-Za-z]", value):
            raise ValueError("use a first name or nickname, not an ID or phone number")
        return value


def describe_errors(error: ValidationError) -> str:
    """Turn a Pydantic error into one short, readable line."""
    parts = []
    for item in error.errors():
        field = ".".join(str(p) for p in item["loc"])
        parts.append(f"{field}: {'is missing' if item['type'] == 'missing' else item['msg']}")
    return "; ".join(parts)


INQUIRY_STATUS = "forwarded_for_credit_review"
INPUT_FORMAT = ("applicant name, loan type, loan amount, annual interest rate, "
                "tenure in months, monthly income, existing monthly EMI")
INPUT_FIELDS = ["applicant_label", "loan_type", "loan_amount", "annual_interest_rate",
                "tenure_months", "monthly_income", "existing_monthly_emi"]
INQUIRY_FIELDS = ["inquiry_id", "applicant_label", "loan_type", "loan_amount", "annual_interest_rate",
                  "tenure_months", "monthly_income", "existing_monthly_emi", "calculated_emi",
                  "emi_to_income_percent", "status", "forwarded_by", "created_at_utc"]
AUDIT_FIELDS = ["timestamp_utc", "inquiry_id", "event", "officer_id", "reason"]
INQUIRY_FILE = "inquiries.csv"
AUDIT_FILE = "audit_log.csv"


def data_dir() -> Path:
    """Folder for the CSV files. LOANWISE_DATA_DIR overrides it (the tests use a temporary folder)."""
    override = os.environ.get("LOANWISE_DATA_DIR")
    if override:
        return Path(override)
    base = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    return base / "data"


def authorised_officers() -> set[str]:
    """Officer IDs allowed to review. Set LOANWISE_OFFICERS="id1,id2" to change them.

    A typed ID is NOT real authentication; a real system needs a proper login.
    """
    raw = os.environ.get("LOANWISE_OFFICERS", "officer01,officer02")
    return {item.strip().lower() for item in raw.split(",") if item.strip()}


def parse_inquiry(message: str) -> dict:
    """Split a comma-separated inquiry into named fields (values are still text)."""
    if not isinstance(message, str):
        raise ValueError("The inquiry must be text.")
    parts = [part.strip() for part in message.split(",")]
    if len(parts) != len(INPUT_FIELDS):
        raise ValueError(f"Use this format: {INPUT_FORMAT}")
    return dict(zip(INPUT_FIELDS, parts))


def _plain_label(text: str) -> str:
    """Remove leading characters that a spreadsheet could treat as a formula."""
    return text.strip().lstrip("=+-@")


def validate_inquiry(raw: dict) -> LoanInquiry:
    """Validate a raw inquiry with the Pydantic model. Raises ValueError with a readable message."""
    data = dict(raw)
    data["applicant_label"] = _plain_label(str(data.get("applicant_label", "")))
    data["loan_type"] = str(data.get("loan_type", "")).lower().strip()
    try:
        return LoanInquiry(**data)
    except ValidationError as error:
        raise ValueError(describe_errors(error)) from error


def build_summary(inquiry: LoanInquiry) -> dict:
    """The numbers the reviewer sees. They are calculated in Python, never by a model."""
    emi = emi_formula(inquiry.loan_amount, inquiry.annual_interest_rate, inquiry.tenure_months)["emi"]
    ratio = emi_to_income_percent(emi, inquiry.existing_monthly_emi, inquiry.monthly_income)
    return {"estimated_emi": emi, "emi_to_income_percent": ratio, "band": burden_band(ratio)}


def _csv_safe(value):
    """Prefix text that starts with a formula character so spreadsheets show it as plain text."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@"):
        return "'" + value
    return value


def _append_row(filename: str, fields: list[str], row: dict) -> None:
    """Append one row to a CSV file in the data folder, writing the header for a new file."""
    path = data_dir() / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerow({key: _csv_safe(row.get(key, "")) for key in fields})


def now_utc() -> str:
    """Current time in UTC as text."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_inquiry(inquiry_id: str, inquiry: dict, summary: dict, officer_id: str) -> None:
    """Save an inquiry that a human officer forwarded. It is NOT a loan approval."""
    _append_row(INQUIRY_FILE, INQUIRY_FIELDS, {
        **inquiry, "inquiry_id": inquiry_id, "calculated_emi": summary["estimated_emi"],
        "emi_to_income_percent": summary["emi_to_income_percent"], "status": INQUIRY_STATUS,
        "forwarded_by": officer_id, "created_at_utc": now_utc(),
    })


def log_event(inquiry_id: str, event: str, officer_id: str = "", reason: str = "") -> None:
    """Record a decision in the audit log. The log holds NO personal or financial details."""
    _append_row(AUDIT_FILE, AUDIT_FIELDS, {
        "timestamp_utc": now_utc(), "inquiry_id": inquiry_id, "event": event,
        "officer_id": officer_id, "reason": reason[:200],
    })


def read_rows(filename: str) -> list[dict]:
    """Read a CSV file from the data folder (an empty list if it does not exist yet)."""
    path = data_dir() / filename
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))
