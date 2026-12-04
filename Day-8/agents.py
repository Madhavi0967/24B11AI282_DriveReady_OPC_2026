"""LoanWise specialist agents. Deterministic calculations are kept separate from LLM explanations."""
import json
import re
from typing import Any
from tools import get_llm, calculate_emi, calculate_affordability

def _extract_number(patterns: list[str], text: str):
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return float(match.group(1).replace(",", ""))
    return None

def extract_application(message: str) -> dict[str, Any]:
    """Extract common loan fields from simple natural-language messages."""
    amount = _extract_number([
        r"(?:loan amount|loan of|amount of|for)\s*(?:₹|rs\.?|inr)?\s*([\d,]+(?:\.\d+)?)",
        r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)"
    ], message)
    income = _extract_number([
        r"(?:monthly income|monthly salary|salary|income)\s*(?:is|of|:)?\s*(?:₹|rs\.?|inr)?\s*([\d,]+(?:\.\d+)?)"
    ], message)
    expenses = _extract_number([
        r"(?:monthly expenses|expenses)\s*(?:are|is|of|:)?\s*(?:₹|rs\.?|inr)?\s*([\d,]+(?:\.\d+)?)"
    ], message)
    existing_emi = _extract_number([
        r"(?:existing emi|current emi|emi)\s*(?:is|of|:)?\s*(?:₹|rs\.?|inr)?\s*([\d,]+(?:\.\d+)?)"
    ], message)
    rate = _extract_number([
        r"(?:interest rate|rate)\s*(?:is|of|:)?\s*([\d.]+)\s*%?"
    ], message)

    years = _extract_number([r"(\d+(?:\.\d+)?)\s*years?"], message)
    months = _extract_number([r"(\d+)\s*months?"], message)
    tenure_months = int(years * 12) if years is not None else (int(months) if months is not None else None)

    lower = message.lower()
    loan_type = next((kind for kind in ["personal", "home", "education", "vehicle", "business"]
                      if kind + " loan" in lower), None)

    return {
        "loan_type": loan_type,
        "loan_amount": amount,
        "monthly_income": income,
        "monthly_expenses": expenses,
        "existing_emi": existing_emi,
        "annual_interest_rate": rate,
        "tenure_months": tenure_months,
    }

def intake_agent(state: dict) -> dict:
    """Collect and validate basic loan application information."""
    details = extract_application(state["message"])
    required = ["loan_type", "loan_amount", "monthly_income",
                "monthly_expenses", "existing_emi", "tenure_months"]
    missing = [field for field in required if details.get(field) is None]
    invalid = []
    for field in ["loan_amount", "tenure_months"]:
        value = details.get(field)
        if value is not None and value <= 0:
            invalid.append(f"{field} must be greater than zero")
    for field in ["monthly_income", "monthly_expenses", "existing_emi"]:
        value = details.get(field)
        if value is not None and value < 0:
            invalid.append(f"{field} cannot be negative")
    return {
        "application": details,
        "missing_fields": missing,
        "validation_errors": invalid,
        "reply": "Loan details collected. " +
                 (f"Missing information: {', '.join(missing)}. " if missing else "Required fields are present. ") +
                 (f"Please correct: {', '.join(invalid)}." if invalid else "")
    }

def emi_agent(state: dict) -> dict:
    """Calculate EMI when amount, interest rate and tenure are all present."""
    data = state.get("application", {})
    required = ["loan_amount", "annual_interest_rate", "tenure_months"]
    missing = [key for key in required if data.get(key) is None]
    if missing:
        return {"emi_result": None, "reply": "EMI cannot be calculated yet. Missing: " + ", ".join(missing)}
    result = calculate_emi(data["loan_amount"], data["annual_interest_rate"], data["tenure_months"])
    return {"emi_result": result, "reply": "EMI calculation completed."}

def risk_agent(state: dict) -> dict:
    """Highlight indicative affordability risks from the supplied cash-flow values."""
    data = state.get("application", {})
    required = ["monthly_income", "monthly_expenses", "existing_emi"]
    missing = [key for key in required if data.get(key) is None]
    if missing:
        return {"risk_result": None, "reply": "Affordability review needs: " + ", ".join(missing)}
    proposed_emi = (state.get("emi_result") or {}).get("monthly_emi")
    result = calculate_affordability(
        data["monthly_income"], data["monthly_expenses"],
        data["existing_emi"], proposed_emi
    )
    return {"risk_result": result, "reply": "Indicative affordability review completed."}

def document_agent(state: dict) -> dict:
    """Describe document-review status without claiming to verify absent documents."""
    return {
        "document_result": {
            "status": "not_performed",
            "message": "No sample document was supplied to this Day 8 workflow. Document extraction and verification must be implemented with an uploaded sample document and human review."
        },
        "reply": "Document review was not performed because no document was supplied."
    }

def insights_agent(state: dict) -> dict:
    """Generate a plain-language explanation of available calculated information."""
    llm = get_llm()
    context = {
        "application": state.get("application"),
        "emi_result": state.get("emi_result"),
        "risk_result": state.get("risk_result"),
        "document_result": state.get("document_result"),
    }
    prompt = (
        "You are LoanWise AI's financial insights specialist. Explain the supplied "
        "synthetic loan information in simple language. Do not invent values, guarantee "
        "approval, recommend taking a loan, or present this as regulated financial advice. "
        "Mention missing information and that human review is required.\n\n"
        + json.dumps(context, indent=2)
    )
    response = llm.invoke(prompt)
    return {"insights": str(response.content), "reply": "Financial explanation prepared."}
