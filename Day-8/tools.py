"""Shared configuration and deterministic finance utilities for LoanWise AI."""
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

def get_llm():
    """Create the Groq chat model using environment configuration."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is missing. Copy .env.example to .env and add your Groq key."
        )
    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    return ChatGroq(model=model_name, temperature=0, max_retries=2)

def calculate_emi(principal: float, annual_rate: float, tenure_months: int) -> dict:
    """Calculate EMI, total repayment and interest using the standard reducing-balance formula."""
    if principal <= 0:
        raise ValueError("Loan amount must be greater than zero.")
    if annual_rate < 0:
        raise ValueError("Interest rate cannot be negative.")
    if tenure_months <= 0:
        raise ValueError("Tenure must be greater than zero.")

    monthly_rate = annual_rate / 12 / 100
    if monthly_rate == 0:
        emi = principal / tenure_months
    else:
        factor = (1 + monthly_rate) ** tenure_months
        emi = principal * monthly_rate * factor / (factor - 1)

    total_payment = emi * tenure_months
    return {
        "monthly_emi": round(emi, 2),
        "total_repayment": round(total_payment, 2),
        "total_interest": round(total_payment - principal, 2),
        "tenure_months": tenure_months,
        "annual_interest_rate": annual_rate,
    }

def calculate_affordability(monthly_income: float, monthly_expenses: float,
                             existing_emi: float, proposed_emi: float | None = None) -> dict:
    """Return a simple indicative monthly cash-flow view; not a lending decision."""
    values = [monthly_income, monthly_expenses, existing_emi]
    if any(value < 0 for value in values):
        raise ValueError("Income, expenses and existing EMI cannot be negative.")
    if proposed_emi is not None and proposed_emi < 0:
        raise ValueError("Proposed EMI cannot be negative.")

    available_before_new_loan = monthly_income - monthly_expenses - existing_emi
    total_emi = existing_emi + (proposed_emi or 0)
    balance_after_new_emi = monthly_income - monthly_expenses - total_emi
    emi_ratio = (total_emi / monthly_income * 100) if monthly_income else None

    flags = []
    if available_before_new_loan < 0:
        flags.append("Current expenses and existing EMI exceed monthly income.")
    if balance_after_new_emi < 0:
        flags.append("The proposed EMI would make the estimated monthly balance negative.")
    if emi_ratio is not None and emi_ratio > 40:
        flags.append("Total EMI is above 40% of monthly income; review affordability carefully.")

    return {
        "available_before_new_loan": round(available_before_new_loan, 2),
        "estimated_balance_after_new_emi": round(balance_after_new_emi, 2),
        "total_emi": round(total_emi, 2),
        "emi_to_income_percent": round(emi_ratio, 2) if emi_ratio is not None else None,
        "risk_flags": flags,
        "note": "Indicative cash-flow estimate only; not a loan approval or credit assessment."
    }
