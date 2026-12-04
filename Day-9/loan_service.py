def calculate_emi(principal: float, annual_rate: float, tenure_years: float) -> dict:
    """Calculate monthly EMI using the standard reducing-balance formula."""
    if principal <= 0:
        raise ValueError("Principal must be greater than zero.")
    if annual_rate < 0:
        raise ValueError("Interest rate cannot be negative.")
    if tenure_years <= 0:
        raise ValueError("Tenure must be greater than zero.")

    months = int(round(tenure_years * 12))
    if months <= 0:
        raise ValueError("Tenure must be at least one month.")

    monthly_rate = annual_rate / 12 / 100
    if monthly_rate == 0:
        emi = principal / months
    else:
        factor = (1 + monthly_rate) ** months
        emi = principal * monthly_rate * factor / (factor - 1)

    total_payment = emi * months
    return {
        "principal": round(principal, 2),
        "annual_rate": round(annual_rate, 2),
        "tenure_years": round(tenure_years, 2),
        "monthly_emi": round(emi, 2),
        "total_interest": round(total_payment - principal, 2),
        "total_payment": round(total_payment, 2),
    }
