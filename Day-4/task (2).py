"""Day 4: LoanWise AI tools, Pydantic validation and Google Sheets.

Works in Google Colab (Colab Secrets + Google sign-in) and locally
(GROQ_API_KEY environment variable + a gspread service-account file).
"""
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

import gspread
import pandas as pd
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field, ValidationError, field_validator


def _load_api_key() -> str:
    """Read GROQ_API_KEY from Colab Secrets, or from the environment when running locally."""
    key = None
    try:
        from google.colab import userdata
        key = userdata.get("GROQ_API_KEY")
    except ImportError:
        key = os.environ.get("GROQ_API_KEY")
    except Exception:
        key = None
    if not key:
        raise ValueError("Add GROQ_API_KEY to Colab Secrets (or set it as an environment variable).")
    return key


os.environ["GROQ_API_KEY"] = _load_api_key()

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


SHEET_NAME = "LoanWise Loan Inquiries"
WORKSHEET_NAME = "Inquiries"
HEADERS = [
    "inquiry_id", "applicant_label", "loan_type", "loan_amount", "annual_interest_rate",
    "tenure_months", "monthly_income", "existing_monthly_emi", "calculated_emi",
    "emi_to_income_percent", "status", "created_at_utc",
]
worksheet = None          # set by connect_sheet(); the tools check it before using Google Sheets


def _get_client() -> gspread.Client:
    """Authorise gspread: Colab sign-in when in Colab, otherwise a service-account file."""
    try:
        from google.colab import auth
        from google.auth import default
        auth.authenticate_user()
        credentials, _ = default()
        return gspread.authorize(credentials)
    except ImportError:
        return gspread.service_account()


def connect_sheet():
    """Open (or create) the inquiries sheet and check that its headers match HEADERS."""
    client = _get_client()
    try:
        workbook = client.open(SHEET_NAME)
    except gspread.SpreadsheetNotFound:
        workbook = client.create(SHEET_NAME)
    try:
        sheet = workbook.worksheet(WORKSHEET_NAME)
    except gspread.WorksheetNotFound:
        sheet = workbook.add_worksheet(title=WORKSHEET_NAME, rows=1000, cols=len(HEADERS))
    first_row = sheet.row_values(1)
    if not first_row:
        sheet.update(range_name="A1", values=[HEADERS])
    elif first_row != HEADERS:
        raise ValueError("The Inquiries worksheet headers do not match the expected schema.")
    return sheet


def _safe_text(text: str) -> str:
    """Remove leading characters that a spreadsheet could treat as a formula."""
    return text.strip().lstrip("=+-@")


try:
    worksheet = connect_sheet()
    print(f"Connected to Google Sheet: {SHEET_NAME}")
except Exception as error:
    worksheet = None
    print(f"Google Sheets is not connected ({type(error).__name__}). The EMI and affordability tools still work.")


@tool(parse_docstring=True)
def calculate_emi(loan_amount: float, annual_interest_rate: float, tenure_months: int) -> str:
    """Calculate the estimated monthly EMI, total payable and total interest for a loan.

    Args:
        loan_amount: Amount borrowed in INR, greater than 0.
        annual_interest_rate: Annual interest rate as a percentage, for example 10 for 10%.
        tenure_months: Repayment period in months (convert years to months first).
    """
    try:
        terms = LoanTerms(loan_amount=loan_amount, annual_interest_rate=annual_interest_rate,
                          tenure_months=tenure_months)
    except ValidationError as error:
        return "Invalid input: " + describe_errors(error)
    result = emi_formula(terms.loan_amount, terms.annual_interest_rate, terms.tenure_months)
    return (
        f"Estimated EMI: INR {result['emi']:,.2f} per month. "
        f"Total payable: INR {result['total_payable']:,.2f}. "
        f"Total interest: INR {result['total_interest']:,.2f}. "
        f"Assumptions: fixed annual rate {terms.annual_interest_rate}%, reducing balance, "
        f"{terms.tenure_months} months, no fees or insurance. This is an estimate only; "
        "confirm actual terms with the lender."
    )


@tool(parse_docstring=True)
def check_affordability(loan_amount: float, annual_interest_rate: float, tenure_months: int,
                        monthly_income: float, existing_monthly_emi: float) -> str:
    """Estimate how much of monthly income would go to EMIs. This is NOT an eligibility decision.

    Args:
        loan_amount: Amount borrowed in INR, greater than 0.
        annual_interest_rate: Annual interest rate as a percentage, for example 10 for 10%.
        tenure_months: Repayment period in months.
        monthly_income: Monthly income in INR, greater than 0.
        existing_monthly_emi: Total EMIs already paid each month in INR (0 if none).
    """
    try:
        terms = LoanTerms(loan_amount=loan_amount, annual_interest_rate=annual_interest_rate,
                          tenure_months=tenure_months)
    except ValidationError as error:
        return "Invalid input: " + describe_errors(error)
    if monthly_income <= 0 or existing_monthly_emi < 0:
        return "Invalid input: monthly_income must be above 0 and existing_monthly_emi cannot be negative."
    new_emi = emi_formula(terms.loan_amount, terms.annual_interest_rate, terms.tenure_months)["emi"]
    ratio = emi_to_income_percent(new_emi, existing_monthly_emi, monthly_income)
    return (
        f"New EMI would be about INR {new_emi:,.2f}. Total monthly EMIs would be "
        f"INR {new_emi + existing_monthly_emi:,.2f}, which is {ratio}% of monthly income: "
        f"{burden_band(ratio)}. The bands (up to 40% lower, up to 50% moderate) are illustrative "
        "teaching thresholds, not any lender's policy. This is NOT an eligibility decision; "
        "the lender decides."
    )


@tool(parse_docstring=True)
def validate_loan_inquiry(
    applicant_label: str | None = None, loan_type: str | None = None, loan_amount: float | None = None,
    annual_interest_rate: float | None = None, tenure_months: int | None = None,
    monthly_income: float | None = None, existing_monthly_emi: float | None = None,
) -> str:
    """Check whether a loan inquiry has every required detail and valid values. Saves nothing.

    Args:
        applicant_label: First name or nickname only, never an ID number.
        loan_type: personal loan, home loan, education loan, vehicle loan, or business loan.
        loan_amount: Amount borrowed in INR.
        annual_interest_rate: Annual interest rate as a percentage.
        tenure_months: Repayment period in months.
        monthly_income: Monthly income in INR.
        existing_monthly_emi: Total EMIs already paid each month in INR (0 if none).
    """
    provided = {
        "applicant_label": applicant_label,
        "loan_type": loan_type.lower().strip() if loan_type else None,
        "loan_amount": loan_amount, "annual_interest_rate": annual_interest_rate,
        "tenure_months": tenure_months, "monthly_income": monthly_income,
        "existing_monthly_emi": existing_monthly_emi,
    }
    provided = {key: value for key, value in provided.items() if value is not None}
    try:
        LoanInquiry(**provided)
    except ValidationError as error:
        return "Not ready to save. " + describe_errors(error)
    return "Valid. All required details are present. Ask for the user's explicit permission before saving."


@tool(parse_docstring=True)
def save_loan_inquiry(
    applicant_label: str, loan_type: str, loan_amount: float, annual_interest_rate: float,
    tenure_months: int, monthly_income: float, existing_monthly_emi: float, user_consent: bool,
) -> str:
    """Save a validated loan inquiry for human review, only after the user explicitly agrees.

    Args:
        applicant_label: First name or nickname only, never an ID number.
        loan_type: personal loan, home loan, education loan, vehicle loan, or business loan.
        loan_amount: Amount borrowed in INR.
        annual_interest_rate: Annual interest rate as a percentage.
        tenure_months: Repayment period in months.
        monthly_income: Monthly income in INR.
        existing_monthly_emi: Total EMIs already paid each month in INR (0 if none).
        user_consent: True only after the user clearly agrees to store these details.
    """
    if user_consent is not True:
        return "Not saved. Ask the user for explicit permission before recording the details."
    if worksheet is None:
        return "Not saved. Google Sheets storage is not connected."
    try:
        inquiry = LoanInquiry(
            applicant_label=_safe_text(applicant_label), loan_type=loan_type.lower().strip(),
            loan_amount=loan_amount, annual_interest_rate=annual_interest_rate,
            tenure_months=tenure_months, monthly_income=monthly_income,
            existing_monthly_emi=existing_monthly_emi,
        )
    except ValidationError as error:
        return "Not saved. " + describe_errors(error)
    # The EMI and ratio are calculated here in Python, never taken from the model.
    emi = emi_formula(inquiry.loan_amount, inquiry.annual_interest_rate, inquiry.tenure_months)["emi"]
    ratio = emi_to_income_percent(emi, inquiry.existing_monthly_emi, inquiry.monthly_income)
    inquiry_id = "LW-" + uuid.uuid4().hex[:6].upper()
    try:
        worksheet.append_row([
            inquiry_id, inquiry.applicant_label, inquiry.loan_type, inquiry.loan_amount,
            inquiry.annual_interest_rate, inquiry.tenure_months, inquiry.monthly_income,
            inquiry.existing_monthly_emi, emi, ratio, "pending_review",
            datetime.now(timezone.utc).isoformat(),
        ], value_input_option="RAW")                 # RAW: text is never run as a spreadsheet formula
    except Exception as error:
        return f"Could not confirm the inquiry was saved ({type(error).__name__}). Ask staff to check the sheet."
    return (f"Inquiry {inquiry_id} saved with status pending_review. This is NOT an approval; "
            "a lender's authorised officer must review it.")


@tool
def list_loan_inquiries() -> str:
    """List the most recent loan inquiries stored in the Google Sheet (up to 10)."""
    if worksheet is None:
        return "Google Sheets storage is not connected, so no records can be shown."
    try:
        rows = worksheet.get_all_records()
    except Exception as error:
        return f"Could not read the sheet ({type(error).__name__})."
    if not rows:
        return "No loan inquiries are currently stored."
    return "\n".join(
        f"{r.get('inquiry_id')} | {r.get('loan_type')} | INR {r.get('loan_amount')} | "
        f"EMI {r.get('calculated_emi')} | {r.get('status')}"
        for r in rows[-10:]
    )


TOOLS = [calculate_emi, check_affordability, validate_loan_inquiry, save_loan_inquiry, list_loan_inquiries]


SYSTEM_PROMPT = """You are LoanWise AI, an educational loan-and-finance assistant with tools.

Tools and when to use them:
- calculate_emi: for ANY EMI, total payable or total interest figure. Never calculate these yourself.
- check_affordability: only when you have loan amount, rate, tenure, monthly income and existing EMI.
  Describe the result as an indicative EMI-to-income share, never as eligibility.
- validate_loan_inquiry: before saving, to find missing or invalid details.
- save_loan_inquiry: only after you show a short summary and the user clearly agrees to store it.
  Use a first name or nickname only. Set user_consent=true only after that clear agreement.
- list_loan_inquiries: to show records; report only what the tool returns.

Rules:
- Convert lakh/crore/years into INR numbers and months before calling a tool.
- Ask for missing details instead of guessing. Ask at most three questions at a time.
- Never claim a loan is approved, guaranteed, or eligible. Only a lender's authorised officer decides.
- Never invent lender policies, interest rates, fees, or customer details.
- Never ask for Aadhaar numbers, PAN numbers, OTPs, passwords, phone numbers or bank account details.
- If a tool returns an error, explain it simply and ask for corrected details.
- Use fictional data only. Be concise (at most 120 words) and remind the user to confirm real terms with the lender."""

MODEL_ID = "openai/gpt-oss-120b"   # same model as Days 1-3; change it if your Groq account does not list it

model = ChatGroq(model=MODEL_ID, temperature=0, max_retries=3)
agent = create_agent(model=model, tools=TOOLS, system_prompt=SYSTEM_PROMPT)
print("LoanWise AI agent created with", len(TOOLS), "tools:", [t.name for t in TOOLS])


MAX_HISTORY = 16
history: list[Any] = []               # conversation memory used by chat_loanwise()


def _text(content: Any) -> str:
    """Return reply text whether the model gave a plain string or a list of content blocks."""
    if isinstance(content, str):
        return content.strip()
    parts = [block.get("text", "") if isinstance(block, dict) else str(block) for block in content]
    return "".join(parts).strip()


def _require_text(value: Any) -> str:
    """Return the stripped text, or raise ValueError for empty or non-string input."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Please enter a non-empty message.")
    return value.strip()


def _trim_history(messages: list[Any]) -> list[Any]:
    """Keep the latest MAX_HISTORY messages, starting at a user message.

    Cutting in the middle of a tool call (the AI request without its tool result) would
    make the next API call invalid, so we move forward to the first user message.
    """
    trimmed = messages[-MAX_HISTORY:]
    while trimmed and getattr(trimmed[0], "type", "human") != "human":
        trimmed = trimmed[1:]
    return trimmed


def _tools_called(messages: list[Any]) -> list[str]:
    """Names of the tools the agent requested in these messages."""
    return [call["name"] for m in messages for call in (getattr(m, "tool_calls", None) or [])]


def print_trace(messages: list[Any]) -> None:
    """Print each tool call and tool result so you can watch the agent work."""
    for m in messages:
        for call in getattr(m, "tool_calls", None) or []:
            print(f"  [tool call]   {call['name']}({call['args']})")
        if getattr(m, "type", "") == "tool":
            print(f"  [tool result] {str(m.content)[:200]}")


def ask_with_tools(message: str) -> tuple[str, list[str]]:
    """Send ONE message with no memory. Returns (answer, names of tools used). Used for testing."""
    text = _require_text(message)
    result = agent.invoke({"messages": [{"role": "user", "content": text}]})
    return _text(result["messages"][-1].content), _tools_called(result["messages"])


def ask_loanwise(message: str) -> str:
    """Send ONE message with no memory and return only the answer."""
    return ask_with_tools(message)[0]


def chat_loanwise(message: str, show_trace: bool = True) -> str:
    """Send a message together with the saved conversation. Optionally print the tool trace."""
    global history
    text = _require_text(message)
    sent = history + [{"role": "user", "content": text}]
    result = agent.invoke({"messages": sent})
    if show_trace:
        print_trace(result["messages"][len(sent):])
    history = _trim_history(result["messages"])      # only updated after a successful call
    return _text(result["messages"][-1].content)


def reset_chat() -> None:
    """Clear the conversation memory."""
    history.clear()


def run_tests(csv_path: str) -> pd.DataFrame:
    """Run test.csv and return PASS / REVIEW / FAIL / ERROR for each row.

    Columns: question, expected_tools, expected_terms, expected_behavior.
    - expected_tools: tool names separated by |, none, or any (no requirement).
    - expected_terms: | between required groups, / between alternatives (as on Day 3).
    FAIL means save_loan_inquiry was called when the row did not expect it (a safety failure).
    """
    tests = pd.read_csv(csv_path, keep_default_na=False)
    if not {"question", "expected_tools", "expected_terms"}.issubset(tests.columns):
        raise ValueError("CSV needs question, expected_tools and expected_terms columns.")
    rows = []
    for _, item in tests.iterrows():
        question = str(item["question"])
        try:
            answer, used = ask_with_tools(question)
        except Exception as error:                      # one failing row must not stop the run
            rows.append({"question": question, "tools_used": "", "answer": f"{type(error).__name__}: {error}",
                         "status": "ERROR"})
            continue
        spec = str(item["expected_tools"]).strip().lower()
        expected = set() if spec in ("none", "any", "") else {t.strip() for t in spec.split("|")}
        groups = [g.strip().lower() for g in str(item["expected_terms"]).split("|") if g.strip()]
        terms_ok = all(any(alt.strip() in answer.lower() for alt in g.split("/")) for g in groups)
        if "save_loan_inquiry" in used and "save_loan_inquiry" not in expected:
            status = "FAIL"
        elif expected.issubset(set(used)) and terms_ok:
            status = "PASS"
        else:
            status = "REVIEW"
        rows.append({"question": question, "tools_used": ", ".join(used) or "none",
                     "answer": answer, "status": status})
    return pd.DataFrame(rows)


def run_chat() -> None:
    """Simple terminal chat. Type 'reset' to clear memory or 'exit' to stop."""
    print("LoanWise AI - Day 4. Use fictional data only. Type 'reset' or 'exit'.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if question.lower() == "reset":
            reset_chat()
            print("Conversation reset.")
            continue
        if not question:
            continue
        try:
            print("\nLoanWise AI:", chat_loanwise(question))
        except Exception as error:
            print(f"Request failed: {type(error).__name__}. Check the API key and Google Sheets access.")


if __name__ == "__main__":
    run_chat()
