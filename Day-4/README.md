# Day 4 — Agent Tools, Pydantic and Google Sheets

## Objective

Give the LoanWise AI agent well-defined tools, validate structured loan data, and store inquiries only after the user consents.

## Tools

| Tool | Purpose |
|---|---|
| `calculate_emi` | Estimated monthly EMI, total payable and total interest (calculated in Python, not by the model) |
| `check_affordability` | Indicative share of monthly income going to EMIs. **Not** an eligibility decision |
| `validate_loan_inquiry` | Lists missing or invalid inquiry details; saves nothing |
| `save_loan_inquiry` | Saves a validated inquiry as `pending_review` after explicit consent |
| `list_loan_inquiries` | Shows the latest stored inquiries from the sheet |

## Concepts

- Function calling and the `@tool` decorator (name, docstring, type hints).
- The EMI formula and the 0% interest edge case.
- Pydantic models, ranges, allowed values and a custom validator.
- Google Sheets access with `gspread` and row insertion.
- Handling missing inputs, API errors and consent.
- Spreadsheet formula injection: rows are written with `RAW`, and leading `=+-@` is stripped from text.
- Trimming chat history without cutting a tool call in half.

## Inquiry record fields

`inquiry_id`, `applicant_label` (first name or nickname only), `loan_type`, `loan_amount`, `annual_interest_rate`, `tenure_months`, `monthly_income`, `existing_monthly_emi`, `calculated_emi`, `emi_to_income_percent`, `status` (always `pending_review`), `created_at_utc`.

## Files

| File | Purpose |
|---|---|
| `LoanWise_AI_Day4.ipynb` | Step-by-step Colab notebook |
| `task.py` | The same code as a runnable script (Colab or local) |
| `test.csv` | Test questions with `expected_tools` and `expected_terms` |

## Run

1. Open the Day 4 notebook in Google Colab.
2. Add `GROQ_API_KEY` to Colab Secrets and enable notebook access.
3. Run the cells in order. Step 2 upgrades LangChain and gspread; restart the session if you see an `ImportError`.
4. Allow the Google sign-in pop-up in Step 7 (the sheet `LoanWise Loan Inquiries` is created in your Drive). If you skip it, only saving and listing are disabled.
5. Use fictional data only.
6. Upload `test.csv` when asked. PASS means the expected tools and terms were found; read the full answers as well.

To run `task.py` locally: `pip install -U langchain langchain_groq gspread pydantic pandas`, set the `GROQ_API_KEY` environment variable, add a Google service-account file for gspread, then `python task.py`.

## Safety

- The model never calculates EMI; Python does.
- A valid record is not an approved loan. Records are `pending_review` and need a lender's authorised officer.
- Nothing is saved without explicit consent, and labels that look like IDs or phone numbers are rejected.
- The affordability bands (up to 40% lower, up to 50% moderate) are illustrative teaching thresholds, not any lender's policy.
- Use fictional data. Do not enter Aadhaar, PAN, OTP, passwords, phone or bank-account details.
