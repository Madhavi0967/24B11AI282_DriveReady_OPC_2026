# LoanWise AI — Day 8: Master Agent & Multi-Agent Orchestration

## Objective
Connect the LoanWise specialist agents through a LangGraph supervisor workflow. The supervisor decides which specialist should handle the user's request and combines the result into a clear response.

This Day 8 package is a **self-contained integration starter** based on the LoanWise project README. Since the exact Day 1–Day 7 source files from your personal repository were not included, the specialist functions here are implemented as compatible Day 8 modules rather than claiming to import your existing Day 7 code. Once your existing files are available, these functions can be connected to them.

## Included files
- `app.py` — command-line chat runner.
- `team.py` — LangGraph supervisor and workflow.
- `agents.py` — LoanWise specialist agents.
- `tools.py` — Groq configuration and deterministic finance helpers.
- `requirements.txt` — Python dependencies.
- `.env.example` — environment-variable template.
- `sample_application.json` — synthetic test data.

## Specialist agents
1. **Loan Intake Agent** — extracts loan details and reports missing information.
2. **EMI & Finance Agent** — calculates EMI, total interest and total repayment when the required inputs are available.
3. **Risk Analysis Agent** — highlights indicative affordability concerns using income, expenses and existing EMI.
4. **Document Verification Agent** — reports that document review requires a supplied sample document; it does not pretend to verify documents that were not provided.
5. **Financial Insights Agent** — explains the supplied figures in plain language.
6. **Supervisor / Master Agent** — routes the request and prepares the combined response.

## Setup (local computer)
1. Install Python 3.10 or later.
2. Extract the `Day-8` folder into your GitHub repository.
3. Open a terminal in this folder.
4. Create a virtual environment:
   ```bash
   python -m venv .venv
   ```
5. Activate it:
   - Windows PowerShell: `.venv\Scripts\Activate.ps1`
   - macOS/Linux: `source .venv/bin/activate`
6. Install packages:
   ```bash
   pip install -r requirements.txt
   ```
7. Copy `.env.example` to `.env` and add your Groq API key:
   ```text
   GROQ_API_KEY=your_groq_api_key
   GROQ_MODEL=openai/gpt-oss-20b
   ```
8. Run:
   ```bash
   python app.py
   ```

Keep `.env` private. Never upload API keys or real customer financial documents to GitHub.

## Example prompts
- `I want a personal loan of 500000. My monthly income is 60000, expenses are 20000 and existing EMI is 5000. Interest rate is 12% and tenure is 36 months.`
- `Calculate EMI for a home loan of 2500000 at 8.5 percent for 20 years.`
- `Review affordability: monthly income 55000, expenses 18000, existing EMI 7000, proposed EMI 12000.`
- `What documents are generally needed for a personal loan?`

## Important limitations
- This is an educational prototype, not a bank system.
- Affordability output is an indicative calculation, not a credit score or loan approval.
- Document verification is not performed unless a document-processing feature and sample document are explicitly connected.
- A human must review all important lending and document decisions.
- Use synthetic data only.

## Day 8 completion checklist
- [ ] Install requirements and configure Groq.
- [ ] Run an EMI request.
- [ ] Run an affordability request.
- [ ] Run a general finance request.
- [ ] Run a request with missing information.
- [ ] Review the supervisor workflow and final combined response.
