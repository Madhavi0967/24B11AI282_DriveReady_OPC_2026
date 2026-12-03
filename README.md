# LoanWise AI 💰
## Agentic AI for Loan and Finance Management

LoanWise AI is an educational Agentic AI project focused on simplifying loan-related workflows and helping users understand their personal loan information.

The project is being developed day by day as part of an Agentic AI workshop. The long-term goal is to build a multi-agent system that can analyse loan applications, calculate repayments, identify financial risks, review supporting documents, and prepare clear assessment reports.

> **Important:** LoanWise AI is an educational prototype. It does not provide actual bank approvals, credit decisions, or regulated financial advice. Use synthetic sample data during development and demonstrations.

--- 

## Project Goals

- Collect basic loan application information.
- Calculate estimated monthly loan repayments (EMI).
- Explain loan-related figures in simple language.
- Estimate affordability using income, expenses, and existing EMIs.
- Identify missing information and possible repayment risks.
- Extract relevant information from sample financial documents.
- Generate a clear loan assessment summary for human review.

## Planned AI Agents

| Agent | Responsibility |
|---|---|
| Loan Eligibility Agent | Reviews the supplied income, expenses, existing EMIs, and requested loan details to produce an indicative assessment. |
| EMI & Finance Agent | Calculates EMI, total repayment, total interest, and repayment schedules using Python tools. |
| Risk Analysis Agent | Highlights affordability concerns, unusual figures, and information that needs human review. |
| Document Verification Agent | Extracts and compares information from user-provided sample documents; flags missing or inconsistent details. |
| Financial Insights Agent | Explains the results and provides general budgeting and repayment insights. |
| Master / Coordinator Agent | Routes tasks to the relevant agents, combines their outputs, and prepares the final report. |

## Planned Technology Stack

- **Python** – application logic and calculations
- **LangChain / LangGraph** – LLM integration and agent orchestration
- **Groq API** – access to a supported language model
- **Streamlit** – web interface
- **SQLite** – local application data storage
- **Pandas** – data processing
- **Plotly** – charts and dashboards

The exact tools may change as the project develops.

## Repository Structure

```text
LoanWise-AI/
├── agents/
├── data/
├── utils/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Day-wise Development Log

### Day 1 – Project Initialization and LLM Setup
- Created the initial project structure.
- Added project documentation and dependency files.
- Set up access to an LLM using the Groq API.
- Created a basic LoanWise AI assistant prompt.
- Tested the assistant with a sample loan-related question.

### Upcoming Work
- Day 2 – Loan application inputs and validation
- Day 3 – EMI calculation utility
- Day 4 – Indicative loan affordability / eligibility analysis
- Day 5 – Financial risk analysis
- Day 6 – Sample document information extraction
- Day 7 – Financial insights agent
- Day 8 – Master agent and workflow orchestration
- Day 9 – Database integration
- Day 10 – Streamlit dashboard
- Day 11 – Testing and improvements
- Day 12 – Final integration and documentation

## Day 1 – How to Set Up and Run

### Option A: Google Colab (recommended for the Day 1 notebook)

1. Open the `agenticAI_LoanWise_Day1.ipynb` notebook in Google Colab.
2. Install the required package by running the installation cell.
3. Create a Groq API key in your Groq account.
4. In Google Colab, open **Secrets** (key icon in the left sidebar).
5. Add a secret named `GROQ_API_KEY` and paste your API key as its value.
6. Enable notebook access to that secret.
7. Run the notebook cells from top to bottom.
8. Test the assistant using the sample questions.

Never paste an API key directly into a notebook or commit it to GitHub.

### Option B: Run the application locally

1. Install Python and Git.
2. Clone this repository:

   ```bash
   git clone YOUR_GITHUB_REPOSITORY_URL
   cd LoanWise-AI
   ```

3. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   Windows PowerShell:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Create a `.env` file locally and add your key:

   ```text
   GROQ_API_KEY=your_groq_api_key
   ```

6. Run the app (once the Streamlit app is implemented):

   ```bash
   streamlit run app.py
   ```

The `.env` file must remain local and must never be uploaded to GitHub.

## Day 1 GitHub Upload

After adding the Day 1 files, run:

```bash
git status
git add .
git commit -m "Day 1 - Project initialization and LLM setup"
git push origin main
```

If your repository uses a different default branch, replace `main` with that branch name.

## Safety and Privacy

- Use synthetic customer records and sample documents for the workshop.
- Do not upload Aadhaar numbers, PAN details, bank account numbers, passwords, or real bank statements to the public repository.
- Do not treat an AI-generated estimate as a loan approval.
- Keep final lending decisions and document verification under authorized human review.
- Explain assumptions and limitations in every assessment.

## Project Status

🚧 **In Development** – Day 1 setup and initial LLM assistant.

