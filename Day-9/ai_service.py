from config import GROQ_API_KEY, GROQ_MODEL


SYSTEM_PROMPT = (
    "You are LoanWise AI, an educational loan and personal-finance assistant. "
    "Answer in simple language. Explain that calculations are estimates, not "
    "bank approvals or regulated financial advice. Never ask for passwords, OTPs, "
    "Aadhaar/PAN numbers, bank login credentials, or full account numbers. "
    "Do not claim to approve loans or verify documents."
)


async def answer_finance_question(question: str) -> str:
    """Use Groq when configured; otherwise return a safe setup/help response."""
    if not GROQ_API_KEY:
        return (
            "I can currently calculate EMI using /emi. For AI-powered loan and "
            "finance answers, the project owner must configure GROQ_API_KEY in "
            "the local .env file. Please do not send sensitive personal or banking data."
        )

    try:
        from groq import AsyncGroq

        client = AsyncGroq(api_key=GROQ_API_KEY)
        completion = await client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            temperature=0.3,
            max_tokens=500,
        )
        answer = completion.choices[0].message.content
        return answer or "Sorry, I couldn't prepare an answer. Please try again."
    except Exception:
        return (
            "Sorry, I couldn't reach the AI service right now. Please try again later. "
            "You can still use /emi for an EMI estimate."
        )
