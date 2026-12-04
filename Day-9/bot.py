import logging
from telegram import Update
from telegram.ext import (
    Application, CommandHandler, MessageHandler, ConversationHandler,
    ContextTypes, filters,
)
from config import TELEGRAM_BOT_TOKEN
from loan_service import calculate_emi
from ai_service import answer_finance_question

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

AMOUNT, RATE, TENURE = range(3)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Welcome to LoanWise AI! 💙\n\n"
        "I can help with basic loan and finance questions and EMI estimates.\n\n"
        "Commands:\n"
        "/emi - Calculate an estimated EMI\n"
        "/help - Show help\n\n"
        "Please do not share OTPs, passwords, Aadhaar/PAN numbers, "
        "or bank account details."
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "LoanWise AI Help\n\n"
        "/start - Start the bot\n"
        "/emi - Calculate EMI\n"
        "/cancel - Cancel an EMI calculation\n\n"
        "You can also type a general loan or finance question."
    )


async def emi_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Enter the loan amount in rupees (example: 500000).")
    return AMOUNT


async def get_amount(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        amount = float(update.message.text.replace(",", "").replace("₹", "").strip())
        if amount <= 0:
            raise ValueError
        context.user_data["loan_amount"] = amount
        await update.message.reply_text("Enter the annual interest rate in % (example: 10.5).")
        return RATE
    except ValueError:
        await update.message.reply_text("Please enter a valid amount greater than zero.")
        return AMOUNT


async def get_rate(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        rate = float(update.message.text.replace("%", "").strip())
        if rate < 0 or rate > 100:
            raise ValueError
        context.user_data["annual_rate"] = rate
        await update.message.reply_text("Enter the loan tenure in years (example: 5).")
        return TENURE
    except ValueError:
        await update.message.reply_text("Please enter a valid annual interest rate (0–100).")
        return RATE


async def get_tenure(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        years = float(update.message.text.strip())
        if years <= 0 or years > 50:
            raise ValueError
        result = calculate_emi(
            context.user_data["loan_amount"],
            context.user_data["annual_rate"],
            years,
        )
        await update.message.reply_text(
            "Your estimated EMI 💰\n\n"
            f"Loan amount: ₹{result['principal']:,.2f}\n"
            f"Interest rate: {result['annual_rate']}%\n"
            f"Tenure: {result['tenure_years']} years\n"
            f"Monthly EMI: ₹{result['monthly_emi']:,.2f}\n"
            f"Total interest: ₹{result['total_interest']:,.2f}\n"
            f"Total repayment: ₹{result['total_payment']:,.2f}\n\n"
            "This is an estimate, not a loan offer or approval."
        )
        context.user_data.clear()
        return ConversationHandler.END
    except ValueError:
        await update.message.reply_text("Please enter a valid tenure between 0 and 50 years.")
        return TENURE


async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.user_data.clear()
    await update.message.reply_text("EMI calculation cancelled. Send /emi to start again.")
    return ConversationHandler.END


async def chat_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    question = update.message.text.strip()
    if not question:
        return
    await update.message.chat.send_action("typing")
    response = await answer_finance_question(question)
    await update.message.reply_text(response)


def main():
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN is missing. Create a .env file using .env.example."
        )

    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    emi_flow = ConversationHandler(
        entry_points=[CommandHandler("emi", emi_start)],
        states={
            AMOUNT: [MessageHandler(filters.TEXT & ~filters.COMMAND, get_amount)],
            RATE: [MessageHandler(filters.TEXT & ~filters.COMMAND, get_rate)],
            TENURE: [MessageHandler(filters.TEXT & ~filters.COMMAND, get_tenure)],
        },
        fallbacks=[CommandHandler("cancel", cancel)],
    )

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(emi_flow)
    app.add_handler(CommandHandler("cancel", cancel))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, chat_message))

    logger.info("LoanWise AI Telegram bot is starting...")
    app.run_polling()


if __name__ == "__main__":
    main()
