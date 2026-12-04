# Day 9 – Telegram Chatbot Integration

## Project Name
LoanWise AI – Agentic AI for Loan and Finance Management

## Objective
The main objective of Day 9 is to develop a Telegram chatbot
that helps users with loan and financial-related queries.

## Features
1. Telegram bot creation using BotFather.
2. Welcome message using /start command.
3. Help information using /help command.
4. Collect loan application details.
5. Provide EMI calculation.
6. Answer loan eligibility questions.
7. Connect the chatbot with the LoanWise AI Master Agent.
8. Provide financial insights to users.

## Technology Stack
- Python
- Telegram Bot API
- Python Telegram Bot
- LangGraph
- Groq API
- FastAPI

## Workflow
1. User sends a message through Telegram.
2. Telegram bot receives the message.
3. User input is processed by the backend.
4. LoanWise AI Master Agent coordinates the agents.
5. The appropriate agent processes the request.
6. The chatbot sends the response to the user.

## Expected Outcome
A Telegram chatbot that allows users to interact with
LoanWise AI and receive loan and financial assistance.

## Security
- Store API keys and bot tokens in environment variables.
- Never upload secret tokens to GitHub.
- Do not collect sensitive banking credentials.
- All eligibility results are estimates, not loan approvals.

## Status
Day 9 – Documentation and chatbot integration preparation.


## Implementation Status

- [x] Created Telegram bot using BotFather.
- [x] Configured Telegram Bot API.
- [x] Installed Python dependencies.
- [x] Integrated EMI calculator.
- [x] Configured Groq API.
- [x] Successfully executed Telegram chatbot.
- [x] Tested bot commands.

## Telegram Bot

Bot Name: LoanWise AI

Bot Username: @LoanWiseAI_Assistant_Bot

Bot Link:
https://t.me/LoanWiseAI_Assistant_Bot

## Testing

- /start - Welcome message
- /help - Help instructions
- /emi - EMI calculation

## Result

Successfully developed and executed the
LoanWise AI Telegram chatbot.
