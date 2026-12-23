# AI Research Agent

A single CrewAI agent that searches DuckDuckGo and writes a research report,
using `openai/gpt-oss-120b` on Groq, with a Streamlit interface.

## Deploy on Streamlit Community Cloud
1. Deploy this repository with `app.py` as the main file and Python 3.12.
2. In Advanced settings → Secrets, add: `GROQ_API_KEY = "your_key_here"`

Never commit your API key to GitHub.
