import os
from datetime import date

# Turn off CrewAI's telemetry and tracing prompts (must be set before importing crewai)
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"

import streamlit as st
from crewai import LLM, Agent, Crew, Task
from crewai.tools import tool
from ddgs import DDGS


# ---------- 1. The free search tool ----------
@tool("web_search")
def web_search(query: str) -> str:
    """Search the web with DuckDuckGo. Input is a short search query."""
    try:
        results = DDGS().text(query, max_results=4)
    except Exception as error:
        return f"Search failed: {error}"
    if not results:
        return "No results found."
    # Keep results short so we stay inside Groq's free token limit
    return "\n\n".join(
        f"Title: {r['title']}\nURL: {r['href']}\nSummary: {r['body'][:300]}"
        for r in results
    )


# ---------- 2. The agent, its task and the crew ----------
def run_research(topic: str, api_key: str) -> str:
    # Groq speaks the same "language" as OpenAI, so we point the OpenAI client at Groq
    llm = LLM(
        model="openai/gpt-oss-120b",
        provider="openai",
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key,
        temperature=0.3,
        max_tokens=2500,
        reasoning_effort="low",
        max_retries=5,  # waits and retries if we hit the rate limit
    )

    web_search.current_usage_count = 0  # reset the search counter for each report
    web_search.max_usage_count = 3

    researcher = Agent(
        role="Research Analyst",
        goal="Write accurate, clear research reports backed by web sources",
        backstory="You are a careful researcher. You never invent facts or links.",
        tools=[web_search],
        llm=llm,
        max_iter=6,
        allow_delegation=False,
        verbose=True,
    )

    task = Task(
        description=(
            f"Today is {date.today():%d %B %Y}. Research this topic: {topic}\n"
            "Use web_search up to 3 times with different queries, then write the report. "
            "Use only information and URLs found in the search results. "
            "If something is unclear or missing, say so."
        ),
        expected_output=(
            "A Markdown report of 500-700 words with these headings: "
            "Title, Summary, Key Findings, Analysis, Conclusion, Sources (with URLs)."
        ),
        agent=researcher,
    )

    crew = Crew(agents=[researcher], tasks=[task], verbose=True)
    return crew.kickoff().raw


# ---------- 3. The Streamlit page ----------
def get_api_key() -> str:
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return ""


st.set_page_config(page_title="AI Research Agent", page_icon="🔎")
st.title("🔎 AI Research Agent")
st.write("Enter a topic. The agent searches the web and writes a report.")

api_key = get_api_key()
if not api_key:
    st.error("GROQ_API_KEY is missing. Add it in your app's Settings → Secrets.")
    st.stop()

topic = st.text_input("Research topic", placeholder="e.g. Solar energy in Pakistan")

if st.button("Write report", type="primary"):
    if not topic.strip():
        st.warning("Please type a topic first.")
    else:
        try:
            with st.spinner("Researching... this can take a minute or two."):
                st.session_state.report = run_research(topic.strip(), api_key)
        except Exception as error:
            st.session_state.pop("report", None)
            st.error(f"Something went wrong: {error}")

# Kept in session_state so the report stays on screen after downloading
if "report" in st.session_state:
    st.markdown(st.session_state.report)
    st.download_button(
        "Download report",
        st.session_state.report,
        file_name="research_report.md",
        mime="text/markdown",
    )
