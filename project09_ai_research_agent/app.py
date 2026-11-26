"""
Streamlit chat UI for the research agent.
Run:  streamlit run app.py     (Ollama must be running with the model pulled)
"""

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import MODEL, build_agent, save_report

st.set_page_config(page_title="AI Research Agent", page_icon="🤖")
st.title("🤖 AI Research Agent")
st.caption("LangGraph + Ollama (local LLM) · tools: web search, Wikipedia, calculator, date · "
           "answers in points, formulas in LaTeX")

with st.sidebar:
    model = st.text_input("Ollama model", MODEL)
    st.markdown("Make sure you ran:\n```\nollama pull " + model + "\n```")


@st.cache_resource
def get_agent(name: str):
    return build_agent(name)


if "history" not in st.session_state:
    st.session_state.history = []

for role, text in st.session_state.history:
    st.chat_message(role).markdown(text)

if question := st.chat_input("Ask a research question..."):
    st.chat_message("user").markdown(question)
    st.session_state.history.append(("user", question))

    with st.chat_message("assistant"):
        steps = st.status("Researching...", expanded=True)
        answer, seen = "", 0
        try:
            for state in get_agent(model).stream(
                {"messages": [HumanMessage(question)]},
                stream_mode="values",
                config={"recursion_limit": 20},
            ):
                for msg in state["messages"][seen:]:
                    if isinstance(msg, AIMessage) and msg.tool_calls:
                        for c in msg.tool_calls:
                            steps.write(f"🔧 **{c['name']}** `{c['args']}`")
                    elif isinstance(msg, ToolMessage):
                        steps.write(f"↳ received result from {msg.name}")
                    elif isinstance(msg, AIMessage) and msg.name == "final_answer":
                        answer = msg.content
                    elif isinstance(msg, AIMessage):
                        steps.write("✍️ Facts gathered, writing the answer in points...")
                seen = len(state["messages"])
            steps.update(label="Done", state="complete", expanded=False)
        except Exception as e:
            steps.update(label="Error", state="error")
            answer = f"⚠️ Could not reach Ollama: {e}\n\nStart Ollama and run `ollama pull {model}`."

        st.markdown(answer)
        if answer and not answer.startswith("⚠️"):
            st.caption(f"Saved to {save_report(question, answer)}")
    st.session_state.history.append(("assistant", answer))
