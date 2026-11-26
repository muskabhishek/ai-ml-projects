# Project 9: AI Research Agent (LangGraph + Ollama)

An autonomous agent that **decides by itself** which tools to use to answer a research question, then writes a structured Markdown report. It runs **100% locally** with a free open-source LLM through Ollama.

## Architecture
```
START → [research: web search] → [agent (LLM)] → wants a tool? → [tools] ─┐
                                       ▲                                  │
                                       └─────────── tool result ──────────┘
                                       │ no
                                       ▼
                 [write: points + LaTeX formula + verified math + sources]
                                       ▼
                                      END  → report saved to reports/
```
- **Answer format**: answers always come as **bullet points**, with any **formula written in LaTeX** (rendered in the web app) and **sources** pulled from the real search results.
- **Verified math**: for math questions the number is computed by the safe calculator, not guessed by the LLM, and shown as "✅ Verified with calculator".
- **`formatting.py`**: a regex clean-up layer that converts plain math (`r/n`, `^(nt)`, `*`, `π`) into proper LaTeX, turns paragraphs into points, removes duplicate points and escapes currency `$`. It has 10 pytest tests.
- **LangGraph `StateGraph`** with a conditional edge (`tools_condition`): the ReAct pattern, plus a final `write` node.
- **Tool calling**: `web_search` (DuckDuckGo), `wikipedia_summary`, `calculator`, `current_date`.
- **Safe calculator** built on Python's `ast` module, with no `eval()`.
- Streamlit chat UI that shows each tool call live.

## Setup
1. Install Ollama: https://ollama.com/download
2. `ollama pull qwen2.5:1.5b` (about 1 GB, chosen to fit an 8 GB RAM laptop). With 16 GB RAM, `qwen2.5:7b` gives better answers. To switch, change `MODEL` in `agent.py` or the model box in the Streamlit sidebar.

## Run
```bash
python agent.py "Compare the population of India and China and give the difference"
streamlit run app.py
```
