"""
Project 9: AI Research Agent built with LangGraph + a local LLM via Ollama.

How the agent works (ReAct loop drawn as a graph):

  START ─► research ─► ┌──────────┐   wants a tool?   ┌─────────┐
          (web search)  │  agent   │ ───── yes ──────► │  tools  │
                        │  (LLM)   │ ◄──── result ──── │         │
                        └────┬─────┘                   └─────────┘
                             │ no (enough facts)
                             ▼
                          write  ─► END
                (points + LaTeX formulas)

1. "research" always runs a web search first, so answers are grounded in real sources.
2. "agent": the LLM decides on its own which extra tools to call (calculator, Wikipedia, date)
   and loops until it has enough facts.
3. "write": a separate LLM call writes the final answer as bullet points with formulas in
   LaTeX, then formatting.py cleans it with regex so it always displays correctly.

Setup:  install Ollama from https://ollama.com, then:  ollama pull qwen2.5:1.5b
Run:    python agent.py "What is retrieval augmented generation and who uses it?"
"""

import re
import sys
from datetime import datetime
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from formatting import format_answer, to_latex
from tools import ALL_TOOLS, calculator, web_search

# Small model chosen for an 8 GB RAM laptop without a GPU (~1 GB download, ~1.5 GB RAM).
# On a bigger machine try "qwen2.5:7b" or "llama3.1" for better answers.
MODEL = "qwen2.5:1.5b"
NUM_CTX = 4096  # context window: smaller = less RAM
NUM_THREAD = 4  # use the 4 physical cores, leave the rest for Windows
REPORTS = Path(__file__).parent / "reports"

# Prompts are short on purpose: small local models follow short, single-purpose instructions better.
AGENT_PROMPT = """You are a research assistant. Web search results are given below.
Your job now is ONLY to gather facts:
- If the question needs math, call the calculator tool.
- If you need background, call wikipedia_summary.
When you have enough facts, reply with short notes (no formatting needed)."""

# The final answer is written in small single-purpose LLM calls, because a 1.5B model
# follows one simple instruction reliably but often ignores a long multi-part format.
POINTS_PROMPT = """Answer the question using ONLY the information given.
Write 4 to 6 short bullet points. Every line must start with "- ".
If a VERIFIED CALCULATION is given, use exactly that number as the result.
Do not write step-by-step working or formulas."""
MAX_POINTS = 6

FORMULA_PROMPT = r"""Write the math formula used to answer the question, in LaTeX.
Write two lines and nothing else:
line 1: the general formula, e.g.  v = \frac{d}{t}
line 2: the same formula with the numbers put in and the result, e.g.  v = \frac{120}{2} = 60
If a VERIFIED CALCULATION is given, use exactly its numbers and result in line 2.
Do not write $ signs, explanations or words."""

EXPRESSION_PROMPT = """Write ONE arithmetic expression that computes the final numeric answer.
Use only numbers and + - * / ** ( ). Use 3.141592653589793 for pi. Write percentages as /100.
Example for "15% of 2400":  15 / 100 * 2400
Example for "compound amount on 5000 at 10% for 2 years":  5000 * (1 + 10/100) ** 2
Reply with the expression only, nothing else."""

# Questions that need a formula: digits, % or math words
MATH_WORDS = re.compile(
    r"\d|%|\b(calculat\w*|formula|equation|interest|area|volume|speed|velocity|percent\w*|"
    r"average|mean|probability|derivative|integral|solve)\b",
    re.IGNORECASE,
)
URL = re.compile(r"https?://[^\s)\]>\"']+")
MAX_INFO_CHARS = 2500  # keep the writer's input small so it fits the 4096-token context


def formula_matches(formulas: list[str], verified_calc: str) -> bool:
    """True if the last number in the LLM's formula equals the calculator result (within 1%).
    Guards against the model copying an example or doing the math wrong."""
    if not formulas:
        return False
    expected = float(verified_calc.split("=")[-1])
    numbers = re.findall(r"-?\d[\d,]*\.?\d*", formulas[-1].split("=")[-1])
    if not numbers:
        return False
    got = float(numbers[-1].replace(",", ""))
    return abs(got - expected) <= max(0.01 * abs(expected), 0.01)


def clean_formula(text: str) -> list[str]:
    """Strip any $, \\[ \\], code fences or 'line 1:' labels the model added; keep formula lines."""
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:line\s*\d\s*:|[-*]|\d[.)])\s*", "", line, flags=re.IGNORECASE)
        # Remove labels like "The general formula:" in front of the formula
        line = re.sub(r"^[A-Za-z][A-Za-z ]*:\s*", "", line)
        line = re.sub(r"\$+|\\\[|\\\]|\\\(|\\\)|`+", "", line).strip()
        if line and "=" in line and not line.lower().startswith(("latex", "here")):
            lines.append(line)
    return lines[:3]


def build_agent(model: str = MODEL, temperature: float = 0.0):
    base = ChatOllama(model=model, temperature=temperature, num_ctx=NUM_CTX, num_thread=NUM_THREAD)
    llm_with_tools = base.bind_tools(ALL_TOOLS)

    def research(state: MessagesState):
        """Always search the web first so the answer is grounded in real sources,
        even if a small model forgets to call the search tool itself."""
        question = state["messages"][0].content
        results = web_search.invoke({"query": question})
        return {"messages": [SystemMessage(f"Web search results for the question:\n{results}")]}

    def call_model(state: MessagesState):
        messages = [SystemMessage(AGENT_PROMPT)] + state["messages"]
        return {"messages": [llm_with_tools.invoke(messages)]}

    def write_answer(state: MessagesState):
        """Collect everything gathered so far and write the final, formatted answer."""
        msgs = state["messages"]
        question = msgs[0].content
        info = []
        for m in msgs[1:]:
            if isinstance(m, SystemMessage):
                info.append(m.content)
            elif isinstance(m, ToolMessage):
                info.append(f"Result from {m.name} tool: {m.content}")
            elif isinstance(m, AIMessage) and m.content and not m.tool_calls:
                info.append(f"Research notes: {m.content}")
        all_info = "\n\n".join(info)
        info_text = all_info[-MAX_INFO_CHARS:]
        is_math = bool(MATH_WORDS.search(question))
        verified, verified_calc = "", ""

        # Small models make arithmetic mistakes, so the number is computed by the safe
        # calculator and handed to the writer as the verified result.
        if is_math:
            # Only the question is given here: with search results included, small models
            # tend to copy a number from the web instead of computing it.
            raw_expr = base.invoke([SystemMessage(EXPRESSION_PROMPT), HumanMessage(question)]).content
            expr = re.sub(r"[`$]|^.*?:\s*", "", raw_expr.strip().splitlines()[0] if raw_expr.strip() else "")
            expr = expr.replace("^", "**").replace("×", "*").replace("÷", "/").split("=")[0].strip()
            expr = re.sub(r"^\*+|\*+$", "", expr).strip()  # remove markdown bold around it
            result = calculator.invoke({"expression": expr}) if expr else "Error"
            if not result.startswith("Error"):
                # Put it FIRST so the model sees it before any (possibly wrong) numbers from the web
                info_text = (f"VERIFIED CALCULATION (use exactly this result, rounded to 2 decimals):"
                             f"\n{expr} = {result}\n\n" + info_text)
                verified = f"- ✅ Verified with calculator: `{expr}` = **{float(result):,.2f}**"
                verified_calc = f"{expr} = {result}"

        user_msg = HumanMessage(f"Question: {question}\n\nInformation:\n{info_text}")

        # 1) Bullet points
        points = format_answer(base.invoke([SystemMessage(POINTS_PROMPT), user_msg]).content)
        bullets = [line for line in points.splitlines() if line.strip().startswith("- ")]
        bullets = bullets[:MAX_POINTS] or [points]
        if verified_calc:
            # The final number always comes from the calculator, never from the model
            bullets.append(f"- **Calculated result: {float(verified_calc.split('=')[-1]):,.2f}**")
        parts = ["## Answer", "\n".join(bullets)]

        # 2) LaTeX formula - only for questions that involve math
        if is_math:
            # Short input on purpose: long search results distract the small model here
            formula_input = f"Question: {question}"
            if verified_calc:
                formula_input += f"\n\nVERIFIED CALCULATION: {verified_calc}"
            raw = base.invoke([SystemMessage(FORMULA_PROMPT), HumanMessage(formula_input)]).content
            formulas = clean_formula(raw)
            if verified_calc and not formula_matches(formulas, verified_calc):
                formulas = []  # the model wrote a formula that disagrees with the calculator
            copied_example = any(re.match(r"\s*v\s*=", f) for f in formulas)
            if copied_example and not re.search(r"speed|velocity", question, re.IGNORECASE):
                formulas = []  # the model copied the prompt's example (v = d/t)
            if not formulas and verified_calc:
                # Fallback: show the verified calculation itself as the formula
                formulas = [verified_calc.replace("**", "^")]
            if formulas or verified:
                parts.append("## Formula")
                parts.extend(f"$$\n{to_latex(f)}\n$$" for f in formulas)
                if verified:
                    parts.append(verified)

        # 3) Sources - taken from the real search results with regex, so links are never invented
        links = list(dict.fromkeys(URL.findall(all_info)))[:4]
        if links:
            parts.append("## Sources")
            parts.append("\n".join(f"- {link}" for link in links))

        answer = format_answer("\n\n".join(parts))
        return {"messages": [AIMessage(content=answer, name="final_answer")]}

    graph = StateGraph(MessagesState)
    graph.add_node("research", research)
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(ALL_TOOLS))
    graph.add_node("write", write_answer)
    graph.add_edge(START, "research")
    graph.add_edge("research", "agent")
    # If the LLM asked for a tool -> run it; otherwise -> write the final answer
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: "write"})
    graph.add_edge("tools", "agent")
    graph.add_edge("write", END)
    return graph.compile()


def run(question: str, model: str = MODEL, verbose: bool = True) -> str:
    agent = build_agent(model)
    final = ""
    # stream_mode="values" gives the full state after each step, so we can show progress
    seen = 0
    for state in agent.stream(
        {"messages": [HumanMessage(question)]},
        stream_mode="values",
        config={"recursion_limit": 20},
    ):
        for msg in state["messages"][seen:]:
            if verbose and isinstance(msg, AIMessage) and msg.tool_calls:
                for call in msg.tool_calls:
                    print(f"🔧 {call['name']}({call['args']})")
            elif verbose and isinstance(msg, ToolMessage):
                print(f"   ↳ got {len(str(msg.content))} chars from {msg.name}")
            elif verbose and isinstance(msg, AIMessage) and msg.name != "final_answer":
                print("✍️  facts gathered, writing the answer in points...")
            if isinstance(msg, AIMessage) and msg.name == "final_answer":
                final = msg.content
        seen = len(state["messages"])
    return final


def save_report(question: str, report: str) -> Path:
    REPORTS.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", question.lower()).strip("_")[:50]
    path = REPORTS / f"{datetime.now():%Y%m%d_%H%M}_{slug}.md"
    path.write_text(f"# {question}\n\n{report}\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What is LangGraph and how is it different from LangChain?"
    print(f"❓ {q}\n")
    answer = run(q)
    print("\n" + "=" * 70 + "\n" + answer)
    print(f"\n📄 Report saved to {save_report(q, answer)}")
