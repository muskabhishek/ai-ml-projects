"""
Tools the agent can call. The LLM reads each docstring to decide WHEN and HOW to use a tool,
so the docstrings are written as instructions for the model.
"""

import ast
import math
import operator
import re
import time
from datetime import datetime

import requests
from ddgs import DDGS
from langchain_core.tools import tool


@tool
def web_search(query: str) -> str:
    """Search the web for recent information. Input: a short search query.
    Returns the top results with title, link and snippet."""
    results, error = None, None
    for attempt in range(3):  # retry: DuckDuckGo briefly blocks rapid repeated searches
        try:
            results = DDGS().text(query, max_results=4)  # few results = fits the small model's context
            if results:
                break
        except Exception as e:  # network errors, rate limits
            error = e
        time.sleep(2 * (attempt + 1))
    if error and not results:
        return f"Search failed: {error}"
    if not results:
        return "No results found."
    return "\n\n".join(f"- {r['title']}\n  {r['href']}\n  {r['body']}" for r in results)


@tool
def wikipedia_summary(topic: str) -> str:
    """Get a short factual summary of a topic from Wikipedia. Input: the topic name, e.g. 'Large language model'."""
    headers = {"User-Agent": "student-research-agent/1.0"}
    try:
        # 1) find the closest page title (handles typos / different capitalisation)
        search = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "opensearch", "search": topic, "limit": 1, "format": "json"},
            timeout=15, headers=headers,
        ).json()
        title = search[1][0] if search[1] else topic
        # 2) fetch that page's summary
        url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + title.replace(" ", "_")
        r = requests.get(url, timeout=15, headers=headers)
    except (requests.RequestException, ValueError, IndexError) as e:
        return f"Wikipedia request failed: {e}"
    if r.status_code != 200:
        return f"No Wikipedia page found for '{topic}'."
    data = r.json()
    return f"{data.get('title')}: {data.get('extract')}\nSource: {data.get('content_urls', {}).get('desktop', {}).get('page', '')}"


# --- Safe calculator: evaluates math without using eval() on untrusted text ---
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("Only numbers and + - * / ** % ( ) are allowed")


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression written with numbers and + - * / ** % ( ).
    Convert percentages yourself: 'X% of Y' becomes 'X / 100 * Y'."""
    # Accept common ways people (and LLMs) write math: ^ for power, × ÷, pi, commas in numbers
    expression = (expression.replace("^", "**").replace("×", "*").replace("÷", "/")
                  .replace("π", "pi"))
    expression = re.sub(r"(?<=\d),(?=\d{3})", "", expression)
    # "15% of 2400" -> "(15/100)*2400"
    expression = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\s*", r"(\1/100)*", expression, flags=re.IGNORECASE)
    expression = re.sub(r"\bpi\b", str(math.pi), expression, flags=re.IGNORECASE)
    try:
        result = _eval(ast.parse(expression, mode="eval").body)
        return str(round(result, 6))
    except Exception as e:
        return f"Error: {e}"


@tool
def current_date() -> str:
    """Return today's date. Use when the question involves 'latest', 'this year' or ages/durations."""
    return datetime.now().strftime("%Y-%m-%d (%A)")


ALL_TOOLS = [web_search, wikipedia_summary, calculator, current_date]
