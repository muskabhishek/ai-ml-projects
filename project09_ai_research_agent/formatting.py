"""
Clean up the LLM's answer with regex so it always displays well in Streamlit:

1. LaTeX: convert \\[ ... \\] and \\( ... \\) to $$ ... $$ and $ ... $ (the style Streamlit renders).
2. Currency: escape '$100' so Streamlit doesn't treat it as the start of a formula.
3. Points: if a section is a plain paragraph, split it into bullet points (one per sentence).
"""

import re

BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
HEADING = re.compile(r"^\s*#{1,6}\s")


def fix_latex(text: str) -> str:
    # \[ ... \]  ->  $$ ... $$   (display formula, may span lines)
    text = re.sub(r"\\\[(.+?)\\\]", lambda m: f"\n$$\n{m.group(1).strip()}\n$$\n", text, flags=re.DOTALL)
    # \( ... \)  ->  $ ... $     (inline formula)
    text = re.sub(r"\\\((.+?)\\\)", lambda m: f"${m.group(1).strip()}$", text)
    # Code-fenced latex  ```latex ... ```  ->  $$ ... $$
    text = re.sub(r"```(?:latex|math|tex)\s*\n(.+?)\n```", r"\n$$\n\1\n$$\n", text, flags=re.DOTALL)
    # $$x$$ written inline -> put on its own lines so it renders as a centered block
    text = re.sub(r"(?<!\n)\$\$(.+?)\$\$", lambda m: f"\n$$\n{m.group(1).strip()}\n$$\n", text)
    return text


def to_latex(formula: str) -> str:
    """Convert plain-text math (what small models often write) into proper LaTeX.
        (1 + r/n)^(nt)  ->  \\left(1 + \\frac{r}{n}\\right)^{nt}
        1*3             ->  1 \\times 3
    Formulas that already contain LaTeX commands (a backslash) only get unicode symbols fixed."""
    # Unicode math symbols -> LaTeX commands (always safe to do)
    symbols = {"π": r"\pi ", "×": r"\times ", "÷": r"\div ", "≈": r"\approx ", "≤": r"\le ",
               "≥": r"\ge ", "√": r"\sqrt", "²": "^2", "³": "^3", "·": r"\cdot "}
    for sym, tex in symbols.items():
        formula = formula.replace(sym, tex)
    formula = formula.replace("**", "^")
    # Long decimals: pi written as 3.14159... -> \pi ; other long decimals -> 2 decimal places
    formula = re.sub(r"3\.14159\d*", r"\\pi ", formula)
    formula = re.sub(r"\d+\.\d{5,}", lambda m: f"{float(m.group()):.2f}", formula)
    # '*' is never valid LaTeX for multiplication, so always convert it
    formula = re.sub(r"\s*\*\s*", r" \\times ", formula)
    formula = re.sub(r"\s+(?=[)}^])|(?<=\\pi)\s+(?=[(\d])", "", formula)  # tidy spaces
    formula = re.sub(r" {2,}", " ", formula).strip()
    if "\\" in formula and not re.search(r"[a-z0-9)]\s*/\s*[a-z0-9(]", formula, re.IGNORECASE):
        return formula
    f = formula
    # exponent with brackets:  ^(nt) -> ^{nt}
    f = re.sub(r"\^\(([^()]+)\)", r"^{\1}", f)
    # multi-digit / multi-letter exponent:  ^12 -> ^{12}
    f = re.sub(r"\^(\w{2,})", r"^{\1}", f)
    # simple fractions:  r/n, 0.08/1, 15/100 -> \frac{..}{..}
    f = re.sub(r"(\w+(?:\.\d+)?)\s*/\s*(\w+(?:\.\d+)?)", r"\\frac{\1}{\2}", f)
    # multiplication sign
    f = re.sub(r"\s*\*\s*", r" \\times ", f)
    # tall brackets so they wrap fractions nicely
    f = re.sub(r"\(([^()]*\\frac[^()]*)\)", r"\\left(\1\\right)", f)
    # sqrt(x) -> \sqrt{x}
    f = re.sub(r"sqrt\(([^()]+)\)", r"\\sqrt{\1}", f)
    return f


def escape_currency(line: str) -> str:
    """A line with a single '$' before a number is money, not math: escape it."""
    if line.count("$") == 1:
        return re.sub(r"\$(?=\d)", r"\\$", line)
    return line


def to_points(text: str) -> str:
    """Turn plain paragraphs into bullet points. Headings, bullets and formulas are kept as-is."""
    out, in_formula = [], False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped == "$$":
            in_formula = not in_formula
            out.append(line)
            continue
        if in_formula or not stripped or HEADING.match(line) or BULLET.match(line) \
                or stripped.startswith(("$$", "|", ">", "```")):
            out.append(line if in_formula else escape_currency(line))
            continue
        # Plain paragraph -> one bullet per sentence
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", stripped)
        out.extend(f"- {escape_currency(s)}" for s in sentences if s)
    return "\n".join(out)


def remove_duplicate_points(text: str) -> str:
    """Small models sometimes repeat a point. Drop bullets whose words were already said."""
    seen, out = set(), []
    for line in text.splitlines():
        if BULLET.match(line):
            key = re.sub(r"[^a-z0-9]", "", line.lower())
            if key in seen:
                continue
            seen.add(key)
        out.append(line)
    return "\n".join(out)


def format_answer(text: str) -> str:
    text = fix_latex(text)
    text = to_points(text)
    text = remove_duplicate_points(text)
    # Drop an empty "Formula" section the model was told to skip (e.g. "None", "N/A")
    text = re.sub(r"##\s*Formula\s*\n+-?\s*(?:none|n/?a|not applicable)\.?\s*(?=\n|$)", "", text,
                  flags=re.IGNORECASE)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
