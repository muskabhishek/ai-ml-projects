"""Run with:  pytest -v"""

from formatting import format_answer, to_latex


def test_plain_math_to_latex():
    assert to_latex("A = P(1 + r/n)^(nt)") == r"A = P\left(1 + \frac{r}{n}\right)^{nt}"
    assert to_latex("A = 10000(1.08)^3") == "A = 10000(1.08)^3"
    assert to_latex("x = 15/100 * 2400") == r"x = \frac{15}{100} \times 2400"
    assert to_latex(r"E = \frac{1}{2}mv^2") == r"E = \frac{1}{2}mv^2"  # already LaTeX


def test_unicode_symbols_to_latex():
    assert to_latex("A = πr²") == r"A = \pi r^2"
    assert to_latex("A = π(7)^2 = 49π") == r"A = \pi(7)^2 = 49\pi"
    assert to_latex("x = 2 × 3") == r"x = 2 \times 3"


def test_long_decimals_cleaned():
    assert to_latex("A = 3.141592653589793 * 7^2 = 153.93804") == r"A = \pi \times 7^2 = 153.94"


def test_display_latex_converted():
    out = format_answer(r"Area: \[ A = \pi r^2 \]")
    assert "$$\nA = \\pi r^2\n$$" in out


def test_inline_latex_converted():
    out = format_answer(r"- Energy is \(E = mc^2\)")
    assert "$E = mc^2$" in out


def test_paragraph_becomes_points():
    out = format_answer("## Answer\nLangGraph is a framework. It builds agents as graphs.")
    assert "- LangGraph is a framework." in out
    assert "- It builds agents as graphs." in out


def test_existing_points_and_formula_untouched():
    text = "## Answer\n- one\n- two\n\n## Formula\n$$\nx = \\frac{15}{100} \\times 2400\n$$"
    out = format_answer(text)
    assert "- one\n- two" in out
    assert "$$\nx = \\frac{15}{100} \\times 2400\n$$" in out


def test_duplicate_points_removed():
    out = format_answer("- Area is 153.94 cm.\n- Diameter is 14 cm.\n- Area is 153.94 cm")
    assert out.count("Area is 153.94") == 1
    assert "Diameter" in out


def test_currency_escaped():
    assert r"\$500" in format_answer("- The price is $500 per month")


def test_empty_formula_section_removed():
    out = format_answer("## Answer\n- point\n\n## Formula\nNone\n\n## Sources\n- link")
    assert "Formula" not in out
