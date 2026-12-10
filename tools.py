import ast
import re
import math
import datetime

from duckduckgo_search import DDGS


TOOL_DEFINITIONS = [
    {
        "name": "calculator",
        "description": "Evaluate a math expression. Use for arithmetic, unit conversions, percentages.",
        "trigger_patterns": [
            r"\b(calculate|compute|what is|how much|solve)\b.*[\d+\-*/^%]",
            r"\d+\s*[+\-*/^%]\s*\d+",
            r"\b(sqrt|sin|cos|tan|log|pow)\b",
            r"\d+\s*(?:%|percent)\s+of\s+\d+",
            r"\b(convert|conversion)\b.*\b(to|into)\b",
        ],
    },
    {
        "name": "datetime",
        "description": "Get current date, time, timezone info, or date calculations.",
        "trigger_patterns": [
            r"\b(what|current|today).*(time|date|day|month|year)\b",
            r"\b(how many days|days until|days since|days between)\b",
            r"\b(what day|which day)\b",
        ],
    },
    {
        "name": "web_search",
        "description": "Search the web for current information, news, facts.",
        "trigger_patterns": [
            r"\b(search|look up|find|google|latest|current|recent|news|today)\b",
            r"\b(what happened|who won|score|weather|price|stock)\b",
        ],
    },
]


def detect_tool(user_message: str) -> str | None:
    lower = user_message.lower()
    for tool in TOOL_DEFINITIONS:
        for pattern in tool["trigger_patterns"]:
            if re.search(pattern, lower):
                return tool["name"]
    return None


class CalculatorError(ValueError):
    """The input is not a safe, simple arithmetic expression."""


# Hard limits: a chat calculator never needs more than this, and they keep a
# hostile expression from burning CPU or memory.
MAX_EXPR_LEN = 200
MAX_EXPONENT = 64
MAX_RESULT = 1e15

_ALLOWED_FUNCTIONS = {"sqrt": math.sqrt}
_ALLOWED_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}

_PREAMBLE = re.compile(
    r"^\s*(?:hey|hi|ok|okay|so)?[\s,]*(?:can you|could you|please)?\s*"
    r"(?:calculate|compute|evaluate|solve|what(?:\'s| is| are)|how much is)?\s*[:,]?\s*",
    re.IGNORECASE,
)
_PERCENT_OF = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\b", re.IGNORECASE)
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")


def _normalize(expression: str) -> str:
    text = expression.strip()
    text = _PREAMBLE.sub("", text, count=1)
    text = text.strip().rstrip("?=.! ").strip()
    text = _THOUSANDS.sub("", text)
    text = _PERCENT_OF.sub(r"(\1/100)*", text)
    return text.replace("^", "**")


def _check_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalculatorError("only numbers are allowed")
    if isinstance(value, float) and not math.isfinite(value):
        raise CalculatorError("the result is not a finite number")
    if abs(value) > MAX_RESULT:
        raise CalculatorError("the result is too large")
    return value


def _eval_node(node):
    if isinstance(node, ast.Constant):
        return _check_number(node.value)

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _eval_node(node.operand)
        return _check_number(operand if isinstance(node.op, ast.UAdd) else -operand)

    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise CalculatorError(f"exponents above {MAX_EXPONENT} are not allowed")
        try:
            value = _ALLOWED_BINOPS[type(node.op)](left, right)
        except ZeroDivisionError:
            raise CalculatorError("division by zero") from None
        except (OverflowError, ValueError):
            raise CalculatorError("the result is too large") from None
        return _check_number(value)

    if isinstance(node, ast.Call):
        name = node.func.id if isinstance(node.func, ast.Name) else None
        if name not in _ALLOWED_FUNCTIONS or node.keywords or len(node.args) != 1:
            raise CalculatorError("the only supported function is sqrt()")
        try:
            value = _ALLOWED_FUNCTIONS[name](_eval_node(node.args[0]))
        except ValueError:
            raise CalculatorError(f"{name}() is undefined for that input") from None
        return _check_number(value)

    raise CalculatorError("only numbers, + - * / // % ** and sqrt() are allowed")


def safe_eval(expression: str):
    """Evaluate simple arithmetic without eval().

    Only number literals, the basic operators and sqrt() are accepted; input
    length, exponent size and result size are capped.
    """
    if len(expression) > MAX_EXPR_LEN:
        raise CalculatorError(f"expressions are limited to {MAX_EXPR_LEN} characters")
    normalized = _normalize(expression)
    if not normalized:
        raise CalculatorError("there is no expression to evaluate")
    try:
        tree = ast.parse(normalized, mode="eval")
    except (SyntaxError, ValueError, MemoryError):
        raise CalculatorError("that isn't a math expression I can read") from None
    return _eval_node(tree.body)


def _format_number(value) -> str:
    if isinstance(value, int):
        return str(value)
    rounded = round(value, 10)
    return str(int(rounded)) if rounded.is_integer() else repr(rounded)


def run_calculator(expression: str) -> str:
    try:
        result = safe_eval(expression)
    except CalculatorError as exc:
        return (
            f"I couldn't calculate that — {exc}. "
            "Could you rephrase the math expression?"
        )
    return f"The result is: **{_format_number(result)}**"


def run_datetime(query: str) -> str:
    now = datetime.datetime.now()
    lower = query.lower()

    if "time" in lower:
        return f"It's currently **{now.strftime('%I:%M %p')}** on **{now.strftime('%A, %B %d, %Y')}**."
    if "date" in lower or "today" in lower:
        return f"Today is **{now.strftime('%A, %B %d, %Y')}**."
    if "day" in lower and ("week" in lower or "what" in lower):
        return f"Today is **{now.strftime('%A')}**."
    if "year" in lower:
        return f"The current year is **{now.year}**."
    if "month" in lower:
        return f"The current month is **{now.strftime('%B')}**."

    return f"The current date and time is **{now.strftime('%A, %B %d, %Y at %I:%M %p')}**."


def run_web_search(query: str) -> str:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.news(query, max_results=5))
            if results:
                lines = []
                for r in results:
                    lines.append(f"- **{r['title']}** ({r.get('date', 'recent')})\n  {r.get('body', '')}\n  Source: {r.get('source', 'unknown')}")
                return "Here's the latest I found:\n\n" + "\n".join(lines)

            results = list(ddgs.text(query, max_results=5))
            if results:
                lines = []
                for r in results:
                    lines.append(f"- **{r['title']}**\n  {r.get('body', '')}")
                return "Here's what I found:\n\n" + "\n".join(lines)

        return (
            "I searched but couldn't find a quick answer for that. "
            "Could you try rephrasing your question?"
        )
    except Exception:
        return (
            "I tried to search the web but ran into a connection issue. "
            "Let me answer from what I know instead."
        )


def execute_tool(tool_name: str, user_message: str) -> str | None:
    if tool_name == "calculator":
        return run_calculator(user_message)
    elif tool_name == "datetime":
        return run_datetime(user_message)
    elif tool_name == "web_search":
        clean_query = re.sub(
            r"\b(search|look up|find|google|can you|please|for me)\b", "",
            user_message, flags=re.IGNORECASE,
        ).strip()
        return run_web_search(clean_query)
    return None
