"""The calculator tool must not hand user input to eval()."""
import ast
import time

import pytest

from conftest import REPO_ROOT, load_deployment

ATTACKS = [
    "__import__('os').system('echo pwned')",
    "().__class__.__bases__[0].__subclasses__()",
    "(1).__class__",
    "open('/etc/passwd').read()",
    "[x for x in range(10)]",
    "lambda: 1",
    "exec('1+1')",
    "eval('1+1')",
    "globals()",
    "1 if print('side effect') else 2",
    "{'a': 1}",
    "'a' * 10**8",
]


# ── tools.py ─────────────────────────────────────────────────────────────────
DANGEROUS_CALLS = {"eval", "exec", "compile", "__import__", "getattr"}


def test_no_eval_in_calculator_sources():
    """Neither module may contain a call to eval()/exec() anywhere."""
    for path in (REPO_ROOT / "tools.py", REPO_ROOT / "deployment" / "app.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        called = {
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert not called & DANGEROUS_CALLS, f"{path.name} calls {called & DANGEROUS_CALLS}"


def test_sqrt_of_sixteen_is_four():
    from tools import run_calculator, safe_eval

    assert safe_eval("sqrt(16)") == 4
    assert "**4**" in run_calculator("sqrt(16)")
    assert "**4**" in run_calculator("what is sqrt(16)?")


def test_fifteen_percent_of_two_hundred_is_thirty():
    from tools import run_calculator, safe_eval

    assert safe_eval("15% of 200") == 30
    assert "**30**" in run_calculator("15% of 200")
    assert "**30**" in run_calculator("what is 15% of 200?")


@pytest.mark.parametrize("expression,expected", [
    ("2+2", 4),
    ("7 * 6", 42),
    ("10 / 4", 2.5),
    ("2 ** 10", 1024),
    ("2 ^ 10", 1024),
    ("17 % 5", 2),
    ("-(3 + 4)", -7),
    ("(1 + 2) * (3 + 4)", 21),
    ("sqrt(2) * sqrt(2)", pytest.approx(2)),
])
def test_basic_arithmetic(expression, expected):
    from tools import safe_eval

    assert safe_eval(expression) == expected


def test_nested_exponent_is_rejected_quickly():
    from tools import CalculatorError, safe_eval

    started = time.perf_counter()
    with pytest.raises(CalculatorError):
        safe_eval("9**9**9")
    assert time.perf_counter() - started < 1.0


def test_oversized_exponent_and_result_are_rejected():
    from tools import CalculatorError, safe_eval

    for expression in ("2 ** 1000", "9 ** 60", "10 ** 999", "99999999 * 99999999 * 99999999"):
        with pytest.raises(CalculatorError):
            safe_eval(expression)


def test_overlong_input_is_rejected():
    from tools import MAX_EXPR_LEN, CalculatorError, safe_eval

    with pytest.raises(CalculatorError):
        safe_eval("1+" * MAX_EXPR_LEN + "1")


@pytest.mark.parametrize("expression", ATTACKS)
def test_code_execution_attempts_are_rejected(expression):
    from tools import CalculatorError, safe_eval

    with pytest.raises(CalculatorError):
        safe_eval(expression)


@pytest.mark.parametrize("expression", ["sin(1)", "log(10)", "pow(2, 3)", "pi", "e", "abs(-1)"])
def test_only_sqrt_is_allowed(expression):
    from tools import CalculatorError, safe_eval

    with pytest.raises(CalculatorError):
        safe_eval(expression)


@pytest.mark.parametrize("expression", ["1/0", "sqrt(-1)", "", "2 +", "not math at all"])
def test_bad_input_is_a_friendly_message_not_a_crash(expression):
    from tools import run_calculator

    message = run_calculator(expression)
    assert isinstance(message, str)
    assert "couldn't calculate" in message


def test_execute_tool_routes_calculator_queries():
    from tools import execute_tool

    assert "**4**" in execute_tool("calculator", "hey, what is sqrt(16)?")
    assert "**30**" in execute_tool("calculator", "what is 15% of 200?")
    assert "**4**" in execute_tool("calculator", "calculate 2 + 2")


# ── deployment/app.py ────────────────────────────────────────────────────────
@pytest.fixture
def deployment_calc():
    return load_deployment([
        "safe_eval", "CalculatorError", "detect_and_run_tool",
        "MAX_EXPR_LEN", "MAX_EXPONENT", "MAX_RESULT",
    ])


def test_deployment_calculator_is_ast_based(deployment_calc):
    safe_eval = deployment_calc["safe_eval"]
    error = deployment_calc["CalculatorError"]

    assert safe_eval("sqrt(16)") == 4
    assert safe_eval("15% of 200") == 30
    assert safe_eval("2+2") == 4

    started = time.perf_counter()
    with pytest.raises(error):
        safe_eval("9**9**9")
    assert time.perf_counter() - started < 1.0

    for expression in ATTACKS + ["2 ** 1000", "1+" * 500 + "1"]:
        with pytest.raises(error):
            safe_eval(expression)


def test_deployment_tool_dispatch_still_answers(deployment_calc):
    run = deployment_calc["detect_and_run_tool"]

    assert run("what is 2+2") == "[Calculator result: 4]"
    assert run("what is 15% of 200") == "[Calculator result: 30]"
    assert run("what is sqrt(16)") == "[Calculator result: 4]"
    assert run("tell me a story") is None
