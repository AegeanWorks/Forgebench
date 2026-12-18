"""Grading: trace-required reasoning answers + executed code tests."""
import ast
import re
import subprocess
import sys
import tempfile
from pathlib import Path

FINAL_RE = re.compile(r"FINAL\s*:\s*(-?[0-9][0-9,\.]*|[A-D])", re.IGNORECASE)
CALC_RE = re.compile(r"CALC\s*:\s*([0-9+\-*/(). ]+)")
FENCE = chr(96) * 3


def extract_final(text):
    hits = FINAL_RE.findall(text or "")
    return hits[-1].replace(",", "") if hits else None


def has_trace(text):
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return len(lines) >= 2


def last_number(text):
    hits = re.findall(r"-?[0-9][0-9,]*\.?[0-9]*", text or "")
    return hits[-1].replace(",", "") if hits else None


def grade_reasoning(item, text):
    """Pass iff a trace exists and the answer matches.

    Answer source: FINAL marker if present, else the last number in the
    reply (Anvil number-check semantics). Real instruct models routinely
    ignore the marker while reasoning correctly (measured 2026-12-11:
    correct 72/10/42 with no marker), so marker-only grading would score
    format, not reasoning.
    """
    if not has_trace(text):
        return False
    got = extract_final(text) or last_number(text)
    want = str(item.get("answer", "")).replace(",", "")
    if got is None or want == "":
        return False
    try:
        return abs(float(got) - float(want)) < 1e-9
    except ValueError:
        return got.strip().upper() == want.strip().upper()


def safe_calc(expr):
    """Evaluate an arithmetic expression with a strict AST whitelist."""
    tree = ast.parse(expr, mode="eval")
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
               ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd)

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp):
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            raise ValueError("op")
        if isinstance(node, ast.UnaryOp):
            val = ev(node.operand)
            return -val if isinstance(node.op, ast.USub) else val
        raise ValueError("node")

    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError("disallowed: " + type(node).__name__)
    return ev(tree)


def extract_code(text):
    match = re.search(FENCE + "python(.*?) "[:-1] + FENCE,
                      text or "", re.DOTALL)
    if match:
        return match.group(1).strip()
    match = re.search(FENCE + r"(.*?)" + FENCE, text or "", re.DOTALL)
    return match.group(1).strip() if match else (text or "").strip()


def _humaneval_tests(item, tests):
    if item.get("family") != "humaneval" or "def check(" not in tests:
        return tests
    if re.search(r"^check\(", tests, re.M):
        return tests
    entry = str(item.get("entry_point") or "")
    if not entry:
        match = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", item.get("prompt", ""))
        entry = match.group(1) if match else ""
    if not entry:
        return tests
    return tests.rstrip() + "\n\ncheck(" + entry + ")\n"


def grade_code(item, text, timeout_s=5):
    """Execute the model's code plus the item tests in a timed subprocess."""
    code = extract_code(text)
    if not code:
        return False, "empty code"
    tests = _humaneval_tests(item, "\n".join(item.get("tests", [])))
    program = (code + "\n" + tests
               + "\nprint('FORGEBENCH_PASS')\n")
    try:
        with tempfile.TemporaryDirectory(prefix="forgebench-") as td:
            script = Path(td) / "candidate.py"
            script.write_text(program, encoding="utf-8")
            proc = subprocess.run([sys.executable, str(script)],
                                  timeout=timeout_s, capture_output=True,
                                  encoding="utf-8")
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except (OSError, ValueError) as exc:
        return False, "sandbox error: " + str(exc)
    if proc.returncode == 0 and "FORGEBENCH_PASS" in (proc.stdout or ""):
        return True, ""
    tail = ((proc.stderr or "") + (proc.stdout or "")).strip().splitlines()
    return False, " | ".join(tail[-3:])