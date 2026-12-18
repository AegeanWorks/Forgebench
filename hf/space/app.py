"""ForgeBench Stacked Solver Space: Qwen2.5-Coder-1.5B + Entropy-Tree + Amnesiac Repair.

Calls the Hugging Face Inference Providers router (OpenAI-compatible) so the
Space needs no GPU of its own. Requires an HF_TOKEN space secret with
Inference Providers permission.
"""
import json
import os
import urllib.request

import gradio as gr

from forgebench.backend import BackendError
from forgebench.grade import grade_code
from forgebench.search import build_amnesiac_messages, entropy_tree_ask

SYSTEM = (
    "Write the Python solution. Reply with a short plan, then "
    "the code in one python fenced block, nothing after it."
)
BASE_URL = os.getenv("FORGEBENCH_BASE_URL", "https://router.huggingface.co/v1")
MODEL_ID = os.getenv("FORGEBENCH_MODEL", "Qwen/Qwen2.5-Coder-1.5B-Instruct")


class RouterBackend:
    tier = "http"
    deterministic = True

    def __init__(self, base_url, model, token):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.token = token

    def _post(self, endpoint, payload, timeout_s):
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "User-Agent": "forgebench-space/0.1"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        req = urllib.request.Request(self.base_url + endpoint, data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (OSError, ValueError) as exc:
            raise BackendError("router failed: " + str(exc)) from exc

    def chat(self, messages, max_tokens=512, timeout_s=40, item=None, temperature=0.0):
        payload = self._post("/chat/completions", {
            "model": self.model, "messages": messages,
            "temperature": temperature, "max_tokens": max_tokens,
        }, timeout_s)
        try:
            return payload["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise BackendError("unexpected chat response shape") from exc

    def chat_with_logprobs(self, messages, max_tokens=512, timeout_s=40, item=None,
                           temperature=0.0, top_logprobs=5):
        try:
            payload = self._post("/chat/completions", {
                "model": self.model, "messages": messages,
                "temperature": temperature, "max_tokens": max_tokens,
                "logprobs": True, "top_logprobs": top_logprobs,
            }, timeout_s)
            choice = payload["choices"][0]
            content = choice["message"].get("content") or ""
            return content, choice.get("logprobs") or {}
        except (BackendError, KeyError, IndexError, TypeError):
            return self.chat(messages, max_tokens=max_tokens, timeout_s=timeout_s,
                             item=item, temperature=temperature), {}

    def complete(self, prompt, max_tokens=512, timeout_s=40, item=None, temperature=0.0):
        return self.chat([{"role": "user", "content": prompt}],
                         max_tokens=max_tokens, timeout_s=timeout_s,
                         item=item, temperature=temperature)


def build_item(problem, tests):
    lines = [ln for ln in (tests or "").splitlines() if ln.strip()]
    return {"id": "space", "kind": "code", "family": "custom",
            "prompt": problem, "tests": lines}


def solve(problem, tests):
    token = os.getenv("HF_TOKEN", "")
    if not token:
        return "Set the HF_TOKEN Space secret (Inference Providers permission) to run the solver."
    item = build_item(problem, tests)
    if not problem.strip():
        return "Paste a programming problem first."
    backend = RouterBackend(BASE_URL, MODEL_ID, token)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": item["prompt"]}]
    try:
        text, branches = entropy_tree_ask(
            backend, item, messages, deadline=1e18, per_item_timeout_s=40.0,
            max_branches=4, threshold=0.8)
    except (BackendError, TimeoutError) as exc:
        return "Model call failed: " + str(exc)
    ok, err = grade_code(item, text)
    stage = "pass1" if branches == 0 else "entropy-tree"
    if not ok:
        try:
            amn_msgs = build_amnesiac_messages(item, err)
            cand = backend.chat(amn_msgs, max_tokens=512, timeout_s=40.0, item=item, temperature=0.0)
            ok2, err2 = grade_code(item, cand)
        except BackendError as exc:
            ok2, err2, cand = False, str(exc), ""
        if ok2:
            text, err, stage = cand, "", "amnesiac-repair"
        elif not err2:
            err = err or "tests failed"
    verdict = "PASS" if (ok or stage == "amnesiac-repair") else "FAIL"
    return "Stage: " + stage + " | Verdict: " + verdict + "\n\n" + text + ("\n\nLast error:\n" + err if err else "")


DEMO = '"Write a function has_close_elements(numbers, threshold) that returns True if any two numbers are closer than threshold."'
DEMO_TESTS = 'assert has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3) == True\nassert has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.05) == False'

with gr.Blocks(title="ForgeBench Stacked Solver") as demo:
    gr.Markdown(
        "# ForgeBench Stacked Solver\n"
        "`Qwen2.5-Coder-1.5B-Instruct` + **Entropy-Triggered Tree Search (4 branches) + Amnesiac Repair**.\n\n"
        "Measured on the public slices (zero training): **MBPP-200 60/200 -> 91/200 (+15.5 pp, p=9.3e-10)** "
        "and **HumanEval-164 92/164 -> 133/164 (+25.0 pp, p=9.1e-13)**, zero regressions.\n\n"
        "[GitHub](https://github.com/AegeanWorks/Forgebench) · "
        "[Benchmark card](https://github.com/AegeanWorks/Forgebench/blob/main/docs/BENCHMARK_CARD.md)"
    )
    problem = gr.Textbox(label="Problem", value=DEMO, lines=5)
    tests = gr.Textbox(label="Assert tests (one per line, optional)", value=DEMO_TESTS, lines=4)
    btn = gr.Button("Solve with stacked search")
    out = gr.Textbox(label="Result", lines=16)
    btn.click(solve, [problem, tests], [out])

if __name__ == "__main__":
    demo.launch()
