"""Training-data builders for the gain wave (H2/H5).

Sources are public TRAIN splits only. GSM8K canonical solutions carry
calculator annotations <<expr=result>>; single-shot examples strip them,
CALC examples turn each annotation into a tool round. Confirmation
(test) items are never training data; decontaminate() enforces it.
"""
import re

from .runner import SYSTEM_MATH

ANNOTATION_RE = re.compile(r"<<([^>]+)>>")


def _clean(text):
    return ANNOTATION_RE.sub("", text).strip()


def parse_gsm_answer(answer_text):
    """Split a GSM8K solution into (segments, final_answer).

    segments: list of dicts {text, expr, result} where text is the prose
    before each calculator annotation ('' allowed), plus a trailing
    segment pattern handled by callers via final_text.
    """
    if "####" not in answer_text:
        raise ValueError("gsm answer missing #### marker")
    body, final = answer_text.rsplit("####", 1)
    segments = []
    pos = 0
    for match in ANNOTATION_RE.finditer(body):
        inner = match.group(1)
        if "=" in inner:
            expr, result = inner.rsplit("=", 1)
        else:
            expr, result = inner, ""
        segments.append({"text": _clean(body[pos:match.start()]),
                         "expr": expr.strip(), "result": result.strip()})
        pos = match.end()
    tail = _clean(body[pos:])
    return segments, tail, final.strip().replace(",", "")


def build_single(item):
    """Chat messages: steps with annotations stripped, then FINAL line."""
    segments, tail, final = parse_gsm_answer(item["raw_answer"])
    prose = " ".join(s["text"] for s in segments if s["text"])
    if tail:
        prose = (prose + " " + tail).strip()
    assistant = prose + "\nFINAL: " + final
    return [{"role": "system", "content": SYSTEM_MATH},
            {"role": "user", "content": item["prompt"]},
            {"role": "assistant", "content": assistant}]


def build_calc(item, max_calc=4):
    """Chat messages with CALC tool rounds from the canonical annotations."""
    segments, tail, final = parse_gsm_answer(item["raw_answer"])
    if not segments:
        return build_single(item)
    messages = [{"role": "system", "content": SYSTEM_MATH +
                 " You may ask for a calculation with a line 'CALC: <expr>' "
                 "and you will receive 'CALC_RESULT: <value>'."},
                {"role": "user", "content": item["prompt"]}]
    for seg in segments[:max_calc]:
        say = (seg["text"] + "\n" if seg["text"] else "") + "CALC: " + seg["expr"]
        messages.append({"role": "assistant", "content": say.strip()})
        messages.append({"role": "user", "content": "CALC_RESULT: " + seg["result"]})
    rest = " ".join(s["text"] for s in segments[max_calc:] if s["text"])
    ending = (rest + " " + tail).strip() if rest or tail else "Done."
    messages.append({"role": "assistant", "content": ending + "\nFINAL: " + final})
    return messages


def normalize_prompt(text):
    return re.sub(r"[^a-z0-9 ]", "", (text or "").lower()).strip()


def decontaminate(train_items, test_items):
    """Exact normalized-prompt overlap between train and confirmation sets."""
    test_prompts = {normalize_prompt(i.get("prompt", "")) for i in test_items}
    hits = [i.get("id", "?") for i in train_items
            if normalize_prompt(i.get("prompt", "")) in test_prompts]
    return {"overlap": len(hits), "overlap_ids": hits[:20], "clean": not hits}

def encode_example(tokenizer, messages, max_len=512):
    """Tokenize chat messages completion-only (rendered-string path, stable
    across transformers versions). Returns (ids, labels) or None."""
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(messages, tokenize=False)
    prompt_ids = tokenizer(prompt_text)["input_ids"]
    full_ids = tokenizer(full_text)["input_ids"]
    if len(full_ids) > max_len or len(full_ids) <= len(prompt_ids):
        return None
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return full_ids, labels
