"""Public slice loading, pinning, audits, and fetching (stdlib only)."""
import hashlib
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

ROWS_URL = "https://datasets-server.huggingface.co/rows"
DATASETS = {
    "gsm8k": {"dataset": "openai/gsm8k", "config": "main"},
    "mbpp": {"dataset": "google-research-datasets/mbpp", "config": "full"},
    "humaneval": {"dataset": "openai/openai_humaneval", "config": "openai_humaneval"},
}


def load_items(path):
    items = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def slice_hash(items):
    canon = json.dumps(items, sort_keys=True).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()[:16]


def distinctness(items):
    """Prompt-distinctness audit (Anvil repeat guard)."""
    prompts = [i.get("prompt", "") for i in items]
    unique_prompts = len(set(prompts))
    return {"n": len(items), "unique_prompts": unique_prompts,
            "repeat_fraction": round(1.0 - unique_prompts / max(1, len(prompts)), 4)}


def headroom_audit(items, outcomes):
    """Per-family baseline pass rates; ~0%/~100% blocks are diagnostic."""
    fams = {}
    for item in items:
        fam = item.get("family", "?")
        got = outcomes.get(item["id"])
        if got is None:
            continue
        slot = fams.setdefault(fam, [0, 0])
        slot[1] += 1
        slot[0] += 1 if got else 0
    return {fam: {"passed": p, "n": n, "rate": round(p / n, 4) if n else 0.0,
                  "diagnostic_only": bool(n and (p / n <= 0.05 or p / n >= 0.95))}
            for fam, (p, n) in sorted(fams.items())}


def _rows_url(dataset, config, split, offset, length):
    qs = urllib.parse.urlencode({"dataset": dataset, "config": config,
                                 "split": split, "offset": offset, "length": length})
    return ROWS_URL + "?" + qs


def fetch_rows(dataset_key, split, count, timeout_s=30):
    """Fetch pinned public rows from the HF datasets server; fail closed."""
    if dataset_key not in DATASETS:
        raise ValueError("unknown dataset: " + dataset_key
                         + " (known: " + ", ".join(sorted(DATASETS)) + ")")
    spec = DATASETS[dataset_key]
    rows = []
    offset = 0
    while len(rows) < count:
        chunk = min(100, count - len(rows))
        url = _rows_url(spec["dataset"], spec["config"], split, offset, chunk)
        req = urllib.request.Request(url, headers={"User-Agent": "forgebench/0.1"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        batch = [row["row"] for row in payload.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
    return rows


def normalize(dataset_key, rows):
    items = []
    for idx, row in enumerate(rows):
        if dataset_key == "gsm8k":
            answer = str(row.get("answer", "")).split("####")[-1].strip()
            items.append({"id": "gsm8k-" + str(idx), "kind": "math",
                          "family": "gsm8k", "prompt": row.get("question", ""),
                          "answer": answer})
        elif dataset_key == "mbpp":
            tests = row.get("test_list") or ([row["test"]] if row.get("test") else [])
            match = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)", row.get("code", ""))
            entry = match.group(1) if match else ""
            text = row.get("text", "")
            if entry:
                text = text + "\nThe function must be named: " + entry
            items.append({"id": "mbpp-" + str(idx), "kind": "code",
                          "family": "mbpp", "prompt": text,
                          "tests": list(tests)})
        elif dataset_key == "humaneval":
            test_code = row.get("test") or ""
            entry = str(row.get("entry_point") or "")
            if not entry:
                match = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", row.get("prompt", ""))
                entry = match.group(1) if match else ""
            if entry and test_code and not re.search(r"^check\(", test_code, re.M):
                test_code = test_code.rstrip() + "\n\ncheck(" + entry + ")\n"
            items.append({"id": str(row.get("task_id") or ("humaneval-" + str(idx))), "kind": "code",
                          "family": "humaneval", "prompt": row.get("prompt", ""),
                          "entry_point": entry,
                          "tests": [test_code] if test_code else []})
    return items


def fetch_slice(dataset_key, split, count, out_path, timeout_s=30):
    rows = fetch_rows(dataset_key, split, count, timeout_s=timeout_s)
    items = normalize(dataset_key, rows)
    if not items:
        raise ValueError("fetch returned no items for " + dataset_key + "/" + split)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, sort_keys=True) + "\n")
    manifest = {"dataset": dataset_key, "split": split, "n": len(items),
                "slice_hash": slice_hash(items), "path": str(out),
                "audit": distinctness(items)}
    manifest_path = out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True),
                             encoding="utf-8")
    return manifest
