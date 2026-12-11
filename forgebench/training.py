"""LoRA training loop for gain-wave candidates (async, offline).

Training is candidate *production*: the 60 s ForgeBench clock starts
when a finished adapter/spec is handed to the loop. Protocol follows
Crucible lessons: low lr, unmerged adapter saved per epoch, dose order
and alpha predeclared by the caller (see docs/P0.md gain wave).
"""
import json
import random
import time
from pathlib import Path

from .train_data import encode_example


def load_examples(path):
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def encode_all(tokenizer, examples, max_len=384):
    encoded = []
    skipped = 0
    for msgs in examples:
        enc = encode_example(tokenizer, msgs, max_len=max_len)
        if enc is None:
            skipped += 1
        else:
            encoded.append(enc)
    return encoded, skipped


def make_batch(encoded_slice, pad_id):
    import torch
    maxlen = max(len(x[0]) for x in encoded_slice)
    input_ids = torch.full((len(encoded_slice), maxlen), pad_id, dtype=torch.long)
    labels = torch.full((len(encoded_slice), maxlen), -100, dtype=torch.long)
    attn = torch.zeros((len(encoded_slice), maxlen), dtype=torch.long)
    for i, (ids, lab) in enumerate(encoded_slice):
        input_ids[i, :len(ids)] = torch.tensor(ids)
        labels[i, :len(lab)] = torch.tensor(lab)
        attn[i, :len(ids)] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attn}


def train_lora(model_path, examples_path, out_dir, *, epochs=2, lr=1e-4,
               batch_size=8, max_len=384, limit=300, seed=42, log_every=10,
               grad_accum=1, dtype_name="fp32", gradient_checkpointing=False,
               threads=0):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    examples = load_examples(examples_path)[:limit] if limit else load_examples(examples_path)
    encoded, skipped = encode_all(tokenizer, examples, max_len=max_len)
    if threads:
        torch.set_num_threads(threads)
    torch_dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch_dtype, attn_implementation="eager")
    cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    if gradient_checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = random.Random(seed)
    eff_batch = batch_size * grad_accum
    total_steps = epochs * ((len(encoded) + eff_batch - 1) // eff_batch)
    step = 0
    losses = []
    for epoch in range(epochs):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        shuffled = [encoded[i] for i in order]
        for start in range(0, len(shuffled), eff_batch):
            window = shuffled[start:start + eff_batch]
            micros = [window[i:i + batch_size] for i in range(0, len(window), batch_size)]
            running = 0.0
            for micro in micros:
                batch = make_batch(micro, tokenizer.pad_token_id)
                out = model(**batch)
                (out.loss / len(micros)).backward()
                running += float(out.loss.detach()) / len(micros)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(running)
            step += 1
            if step % log_every == 0 or step == 1:
                print(f"step {step}/{total_steps} loss {losses[-1]:.3f} "
                      f"elapsed {time.time() - started:.0f}s", flush=True)
        adapter_dir = out_dir / f"adapter-ep{epoch + 1}"
        model.save_pretrained(adapter_dir, safe_serialization=True)
        print(f"saved {adapter_dir}", flush=True)
    merged = model.merge_and_unload()
    merged_dir = out_dir / "merged"
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    summary = {"examples": len(examples), "encoded": len(encoded),
               "skipped_overlong": skipped, "epochs": epochs, "lr": lr,
               "steps": step, "seconds": round(time.time() - started, 1),
               "loss_first": losses[0] if losses else None,
               "loss_last": losses[-1] if losses else None,
               "dtype": dtype_name, "grad_accum": grad_accum,
               "merged_dir": str(merged_dir)}
    (out_dir / "train-summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary