"""LoRA training loop for gain-wave candidates (async, offline).

Training is candidate *production*: the 60 s ForgeBench clock starts
when a finished adapter/spec is handed to the loop. Protocol follows
Crucible lessons: low lr, unmerged adapter saved per epoch, dose order
and alpha predeclared by the caller (see docs/P0.md gain wave).
Mid-epoch checkpoints (save_every=N, resume=True) keep a long run
resumable without changing the dose.
"""
import json
import os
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


def _should_save(step, save_every):
    return bool(save_every and step % save_every == 0)


def _window_starts(total, eff_batch, start=0):
    return range(start, total, eff_batch)


def _bucket_order(order, encoded):
    """Sort a shuffled order by sequence length to cut padding."""
    return sorted(order, key=lambda i: len(encoded[i][0]))


def _checkpoint_file(out_dir):
    return Path(out_dir) / "checkpoint.pt"


def _to_cpu(value):
    import torch
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: _to_cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_to_cpu(v) for v in value)
    return value


def _save_checkpoint(path, payload):
    import torch
    payload = dict(payload)
    payload["lora"] = _to_cpu(payload["lora"])
    payload["optimizer"] = _to_cpu(payload["optimizer"])
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    if hasattr(os, "O_DIRECTORY"):
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


def _load_checkpoint(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def make_batch(encoded_slice, pad_id, device=None):
    import torch
    maxlen = max(len(x[0]) for x in encoded_slice)
    input_ids = torch.full((len(encoded_slice), maxlen), pad_id, dtype=torch.long)
    labels = torch.full((len(encoded_slice), maxlen), -100, dtype=torch.long)
    attn = torch.zeros((len(encoded_slice), maxlen), dtype=torch.long)
    for i, (ids, lab) in enumerate(encoded_slice):
        input_ids[i, :len(ids)] = torch.tensor(ids)
        labels[i, :len(lab)] = torch.tensor(lab)
        attn[i, :len(ids)] = 1
    batch = {"input_ids": input_ids, "labels": labels, "attention_mask": attn}
    if device is not None and str(device) != "cpu":
        batch = {k: v.to(device) for k, v in batch.items()}
    return batch


def train_lora(model_path, examples_path, out_dir, *, epochs=2, lr=1e-4,
               batch_size=8, max_len=384, limit=300, seed=42, log_every=10,
               grad_accum=1, dtype_name="fp32", gradient_checkpointing=False,
               threads=0, attn_implementation="sdpa", device="cpu",
               save_every=0, resume=False, bucket_by_length=False,
               max_steps=0, merge_model=True):
    import torch
    from peft import (LoraConfig, get_peft_model, get_peft_model_state_dict,
                      set_peft_model_state_dict)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    examples = load_examples(examples_path)[:limit] if limit else load_examples(examples_path)
    encoded, skipped = encode_all(tokenizer, examples, max_len=max_len)
    if device == "dml":
        import torch_directml
        device = torch_directml.device()
    elif isinstance(device, str):
        device = torch.device(device)
    if threads and str(device) == "cpu":
        torch.set_num_threads(threads)
    dml_lane = getattr(device, "type", "") == "privateuseone"
    dtypes = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    torch_dtype = dtypes[dtype_name]
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch_dtype, attn_implementation=attn_implementation)
    cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    if gradient_checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
    model.to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = random.Random(seed)
    eff_batch = batch_size * grad_accum
    total_steps = epochs * ((len(encoded) + eff_batch - 1) // eff_batch)
    checkpoint_path = _checkpoint_file(out_dir)
    resume_state = None
    if resume and checkpoint_path.exists():
        resume_state = _load_checkpoint(checkpoint_path)
        set_peft_model_state_dict(model, resume_state["lora"])
        opt.load_state_dict(resume_state["optimizer"])
        if "rng_state" in resume_state:
            rng.setstate(resume_state["rng_state"])
        print(f"resumed {checkpoint_path} at step {resume_state['step']}", flush=True)
    step = int(resume_state["step"]) if resume_state else 0
    losses = list(resume_state["losses"]) if resume_state else []
    resume_epoch = int(resume_state["epoch"]) if resume_state else -1
    resume_offset = int(resume_state["offset"]) if resume_state else 0
    stopped = False
    for epoch in range(max(resume_epoch, 0), epochs):
        if max_steps and step >= max_steps:
            stopped = True
            break
        if resume_state is not None and epoch == resume_epoch:
            order = list(resume_state["order"])
            start_at = resume_offset
        else:
            order = list(range(len(encoded)))
            rng.shuffle(order)
            if bucket_by_length:
                order = _bucket_order(order, encoded)
            start_at = 0
        shuffled = [encoded[i] for i in order]
        for start in _window_starts(len(shuffled), eff_batch, start_at):
            window = shuffled[start:start + eff_batch]
            micros = [window[i:i + batch_size] for i in range(0, len(window), batch_size)]
            running = 0.0
            for micro in micros:
                batch = make_batch(micro, tokenizer.pad_token_id, device)
                if dml_lane:
                    # DirectML gather/scatter is broken, so build the 4D mask here,
                    # take logits, and reduce the shifted loss on the CPU.
                    seq = batch["input_ids"].shape[1]
                    min_dtype = torch.finfo(torch_dtype).min
                    causal = torch.triu(
                        torch.full((seq, seq), min_dtype, dtype=torch_dtype), diagonal=1)
                    batch["attention_mask"] = causal[None, None].expand(
                        batch["input_ids"].shape[0], 1, seq, seq).to(device)
                    out = model(input_ids=batch["input_ids"],
                                attention_mask=batch["attention_mask"], labels=None)
                    logits = out.logits[..., :-1, :]
                    shift_labels = batch["labels"][..., 1:].cpu()
                    log_probs = torch.log_softmax(logits, dim=-1).cpu()
                    nll = -log_probs.gather(
                        -1, shift_labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                    loss = nll[shift_labels != -100].mean()
                else:
                    # Right padding: the causal mask hides future pads and pad labels are -100.
                    batch.pop("attention_mask", None)
                    out = model(**batch)
                    loss = out.loss
                (loss / len(micros)).backward()
                running += float(loss.detach()) / len(micros)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(running)
            step += 1
            if _should_save(step, save_every):
                _save_checkpoint(checkpoint_path, {
                    "schema": 1, "step": step, "epoch": epoch,
                    "offset": start + eff_batch, "order": order,
                    "losses": losses, "rng_state": rng.getstate(),
                    "lora": get_peft_model_state_dict(model),
                    "optimizer": opt.state_dict(),
                })
                print(f"checkpoint {checkpoint_path} step {step}", flush=True)
            if step % log_every == 0 or step == 1:
                print(f"step {step}/{total_steps} loss {losses[-1]:.3f} "
                      f"elapsed {time.time() - started:.0f}s", flush=True)
            if max_steps and step >= max_steps:
                stopped = True
                break
        adapter_dir = out_dir / f"adapter-ep{epoch + 1}"
        if str(device) != "cpu":
            model.to("cpu")
        model.save_pretrained(adapter_dir, safe_serialization=True)
        print(f"saved {adapter_dir}", flush=True)
        if stopped:
            break
        if str(device) != "cpu" and epoch + 1 < epochs:
            model.to(device)
    merged_dir = out_dir / "merged"
    if merge_model:
        merged = model.merge_and_unload()
        merged.save_pretrained(merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_dir)
    if checkpoint_path.exists() and not stopped:
        checkpoint_path.unlink()
    summary = {"examples": len(examples), "encoded": len(encoded),
               "resumed_from_step": int(resume_state["step"]) if resume_state else 0,
               "save_every": save_every, "bucket_by_length": bucket_by_length,
               "max_steps": max_steps, "stopped_early": stopped,
               "skipped_overlong": skipped, "epochs": epochs, "lr": lr,
               "steps": step, "seconds": round(time.time() - started, 1),
               "loss_first": losses[0] if losses else None,
               "loss_last": losses[-1] if losses else None,
               "dtype": dtype_name, "grad_accum": grad_accum,
               "attn_implementation": attn_implementation, "device": str(device),
               "merged_dir": str(merged_dir) if merge_model else ""}
    (out_dir / "train-summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary