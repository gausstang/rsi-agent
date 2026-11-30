"""Block-boundary training (MOP section 7). Both functions follow the two implementation rules of section 7:
explicit train mode (otherwise gradient checkpointing is silently off) and strict determinism (warn_only=False;
CUBLAS_WORKSPACE_CONFIG must be set before CUDA starts, which run_loop.py does at import).
Samples are tokenised prompt and completion SEPARATELY and concatenated, mirroring generation; loss on completion only."""
import contextlib
import math
import gc
import hashlib
import os
import random
import time

ADAPTER_FILE = "adapter_model.safetensors"


def adapter_hash(path):
    h = hashlib.sha256()
    with open(os.path.join(path, ADAPTER_FILE), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ends(xs, frac=0.1):
    """Mean of the first and of the last ceil(frac * n) values (at least one each). A single batch is too noisy to
    compare: batches are shuffled and differ in difficulty (pilot: first-vs-last single batches went up and down)."""
    if not xs:
        return None, None
    k = max(1, math.ceil(len(xs) * frac))
    return round(sum(xs[:k]) / k, 4), round(sum(xs[-k:]) / k, 4)


def _strict():
    import torch
    torch.use_deterministic_algorithms(True, warn_only=False)


def _load(model_path, init_adapter, r, alpha, seed):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(seed); random.seed(seed)
    tok = AutoTokenizer.from_pretrained(model_path)
    try:
        base = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    if init_adapter:
        model = PeftModel.from_pretrained(base, init_adapter, is_trainable=True)
    else:
        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(base, cfg)
    model.train()  # MOP section 7, rule 1
    return tok, model


def _free(*objs):
    import torch
    for o in objs:
        del o
    gc.collect(); torch.cuda.empty_cache()


def _encode(tok, prompt, completion, max_len):
    p = tok(prompt, add_special_tokens=False).input_ids
    c = tok(completion, add_special_tokens=False).input_ids
    if len(p) + len(c) > max_len or not c:
        return None
    return p, c


def _attn_ctx(math_sdpa):
    if not math_sdpa:
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel(SDPBackend.MATH)


def lora_sft(model_path, init_adapter, samples, out_dir, lr=1e-4, epochs=1, max_len=16384, tokens_per_batch=16384,
             seed=0, r=16, alpha=32, end_token="<|im_end|>", log=print):
    """samples: [{"prompt", "completion"}]. Continues init_adapter if given, else starts a fresh LoRA."""
    import torch
    _strict()
    t0 = time.time()
    tok, model = _load(model_path, init_adapter, r, alpha, seed)
    enc = [e for e in (_encode(tok, s["prompt"], s["completion"] + end_token, max_len) for s in samples) if e]
    rng = random.Random(seed); rng.shuffle(enc)
    batches, cur, cur_max = [], [], 0
    for e in sorted(enc, key=lambda x: len(x[0]) + len(x[1])):  # length-grouped micro-batches, fixed order
        L = len(e[0]) + len(e[1])
        if cur and max(cur_max, L) * (len(cur) + 1) > tokens_per_batch:
            batches.append(cur); cur, cur_max = [], 0
        cur.append(e); cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    losses, n_tok, math_sdpa = [], 0, False
    for ep in range(epochs):
        for b in batches:
            L = max(len(p) + len(c) for p, c in b)
            ids = torch.full((len(b), L), pad, dtype=torch.long); lab = torch.full((len(b), L), -100, dtype=torch.long)
            att = torch.zeros((len(b), L), dtype=torch.long)
            for i, (p, c) in enumerate(b):
                seq = p + c
                ids[i, :len(seq)] = torch.tensor(seq); att[i, :len(seq)] = 1
                lab[i, len(p):len(seq)] = torch.tensor(c)
                n_tok += len(c)
            ids, lab, att = ids.cuda(), lab.cuda(), att.cuda()
            try:
                with _attn_ctx(math_sdpa):
                    loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
                    loss.backward()
            except RuntimeError as e:
                if "deterministic" not in str(e) or math_sdpa:
                    raise
                log(f"SFT: {str(e)[:120]} -> switching to the deterministic math attention backend")
                math_sdpa = True; opt.zero_grad()
                with _attn_ctx(True):
                    loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
                    loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad(); losses.append(loss.item())
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    stats = {"samples": len(enc), "skipped_too_long": len(samples) - len(enc), "batches": len(batches),
             "completion_tokens": n_tok, "loss_first": _ends(losses)[0], "loss_last": _ends(losses)[1],
             "loss_avg_over": "first and last 10% of batches", "math_sdpa": math_sdpa,
             "time_s": round(time.time() - t0, 1), "hash": adapter_hash(out_dir)}
    _free(model, opt)
    return stats


def _logp(model, ids_p, ids_c, math_sdpa):
    import torch
    seq = torch.tensor([ids_p + ids_c]).cuda()
    n = len(ids_c)
    with _attn_ctx(math_sdpa):
        try:
            logits = model(input_ids=seq, logits_to_keep=n + 1).logits[:, :-1].float()
        except TypeError:
            logits = model(input_ids=seq).logits[:, -(n + 1):-1].float()
    tgt = seq[:, -n:]
    return torch.log_softmax(logits, -1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum()


def lora_dpo(model_path, init_adapter, pairs, out_dir, beta=0.1, lr=5e-6, epochs=1, max_len=14336, seed=0, r=16,
             alpha=32, end_token="<|im_end|>", log=print):
    """pairs: [{"prompt", "chosen", "rejected"}]. Reference policy = the proposer at block start (init_adapter or base):
    its log-probs are computed once before training, so only one model is held in memory."""
    import torch
    import torch.nn.functional as F
    _strict()
    t0 = time.time()
    tok, model = _load(model_path, init_adapter, r, alpha, seed)
    enc = []
    for pr in pairs:
        a = _encode(tok, pr["prompt"], pr["chosen"] + end_token, max_len)
        b = _encode(tok, pr["prompt"], pr["rejected"] + end_token, max_len)
        if a and b:
            enc.append((a[0], a[1], b[1]))
    math_sdpa = False
    ref = []
    with torch.no_grad():
        for p, c, rj in enc:
            ref.append((_logp(model, p, c, math_sdpa).item(), _logp(model, p, rj, math_sdpa).item()))
    order = list(range(len(enc))); random.Random(seed).shuffle(order)
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=lr)
    losses, margins = [], []
    for ep in range(epochs):
        for i in order:
            p, c, rj = enc[i]
            try:
                pc, prj = _logp(model, p, c, math_sdpa), _logp(model, p, rj, math_sdpa)
                margin = beta * ((pc - ref[i][0]) - (prj - ref[i][1]))
                loss = -F.logsigmoid(margin); loss.backward()
            except RuntimeError as e:
                if "deterministic" not in str(e) or math_sdpa:
                    raise
                log(f"DPO: {str(e)[:120]} -> switching to the deterministic math attention backend")
                math_sdpa = True; opt.zero_grad()
                pc, prj = _logp(model, p, c, True), _logp(model, p, rj, True)
                margin = beta * ((pc - ref[i][0]) - (prj - ref[i][1]))
                loss = -F.logsigmoid(margin); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad()
            losses.append(loss.item()); margins.append(margin.item())
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    stats = {"pairs": len(enc), "skipped_too_long": len(pairs) - len(enc),
             "loss_first": _ends(losses)[0], "loss_last": _ends(losses)[1], "loss_avg_over": "first and last 10% of pairs",
             "mean_margin_last10": round(sum(margins[-10:]) / max(1, len(margins[-10:])), 4) if margins else None,
             "math_sdpa": math_sdpa, "time_s": round(time.time() - t0, 1), "hash": adapter_hash(out_dir)}
    _free(model, opt)
    return stats
