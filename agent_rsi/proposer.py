"""Proposer (Qwen3-8B, thinking on). It sees only: the editable fields, its own past proposals with kept/rejected bits,
up to 8 current failures on L_fb (no gold SQL), and an L_fb example bank (with gold SQL) to pick worked examples from.
Generation is two-phase so the thinking length is capped at L_think tokens (budget forcing)."""
import json
import os
import re

from .harness import EDITABLE, Harness

LIMITS = {"instructions": 1500, "workflow": 1500, "examples": 4, "max_tool_calls": (0, 5), "sample_values_per_col": (0, 5)}

SYSTEM = ("You improve the editable instructions (the 'harness') of a small text-to-SQL agent (Qwen3-4B) that answers "
          "questions over SQLite databases from the BIRD benchmark. Each proposal is tested on a fresh sample of questions "
          "and is kept only if it is significantly better than the current harness.")


def _clip(text, n):
    text = text or ""
    return text if len(text) <= n else text[:n] + " ..."


SLOTS = [("text", ("instructions", "workflow")), ("examples", ("examples",)),
         ("settings", ("max_tool_calls", "self_correction", "sample_values_per_col")), ("free", None)]


def build_prompt(parent, history, failures, bank, max_fields=None, example_delta=None, allowed=None, slot=None):
    cur = {k: getattr(parent, k) for k in EDITABLE if k != "examples"}
    cur["examples"] = [ex.get("id") for ex in parent.examples]
    lines = ["## Current harness (editable fields)", "```json", json.dumps(cur, ensure_ascii=False, indent=1), "```", ""]
    lines.append("## Your previous proposals in this run (most recent last)")
    if history:
        for h in history[-10:]:
            ch = f" [{h['slot'] + ' slot; ' if h.get('slot') else ''}changed: {', '.join(h['changed'])}]" if h.get("changed") else ""
            lines.append(f"- round {h['round']}{ch}: {_clip(h['rationale'], 200)} -> {'KEPT' if h['kept'] else 'rejected'}")
    else:
        lines.append("- none yet")
    lines += ["", "## Recent failures of the current harness on training questions"]
    for f in failures:
        lines += [f"- Question: {_clip(f['question'], 400)}", f"  Evidence: {_clip(f['evidence'] or '(none)', 300)}",
                  f"  Agent SQL: {_clip(f['sql'] or '(no SQL produced)', 500)}", f"  Outcome: {f['outcome']}"]
    if not failures:
        lines.append("- no failures in this sample")
    lines += ["", "## Example bank (you may choose up to 4 of these as worked examples, by id)"]
    for b in bank:
        lines += [f"- id {b['id']}: Question: {_clip(b['question'], 300)}", f"  Evidence: {_clip(b['evidence'] or '(none)', 200)}",
                  f"  SQL: {_clip(b['sql'], 400)}"]
    lines += ["", "## How to answer",
              "Return one JSON object inside a ```json code block. Include only the fields you change, chosen from:",
              f'- "instructions": string (at most {LIMITS["instructions"]} characters)',
              f'- "workflow": string (at most {LIMITS["workflow"]} characters)',
              f'- "examples": list of at most {LIMITS["examples"]} ids from the example bank (replaces the current list)',
              '- "max_tool_calls": integer 0-5', '- "self_correction": true or false', '- "sample_values_per_col": integer 0-5',
              'Also include "rationale": one sentence saying which failures the change should fix.',
              "Omitted fields stay unchanged. The database schema, the answer format and the tool definition cannot be changed.",
              "Make one focused change that you expect to fix a whole class of failures, not a single question."]
    if allowed:
        lines.append(f"- For THIS proposal ({slot} slot) change only: {', '.join(allowed)}. "
                     "Changes to any other field are discarded.")
    if max_fields:
        lines.append(f"- Change at most {max_fields} field(s) per proposal. Proposals that change more fields are discarded.")
    if example_delta is not None:
        lines.append(f'- For "examples", add or remove at most {example_delta} example(s) relative to the current list; '
                     "proposals that change more examples are discarded.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


JSON_FENCE = re.compile(r"```json\s*(.*?)```", re.S | re.I)


def parse_json(text):
    m = JSON_FENCE.findall(text or "")
    cands = list(reversed(m))
    t = text or ""
    for i in [k for k, ch in enumerate(t) if ch == "{"][::-1]:
        cands.append(t[i:])
    dec = json.JSONDecoder()
    for c in cands:
        try:
            obj, _ = dec.raw_decode(c.strip())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def changed_fields(parent, h):
    pd, hd = parent.to_dict(), h.to_dict()
    out = []
    for k in EDITABLE:
        a, b = pd[k], hd[k]
        if k == "examples":
            a, b = [e.get("id") for e in a], [e.get("id") for e in b]
        if a != b:
            out.append(k)
    return out


def to_harness(parent, obj, bank_by_id, name, max_fields=None, example_delta=None, project=True, allowed=None):
    """Validate a proposal. Returns (Harness or None, notes).
    Edit-size limits (MOP protocol option): with project=True a proposal that is too large is PROJECTED onto the
    allowed edits (deterministic, same rule for every condition) instead of being discarded:
      examples - keep only the first newly added id (or, if none is added, the first removal); no addition when full;
      fields   - keep the first max_fields changed fields in the order the proposer wrote them, revert the rest.
    With project=False such proposals are discarded (the rule used in the first comparison)."""
    if obj is None:
        return None, ["no JSON object"]
    notes, base = [], parent.to_dict()
    d = dict(base); order = []
    for k, v in obj.items():
        if k == "rationale":
            continue
        if k not in EDITABLE:
            notes.append(f"ignored field {k}"); continue
        if k in ("instructions", "workflow"):
            if not isinstance(v, str) or not v.strip():
                notes.append(f"{k} not a non-empty string"); continue
            d[k] = v[:LIMITS[k]]
        elif k == "examples":
            if not isinstance(v, list):
                notes.append("examples not a list"); continue
            ids = []
            for x in v:
                if str(x) in bank_by_id or str(x) in {e.get("id") for e in parent.examples}:
                    ids.append(str(x))
                else:
                    notes.append(f"unknown example id {x}")
            d[k] = ids  # resolved to example dicts below
        elif k in ("max_tool_calls", "sample_values_per_col"):
            try:
                lo, hi = LIMITS[k]; d[k] = max(lo, min(hi, int(v)))
            except (TypeError, ValueError):
                notes.append(f"{k} not an integer"); continue
        elif k == "self_correction":
            if not isinstance(v, bool):
                notes.append("self_correction not boolean"); continue
            d[k] = v
        order.append(k)
    if allowed is not None:  # slot restriction: fields outside the slot are reverted (or the proposal discarded)
        outside = [k for k in order if k not in allowed]
        if outside:
            if not project:
                return None, notes + [f"fields outside the slot: {', '.join(outside)}"]
            for k in outside:
                d[k] = base[k]
            order = [k for k in order if k in allowed]
            notes.append(f"projected slot: reverted {', '.join(outside)}")
    # examples: resolve ids, apply the per-proposal example-delta limit
    if "examples" in order:
        old = [e.get("id") for e in parent.examples]
        new = d["examples"][:LIMITS["examples"]]
        added = [x for x in new if x not in old]; removed = [x for x in old if x not in new]
        if example_delta is not None and len(added) + len(removed) > example_delta:
            if not project:
                return None, notes + [f"examples changed by {len(added) + len(removed)} > {example_delta}"]
            if added and len(old) < LIMITS["examples"]:
                new = old + added[:1]; notes.append(f"projected examples: +{len(added)}/-{len(removed)} -> +1")
            elif removed and not added:
                new = [x for x in old if x != removed[0]]; notes.append(f"projected examples: -{len(removed)} -> -1")
            else:
                new = old; notes.append(f"projected examples: +{len(added)}/-{len(removed)} -> no change (list full)")
        pool = {e.get("id"): e for e in parent.examples}
        pool.update({b["id"]: {"id": b["id"], "question": b["question"], "evidence": b["evidence"], "sql": b["sql"]}
                     for b in bank_by_id.values()})
        d["examples"] = [pool[x] for x in new]
    d["name"] = name
    h = Harness(**d)
    ch = [k for k in order if k in changed_fields(parent, h)]  # changed fields, in the proposer's own order
    if max_fields and len(ch) > max_fields:
        if not project:
            return None, notes + [f"too many fields changed: {len(ch)} > {max_fields} ({', '.join(ch)})"]
        for k in ch[max_fields:]:
            d[k] = base[k]
        notes.append(f"projected fields: kept {', '.join(ch[:max_fields])}; reverted {', '.join(ch[max_fields:])}")
        h = Harness(**d)
    if not changed_fields(parent, h):
        notes.append("no effective change")
        return None, notes
    return h, notes


class VLLMProposer:
    def __init__(self, model, util=0.30, max_model_len=16384, think_tokens=2048, answer_tokens=1024, temperature=0.7,
                 enable_lora=False, max_lora_rank=64):
        os.environ.setdefault("VLLM_BATCH_INVARIANT", "1")
        from transformers import AutoTokenizer
        from vllm import LLM
        self.tok = AutoTokenizer.from_pretrained(model)
        kw = dict(model=model, dtype="bfloat16", gpu_memory_utilization=util, max_model_len=max_model_len, seed=0,
                  enable_prefix_caching=True, enable_sleep_mode=True)
        if enable_lora:
            kw.update(enable_lora=True, max_lora_rank=max_lora_rank, max_loras=2)
        self.llm = LLM(**kw)
        self.think, self.answer, self.temp = think_tokens, answer_tokens, temperature
        self.adapter, self._ids = None, {}

    def set_adapter(self, path):
        self.adapter = path

    def _lr(self):
        if not self.adapter:
            return None
        from vllm.lora.request import LoRARequest
        if self.adapter not in self._ids:
            self._ids[self.adapter] = len(self._ids) + 1
        return LoRARequest(f"p{self._ids[self.adapter]}", self._ids[self.adapter], self.adapter)

    def sleep(self):
        self.llm.sleep(level=1)

    def wake(self):
        self.llm.wake_up()

    def complete(self, messages_list, max_tokens=256, seeds=None, thinking=False, think_tokens=1024):
        """Short greedy answers (8B self-assessment, self-written reference SQL); the current adapter, if any, is
        applied. thinking=True renders the thinking template and allows think_tokens more (judge control only)."""
        from vllm import SamplingParams
        prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
                   for m in messages_list]
        budget = max_tokens + (think_tokens if thinking else 0)
        sps = [SamplingParams(temperature=0.0, max_tokens=budget, seed=(seeds[i] if seeds else 0)) for i in range(len(prompts))]
        outs = self.llm.generate(prompts, sps, use_tqdm=False, lora_request=self._lr())
        return [o.outputs[0].text for o in outs]

    def propose(self, messages_list, seeds):
        """Two phases: think up to L_think tokens (stop at </think>), then force-close and write the answer."""
        from vllm import SamplingParams
        base = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=True)
                for m in messages_list]
        p1 = [SamplingParams(temperature=self.temp, top_p=0.95, max_tokens=self.think, seed=s, stop=["</think>"]) for s in seeds]
        o1 = self.llm.generate(base, p1, lora_request=self._lr(), use_tqdm=False)
        thinks = [o.outputs[0].text for o in o1]
        prompts2 = [b + t + "\n</think>\n\n" for b, t in zip(base, thinks)]
        p2 = [SamplingParams(temperature=self.temp, top_p=0.95, max_tokens=self.answer, seed=s + 1) for s in seeds]
        o2 = self.llm.generate(prompts2, p2, lora_request=self._lr(), use_tqdm=False)
        return [{"prompt_tokens": len(a.prompt_token_ids or []),
                 "think_tokens": len(a.outputs[0].token_ids), "answer_tokens": len(b.outputs[0].token_ids),
                 "think_capped": a.outputs[0].finish_reason == "length", "think": a.outputs[0].text,
                 "answer": b.outputs[0].text} for a, b in zip(o1, o2)]


class ScriptedProposer:
    """Test stand-in: fn(messages, k) -> answer text; complete_fn(messages) -> short answer (optional)."""
    def __init__(self, fn, complete_fn=None):
        self.fn = fn; self.adapter = None; self.complete_fn = complete_fn

    def complete(self, messages_list, max_tokens=256, seeds=None, thinking=False, think_tokens=1024):
        return [self.complete_fn(m) for m in messages_list]

    def set_adapter(self, path):
        self.adapter = path

    def sleep(self):
        pass

    def wake(self):
        pass

    def propose(self, messages_list, seeds):
        return [{"think_tokens": 0, "answer_tokens": 0, "think_capped": False, "think": "", "answer": self.fn(m, k)}
                for k, m in enumerate(messages_list)]
