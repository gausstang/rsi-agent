"""Proposer DPO pairs (MOP section 7, steps 5-7), built from a run's pairs.csv, proposals.jsonl and prompts.jsonl.

fmt "think" (default from v0.4.0): the pair is rendered exactly as the proposer GENERATES - the shared round context in
  the thinking-enabled chat template, and each response = that candidate's own reasoning + "\\n</think>\\n\\n" + the
  edit that was actually evaluated (after projection). The pilot showed that training without the reasoning
  ("plain") fitted the pairs (loss ~0.003) yet left thinking-mode generation unchanged.
fmt "plain" (pilot rule, kept for reproducibility): thinking-disabled template, response = the evaluated edit only.
Known mismatch, reported as a limitation: the reasoning was written under the slot-specific prompt, and for projected
candidates the evaluated edit can be smaller than the answer the reasoning led to."""
import csv
import json
import os


def edit_json(applied):
    return "```json\n" + json.dumps(applied, ensure_ascii=False, indent=1) + "\n```"


def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def build_pairs(run_dir, tok, fmt="think", upto_round=None):
    """Reliable (non-tie) pairs of every round <= upto_round (all rounds if None). Returns list of dicts."""
    path = os.path.join(run_dir, "pairs.csv")
    if not os.path.exists(path):
        return []
    rows = [x for x in csv.DictReader(open(path, encoding="utf-8")) if x["label"] != "tie"
            and (upto_round is None or int(x["round"]) <= upto_round)]
    props = {p["id"]: p for p in _jsonl(os.path.join(run_dir, "proposals.jsonl"))}
    shared = {p["round"]: p["messages"] for p in _jsonl(os.path.join(run_dir, "prompts.jsonl")) if p["slot"] == "shared"}
    pairs = []
    for x in rows:
        win, lose = (x["cand_a"], x["cand_b"]) if x["label"] == "a>b" else (x["cand_b"], x["cand_a"])
        msgs = shared[int(x["round"])]
        if fmt == "think":
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            resp = lambda c: (props[c].get("think") or "") + "\n</think>\n\n" + edit_json(props[c]["applied"])  # noqa: E731
        elif fmt == "plain":
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            resp = lambda c: edit_json(props[c]["applied"])  # noqa: E731
        else:
            raise ValueError(f"unknown DPO format {fmt}")
        pairs.append({"prompt": prompt, "chosen": resp(win), "rejected": resp(lose), "round": int(x["round"]),
                      "win": win, "lose": lose})
    return pairs
