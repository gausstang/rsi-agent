"""Multi-turn executor loop, batched across items: every step sends all active conversations to the backend at once."""
import json
import re

from .harness import TOOL_SPEC, system_prompt, user_prompt
from .schema import lookup_values, schema_text
from .sqlexec import db_file

TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
FENCED_SQL = re.compile(r"```\s*(?:sql|sqlite)\b\s*(.*?)```", re.S | re.I)
FENCED_ANY = re.compile(r"```[a-zA-Z]*\s*(.*?)```", re.S)
BARE = re.compile(r"(?:^|\n)\s*((?:WITH|SELECT)\b.*?)(?:;\s*(?:\n|$)|$)", re.S | re.I)
THINK = re.compile(r"<think>.*?</think>", re.S)


def extract_sql(text):
    """Lenient parsing, identical for every condition: the fixed instruction still asks for a ```sql block.
    Returns (sql, mode) with mode in {"fenced_sql", "fenced", "bare", None}."""
    t = THINK.sub("", text or "")
    m = FENCED_SQL.findall(t)
    if m:
        return m[-1].strip().rstrip(";"), "fenced_sql"
    m = [x for x in FENCED_ANY.findall(t) if re.match(r"\s*(WITH|SELECT)\b", x, re.I)]
    if m:
        return m[-1].strip().rstrip(";"), "fenced"
    m = BARE.findall(t)
    if m:
        return m[-1].strip().rstrip(";"), "bare"
    return None, None


def run_jobs(jobs, backend, runner, bird_root, gold=None, lora=None, record=False):
    """jobs: list of {"item", "harness", "tag"} plus optional "lora" (adapter dir), "temperature", "seed".
    All jobs (any mix of harnesses and adapters) are batched together each step. With record=True every record
    carries its (rendered prompt, completion) turns: exactly what the executor saw and wrote (SFT samples)."""
    states = []
    for j in jobs:
        it, h = j["item"], j["harness"]
        tools = [TOOL_SPEC] if (h.tool_enabled and h.max_tool_calls > 0) else None
        path = db_file(bird_root, it["qid"], it["db_id"])
        sys_msg = system_prompt(schema_text(path, h.sample_values_per_col), h)
        states.append({"it": it, "h": h, "tag": j.get("tag"), "tools": tools, "lora": j.get("lora", lora),
                       "temp": j.get("temperature", 0.0), "seed": j.get("seed", 0), "turn_log": [],
                       "max_turns": (h.max_tool_calls if tools else 0) + 3, "path": path, "status": "active",
                       "turns": 0, "tool_calls": 0, "corrections": 0, "prompt_tokens": 0, "gen_tokens": 0,
                       "final_sql": None, "first_error": None, "exec": None, "extract": None, "last_output": None,
                       "tool_log": [],
                       "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_prompt(it)}]})
    active = list(states)
    while active:
        prompts = [backend.render(s["messages"], s["tools"]) for s in active]
        outs = backend.generate(prompts, loras=[s["lora"] for s in active], temps=[s["temp"] for s in active],
                                seeds=[s["seed"] + s["turns"] for s in active])
        to_exec = []
        for s, p_, (text, pt, gt) in zip(active, prompts, outs):
            if record and text is not None:
                s["turn_log"].append({"prompt": p_, "completion": text})
            s["turns"] += 1; s["prompt_tokens"] += pt; s["gen_tokens"] += gt
            if text is None:
                s["status"] = "overflow"; continue
            s["messages"].append({"role": "assistant", "content": text})
            s["last_output"] = text[:600]
            calls = TOOL_RE.findall(text) if s["tools"] else []
            if calls:
                for raw in calls:
                    if s["tool_calls"] >= s["h"].max_tool_calls:
                        s["messages"].append({"role": "tool", "content": "Tool call limit reached. Give the final SQL query now."})
                        break
                    s["tool_calls"] += 1
                    args = {}
                    try:
                        call = json.loads(raw); args = call.get("arguments", {})
                        res = lookup_values(s["path"], args.get("table", ""), args.get("column", ""), args.get("keyword", ""))
                    except (json.JSONDecodeError, AttributeError) as e:
                        res = {"error": f"could not parse the tool call: {e}"}
                    # kept for the signal audit: what was asked and which values came back (trigger vs observation use)
                    s["tool_log"].append({"table": str(args.get("table", ""))[:80], "column": str(args.get("column", ""))[:80],
                                          "keyword": str(args.get("keyword", ""))[:80],
                                          "values": [str(v)[:120] for v in (res.get("values") or [])][:20],
                                          "error": (res.get("error") or None) and str(res.get("error"))[:160]})
                    s["messages"].append({"role": "tool", "content": json.dumps(res, ensure_ascii=False, default=str)})
                if s["turns"] >= s["max_turns"]:
                    s["status"] = "no_answer"
                continue
            sql, mode = extract_sql(text)
            if not sql:
                s["status"] = "format_fail"; continue
            s["final_sql"], s["extract"] = sql, mode
            to_exec.append(s)
        for s, r in zip(to_exec, runner.run_many([(s["path"], s["final_sql"]) for s in to_exec])):
            if r["status"] != "ok" and s["h"].self_correction and s["corrections"] == 0 and s["turns"] < s["max_turns"]:
                s["corrections"] += 1; s["first_error"] = r.get("error", r["status"])
                s["messages"].append({"role": "user", "content": f"The query failed: {s['first_error']}. "
                                      "Fix it and return the corrected query in a ```sql code block."})
                continue
            s["exec"] = r; s["status"] = "done"
        active = [s for s in states if s["status"] == "active"]
    records = []
    for s in states:
        e = s["exec"] or {}
        g = (gold or {}).get(s["it"]["qid"], {})
        correct = bool(e.get("status") == "ok" and g.get("status") == "ok" and e.get("result_hash") == g.get("result_hash"))
        records.append({"tag": s["tag"], "qid": s["it"]["qid"], "db_id": s["it"]["db_id"], "status": s["status"],
                        "correct": correct, "exec_status": e.get("status"), "exec_s": e.get("exec_s"), "turns": s["turns"],
                        "tool_calls": s["tool_calls"], "corrections": s["corrections"], "first_error": s["first_error"],
                        "prompt_tokens": s["prompt_tokens"], "gen_tokens": s["gen_tokens"], "final_sql": s["final_sql"],
                        "extract": s["extract"], "last_output": s["last_output"],
                        "n_rows": e.get("n_rows"), "final_error": (e.get("error") or None) and str(e.get("error"))[:200],
                        "result_hash": e.get("result_hash"),
                        "tool_log": s["tool_log"],
                        **({"turns": s["turn_log"]} if record else {})})
    return records


def run_items(items, harness, backend, runner, bird_root, gold=None):
    return run_jobs([{"item": it, "harness": harness, "tag": None} for it in items], backend, runner, bird_root, gold)
