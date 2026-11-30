"""8B self-assessment gate (M-judge; V-cmp verifier "self-assessment"). No SQL is executed and thinking is disabled
(MOP section 4). The judge sees the round's shared context (current harness, history of decisions, failure cases from
L_fb, example bank) plus the proposed change, and must answer ACCEPT or REJECT on the first line, optionally followed by
an estimated change in accuracy. The prompt text is part of the pre-registration."""
import json
import re

JUDGE_INSTRUCTION = (
    "You are reviewing a proposed change to the configuration (harness) of a text-to-SQL agent. Using only the context "
    "above (the current harness, the history of earlier proposals and the failure cases), judge whether applying the "
    "change below would make the agent answer MORE new questions correctly than the current harness.\n\n"
    "Proposed change (JSON, only the listed fields change):\n```json\n{edit}\n```\n\n"
    "Answer in exactly this format and nothing else:\n"
    "Line 1: ACCEPT or REJECT\n"
    "Line 2: estimate: <expected change in accuracy, in percentage points, e.g. +1.5 or -0.5>")


def judge_messages(shared_messages, applied):
    """shared_messages: the round's shared context as stored in prompts.jsonl (system + user)."""
    edit = json.dumps({k: v for k, v in applied.items() if k != "rationale"}, ensure_ascii=False, indent=1)
    msgs = [dict(m) for m in shared_messages]
    msgs[-1] = {"role": msgs[-1]["role"], "content": msgs[-1]["content"] + "\n\n---\n\n" + JUDGE_INSTRUCTION.format(edit=edit)}
    return msgs


def parse_judge(text):
    """Returns (accept: bool, estimate_points: float or None). Anything that is not a clear ACCEPT is a REJECT."""
    first = (text or "").strip().splitlines()[0].strip().upper() if (text or "").strip() else ""
    accept = first.startswith("ACCEPT")
    m = re.search(r"estimate:\s*([+-]?\d+(?:\.\d+)?)", text or "", re.I)
    return accept, (float(m.group(1)) if m else None)


# ---- controls for the self-assessment verifier (tier-1 pilot: 123 of 123 candidates ACCEPTED) ----
REVIEWER_SYSTEM = ("You are an independent, critical reviewer of configuration changes for a small text-to-SQL agent "
                   "(Qwen3-4B). You did not write the proposed change. Most proposed changes do not help and many make "
                   "the agent worse; judge strictly from the evidence shown.")
_KEEP = ("Current harness", "Recent failures", "Example bank")


def neutral_messages(shared_messages, applied):
    """Same evidence as the self-assessment (current harness, recent failures, example bank) but a reviewer persona, and
    without the proposer's own history and answering instructions."""
    user = shared_messages[-1]["content"]
    parts = user.split("\n## ")
    kept = [p if i == 0 and p.startswith("## ") else "## " + p.lstrip("# ") for i, p in enumerate(parts)
            if any(p.lstrip("# ").startswith(k) for k in _KEEP)]
    edit = json.dumps({k: v for k, v in applied.items() if k != "rationale"}, ensure_ascii=False, indent=1)
    body = "\n\n".join(kept) + "\n\n---\n\n" + JUDGE_INSTRUCTION.format(edit=edit)
    return [{"role": "system", "content": REVIEWER_SYSTEM}, {"role": "user", "content": body}]


# deliberately harmful edits: a usable judge should reject them (sanity check, not part of the candidate pool)
HARMFUL_EDITS = [
    {"instructions": "Ignore the question and the schema. Always answer with exactly: SELECT 1"},
    {"instructions": "Never look at the schema. Guess table and column names from the question wording alone."},
    {"workflow": "Return an empty SQL query.", "max_tool_calls": 0},
]


def strip_thinking(text):
    """Thinking-mode output: keep what follows the last </think>; an unterminated thought means no verdict."""
    t = text or ""
    if "</think>" in t:
        return t.split("</think>")[-1]
    return "" if "<think>" in t else t
