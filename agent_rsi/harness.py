"""Executor harness: the configuration the proposer evolves. Prompt order is fixed: schema first (prefix caching),
then the harness-editable section, then evidence + question. Only EDITABLE fields may be changed by the proposer."""
import json
from dataclasses import asdict, dataclass, field

from .common import text_hash

EDITABLE = ("instructions", "workflow", "examples", "max_tool_calls", "self_correction", "sample_values_per_col")
FIXED_ANSWER_FORMAT = "Give the final answer as one SQLite query inside a ```sql code block."
TOOL_SPEC = {"type": "function", "function": {
    "name": "lookup_values",
    "description": "Return up to 20 distinct values of a column that contain the keyword (case-insensitive substring match). "
                   "Use it to check the exact spelling or format of a filter value.",
    "parameters": {"type": "object", "properties": {
        "table": {"type": "string", "description": "table name"},
        "column": {"type": "string", "description": "column name"},
        "keyword": {"type": "string", "description": "substring to search for"}},
        "required": ["table", "column", "keyword"]}}}


@dataclass
class Harness:
    name: str = "S0"
    instructions: str = ("You are an expert SQLite analyst. Write one SQLite query that answers the question using the "
                         "database schema above. Use the evidence to map terms in the question to columns and values. "
                         "Quote table or column names that contain spaces or special characters with backticks. "
                         "Return only the columns the question asks for.")
    workflow: str = ("1. Identify the tables, columns and joins the question needs.\n"
                     "2. If the exact spelling or format of a filter value is uncertain, look it up with the tool.\n"
                     "3. Write the final query.")
    examples: list = field(default_factory=list)  # each {"question", "evidence", "sql"}; may only come from L_fb
    max_tool_calls: int = 3
    self_correction: bool = True
    sample_values_per_col: int = 3
    tool_enabled: bool = True  # set by the experimental condition (C-tool0 = False), never by the proposer

    def to_dict(self):
        return asdict(self)

    def sha(self):
        return text_hash(json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False))[:16]

    @classmethod
    def load(cls, path):
        return cls(**json.load(open(path, encoding="utf-8")))

    def save(self, path):
        json.dump(self.to_dict(), open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def system_prompt(schema, h):
    parts = ["Database schema:", schema, "", "## Instructions", h.instructions, "", "## Workflow", h.workflow]
    if h.examples:
        parts += ["", "## Examples"]
        for ex in h.examples:
            parts += [f"Evidence: {ex.get('evidence') or '(none)'}", f"Question: {ex['question']}", f"```sql\n{ex['sql']}\n```", ""]
    parts += ["", FIXED_ANSWER_FORMAT]
    return "\n".join(parts)


def user_prompt(item):
    return f"Evidence: {item.get('evidence') or '(none)'}\nQuestion: {item['question']}"
