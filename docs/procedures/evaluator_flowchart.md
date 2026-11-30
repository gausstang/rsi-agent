# Evaluator: how one answer is graded

Source: the frozen code in `agent_rsi/executor.py`, `agent_rsi/sqlexec.py` and `agent_rsi/common.py`.
The same grader scores the acceptance gate (on D), the block evaluations (on V) and the final test (on T).

## Flowchart

```mermaid
flowchart TD
    A["Executor writes SQL<br/>value lookups, one retry on error"] --> B["Extract the final SQL<br/>last SQL block in the reply"]
    B -->|SQL found| C["Run on the SQLite database<br/>read-only, 30 s limit"]
    B -->|No SQL found| X["Incorrect"]
    C -->|Runs| D["Hash the result rows<br/>as a set: order and duplicates ignored"]
    C -->|Error or timeout| X
    D --> E{"Equal to the gold hash?<br/>gold query, same database"}
    E -->|Equal| Y["Correct"]
    E -->|Not equal| X
```

## The same steps as a table

| Step | What happens | Outcome if it fails |
|---|---|---|
| 1. Executor writes SQL | The model sees the schema, the question and the evidence, and writes a query. | — |
| 2. Extract the final SQL | The last fenced `sql` block in the reply is taken. | No SQL found → incorrect |
| 3. Run on the database | The query runs read-only on the question's SQLite database, with a 30 s limit. | Error or timeout → incorrect |
| 4. Hash the result rows | The rows are reduced to a set, sorted, and hashed with SHA-256. | — |
| 5. Compare with gold | The hash is compared with the hash of the gold query's result on the same database. | Not equal → incorrect |
| 6. Score | Equal hashes → correct. | — |

## Details

- **Executor step.** In the starting configuration (S0) the executor may make up to 3 value lookups. If its query fails to run, it gets one chance to fix it. Both settings belong to the harness, so the search can change them. Condition M-tool0 (C-tool0 in the preregistration) disables the lookup tool.
- **Extraction.** The last fenced `sql` block is used. If there is none, the code falls back to any fenced block that starts with `SELECT` or `WITH`, and then to a bare statement. The rule is the same for every condition.
- **Execution.** Queries run on a read-only connection. The 30 s limit is wall-clock time.
- **Result hash.** `result_hash(rows)` is the SHA-256 of the sorted set of rows. Row order and duplicate rows therefore do not matter. This is the normalisation of the official BIRD evaluator.
- **Gold hash.** It was computed once, before the experiments, and stored in `gold_index.jsonl`. If a gold query did not run, every answer to that question is scored incorrect.
- **Correctness rule (as coded).** An answer is correct if its query ran, the gold query ran, and the two result hashes are equal.
- **pass@1.** The share of the 1,534 T questions scored correct with greedy decoding.

## Known weakness

The grader compares results, not SQL text. A wrong query that happens to return the same rows as the gold query is scored correct, and a correct query is scored incorrect when the gold query itself is wrong. The three ground-truth sensitivity analyses in Addendum IX (row-subset re-execution, exclusion of suspicious questions, manual check) test how much this affects HP2 and HP4.
