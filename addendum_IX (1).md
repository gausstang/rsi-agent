## Addendum Registration (IX): Operational definitions of the three ground-truth sensitivity analyses (drafted 2026-11-16; entered in the preregistration log on [date and time of entry], after version 1 of the code had been run — see Addendum IX-a)

**Status.** The preregistration lists "three sensitivity analyses for ground-truth grading: sampled manual verification, re-execution on random row subsets of the original databases, and exclusion of suspicious questions; primary conclusions are deemed independent of grading loopholes only if they hold under stricter grading". It gives no operational definitions. This addendum supplies them.

**Disclosure.** These definitions were written on 2026-11-16, after the primary family (Addendum VI) and the secondary family (Addendum VII) had been run and their results were known. They were written before any of the three analyses was run on the real data. The addendum was not entered in the preregistration log before version 1 of the code was run (2026-11-16 and 2026-11-17); the text below is as drafted on 2026-11-16, apart from this heading and this sentence, and the corrections are in Addendum IX-a. They change no decision in either family. Their only output is the statement, per conclusion, "holds" or "does not hold" under stricter grading.

### 1. Code
- `gt_sensitivity.py`, SHA-256 `c1a7b9fe621607a1204f4f2f7275461329935c426dcae6e56ea3914140ec5042`. CPU only.
- It imports, unchanged, the frozen `primary_analyze.py` (SHA-256 `c53af4fc…cda588a`) for run selection and Student-t inference, and the frozen `agent_rsi.sqlexec` and `agent_rsi.common` for SQL execution, result hashing and Wilson intervals.
- Seeds are fixed in the code: 20261116 for the row subsets, 20261117 for the manual sample.

### 2. Scope
- The two supported primary conclusions whose endpoint is greedy pass@1 on T:
  - **HP2**: M − F-closed, paired over seeds 1–8;
  - **HP4**: the 2 × 2 effects (proposer, executor, interaction) over 10 seeds.
- Inference is the same as in the primary analysis (Addendum VI, option A2): Student t over seeds; HP4 omnibus p = min(1, 3 × smallest two-sided p); TOST for each HP4 effect against ±1 pp.
- HP1 and HP5 are outside this scope: they use 32-sample units, for which the generated SQL text was not stored. HP3, HP6a, HP6b and HP7 are not pass@1 endpoint tests.

### 3. Definitions
**(b) Re-execution on row subsets.**
- For each development database, three copies are built. In copy 1, 2 and 3 every table keeps each row independently with probability 0.5, 0.7 and 0.9. The decision for a row is a fixed hash of (seed, copy, table name, rowid). Tables without a rowid are kept whole. Indexes and views are re-created; triggers are not.
- A greedy answer is **strict-correct** if it is correct under the registered grading and its result set equals the gold result set on every copy on which the gold query executes.
- A copy is **informative** for a question if the gold query returns at least one row on it. The number of informative copies is reported.

**(c) Suspicious questions.** Defined without reference to any model output. A question is suspicious if, on the original database, its gold query:
- returns no row, or
- returns only NULL values, or
- does not execute within the registered 30 s limit.

Suspicious questions are removed from T and pass@1 is recomputed on the rest.

**(a) Sampled manual verification.**
- Sources: S0, the M runs, the F-closed runs.
- Per source: 25 greedy answers graded correct by execution and 10 graded incorrect, drawn uniformly over (run, question) pairs. This gives 105 sampled answers.
- The sheet shows the question, the evidence, the gold SQL, the predicted SQL and a preview of both results. It does not show the source. Items are in random order. The key is in a separate file that is not opened before grading is finished.
- The grader marks each answer:
  - **Y** if the predicted query returns what the question asks for, given the evidence. Differences in column order, aliases or formatting do not matter. The judgment is made against the question, not against the gold query.
  - **N** otherwise.
  - **U** if unsure. Unsure items are left out of the rates and counted.
- The grader also marks whether the gold query itself is wrong.
- A sampled answer that contains no SQL is counted as N and is not shown.
- One grader (the author). This is not an independent second grading.
- Reported per source: the false-positive share among execution-correct answers and the false-negative share among execution-incorrect answers, each with a Wilson 95% interval; pass@1 corrected by these two shares. This analysis is descriptive.

**Integrity check.** For every execution-correct answer, the result hash stored at final test must equal the gold result hash recomputed here from `T.jsonl` on the original database. The number that differ is reported. The expected number is 0.

### 4. Decision rule
Four gradings are reported side by side: registered; strict (b); excluding suspicious questions (c); strict and excluding suspicious questions (b + c).

- **HP2 holds** under a grading if its test gives p ≤ 0.05/8.
- **HP4 holds** under a grading if its omnibus test gives p ≤ 0.05/7. The TOST result for the proposer effect (inside ±1 pp or not) is reported beside it.

These are the Holm thresholds the two tests faced in the primary analysis. Following the registered sentence, a conclusion is described as independent of grading loopholes only if it holds under (b), (c) and (b + c).

### 5. Known limits, stated in advance
- Strict grading can reject an answer that is semantically correct, for example when ties under `ORDER BY … LIMIT` are broken differently on a subset. It is stricter, not more accurate.
- A copy on which the gold query returns no row is a weak test: any query that also returns no row passes.
- With 25 answers per cell, the manual check is coarse. An observed 0 of 25 has a 95% upper bound of 13%.
- The suspicious-question rules catch only gold queries with degenerate results. They do not catch a gold query that is wrong but returns rows; the manual check counts those in its sample.

### 6. Tests on simulated data (2026-11-16)
- On simulated runs, the registered grading reproduced the HP2 and HP4 estimates and p-values of `primary_analyze.py` exactly.
- Answers that equal the gold result on the full database but not on subsets were planted in the M runs only. The strict regrading flagged exactly the planted answers in 67 of 67 units, and flagged none in a world without planted answers.
- With planted answers, the manual-check path counted them as false positives when they fell in the sample (in 3 of 5 sample seeds, at a planted rate of 6.9%).
- The subset builder was tested on table and column names that need quoting, a table without rowid, a view, a trigger and an index; two builds gave identical row sets.

### 7. Order of operations
1. Register this addendum.
2. Verify the script hash on the server.
3. Run `build`, `regrade`, `sheet`, then `analyze` without the manual sheet.
4. Grade the sheet without opening the key.
5. Run `analyze` again with the graded sheet.
6. Archive console outputs and result files with their hashes.
7. Report all four gradings and the manual rates, whatever they show.
