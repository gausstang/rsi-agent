# Manual check — how to grade the 105 rows

About 2–3 hours of grading, plus 10 minutes of commands. The grading must be done by you alone (Addendum IX names one grader, the author).

---

## Part 1 — Make an Excel file to grade (server, 2 minutes)

If you open the CSV directly in Excel, a few item IDs can be turned into numbers (for example `12e4567890`), and those grades would be lost. This helper makes a safe Excel file with drop-down lists.

1. Upload `sheet_xlsx.py` to `/root/autodl-tmp/agent_rsi/`.
2. Run:

```bash
cd /root/autodl-tmp/agent_rsi
source /root/autodl-tmp/venv/bin/activate
sha256sum sheet_xlsx.py
python -c "import openpyxl" 2>/dev/null || pip install openpyxl
python sheet_xlsx.py to-xlsx --out analysis/gt_v2
```

**Expected:**
- Hash `43ea01d328ce4438978564a7026f528e99f4ad787adb70be960d9f24d18019af`.
- Output: `wrote analysis/gt_v2/manual_sheet.xlsx: 105 items`.

3. Download `analysis/gt_v2/manual_sheet.xlsx`. In JupyterLab: left file panel → `analysis` → `gt_v2` → right-click the file → **Download**.

Do **not** open or download `manual_sheet_key.json`.

## Part 2 — Grade (your computer, Excel or WPS)

Each row is one model answer. You fill in only the two shaded columns.

| Column | What it shows |
|---|---|
| `question`, `evidence` | The task. The evidence defines terms and formulas. |
| `gold_sql`, `gold_result` | The benchmark's reference query and the start of its result. |
| `pred_sql`, `pred_result` | The model's query and the start of its result (status, number of rows, first rows). |
| **`pred_correct (Y/N/U)`** | Your verdict on the model's answer. |
| **`gold_wrong (Y/N)`** | Your verdict on the reference query. |
| `note` | Optional; one or two words. |

**For each row, in this order:**
1. Read the question and the evidence. Decide what the answer must contain.
2. Read `pred_sql`. Does it compute that, using the evidence's definitions?
3. Use the two results to confirm. Matching results support Y but do not prove it. Different results point to N, unless the gold query is the one that is wrong.
4. Enter Y, N or U in `pred_correct`, and Y or N in `gold_wrong`.

**Rules for `pred_correct`.** Judge against the question, not against the gold query.

- **Y** — the output gives what the question asks for.
  - Column order, column names, aliases, and number formatting beyond the asked precision do not matter.
  - Extra columns are acceptable if the asked-for values are all there and correct; write `extra col` in `note`.
  - If the question asks for "the highest/lowest" and several items tie, returning one of the tied items or all of them is acceptable; write `tie` in `note`.
  - An empty result is correct when the true answer is empty.
- **N** — anything else. Examples:
  - wrong filter, join or condition;
  - a formula that ignores the evidence (for example, a missing ×100 when the evidence defines a percentage);
  - a missing asked-for column;
  - a wrong aggregation, or duplicates where distinct items are asked for;
  - answering a different question;
  - a query that does not execute.
- **U** — only if the question can reasonably be read two ways and the answer fits one reading, or if you cannot decide within about 5 minutes. Write the reason in `note`. U rows are left out of the rates and counted.

**Rules for `gold_wrong`.**
- **Y** if the reference query does not answer the question, for example because it ignores the evidence, uses the wrong column or adds a condition that was not asked for.
- **N** otherwise.
- Grade `pred_correct` against the question even when the gold query is wrong.

**Good practice:**
- Grade in the order given.
- Don't try to guess which system produced an answer.
- Don't revise earlier grades at the end, except to fix a clear slip.
- Save often.
- When finished, save as **.xlsx with the same name** (`manual_sheet.xlsx`). Don't rename, add or move columns.

## Part 3 — Convert and analyze (server, 2 minutes)

1. Upload your graded `manual_sheet.xlsx` back to `analysis/gt_v2/` (drag it into the JupyterLab file panel and confirm overwrite).
2. Run:

```bash
cd /root/autodl-tmp/agent_rsi
python sheet_xlsx.py from-xlsx --out analysis/gt_v2
```

**Expected:** `wrote analysis/gt_v2/manual_sheet_graded.csv: 105 items; pred_correct {...}`, with no `(blank)` and no WARNING. If there is a warning, fill the blank rows and repeat steps 1–2.

3. Run the analysis and the hash list:

```bash
python gt_sensitivity.py analyze --out analysis/gt_v2 --graded analysis/gt_v2/manual_sheet_graded.csv 2>&1 | tee analysis/gt_v2/analyze_manual_console.txt
sha256sum gt_sensitivity.py gt_check8.py sheet_xlsx.py analysis/gt_v2/*.txt analysis/gt_v2/*.json analysis/gt_v2/*.csv analysis/gt_v2/*.xlsx analysis/gt_v2/strict.json.gz | tee analysis/ARCHIVE_SHA256_gt_v2.txt
```

**Expected:** at the end of the console, three lines starting `manual S0`, `manual M` and `manual F-closed`, with numbers instead of `nan`, and a summary line starting `manual: gold flagged wrong`.

**Send me:** `analyze_manual_console.txt` and `ARCHIVE_SHA256_gt_v2.txt`. After that, the key may be opened.
