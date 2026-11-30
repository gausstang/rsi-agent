# MOP — Ground-truth sensitivity analyses (Addendum IX)

No GPU is needed. Everything runs on the CPU of the server that holds `runs/final`.
Run time on the real data has not been measured; the simulated run took seconds, and the real one depends mainly on re-executing each distinct predicted query on three database copies.

Files you need from me: `gt_sensitivity.py`, `addendum_IX.md`.

---

## Part 0 — Register first (your computer, 5 minutes)

1. Open the preregistration log.
2. Paste the whole of `addendum_IX.md` at the end.
3. Change its heading date to the actual date and time you register it.
4. Save. Do not run anything in Parts B–E before this is saved.

## Part A — Put the script on the server and check it

1. Upload `gt_sensitivity.py` to `/root/autodl-tmp/agent_rsi/`.
2. Run:

```bash
cd /root/autodl-tmp/agent_rsi
source /root/autodl-tmp/venv/bin/activate
sha256sum gt_sensitivity.py primary_analyze.py
du -sh /root/autodl-tmp/bird/dev/dev_databases
df -h /root/autodl-tmp
mkdir -p analysis/gt
```

**Expected:**
- `gt_sensitivity.py` → `c1a7b9fe621607a1204f4f2f7275461329935c426dcae6e56ea3914140ec5042`
- `primary_analyze.py` → `c53af4fcb22fac27db4042e6588821498e93592c628ecd745bd7529bacda588a`
- Free space of at least 2.5 times the size `du` prints (the three copies together are about 2.1 times the databases).

If a hash differs, stop and tell me.

## Part B — Build the database copies

```bash
python gt_sensitivity.py build --out analysis/gt 2>&1 | tee analysis/gt/build_console.txt
```

**Expected last line:** starts with `=== GT BUILD: 1534 questions, 11 databases x 3 copies; suspicious …`

## Part C — Strict regrading

```bash
python gt_sensitivity.py regrade --out analysis/gt 2>&1 | tee analysis/gt/regrade_console.txt
```

**Expected:** one line per unit (S0, then every run of the eight conditions), then a last line starting `=== GT REGRADE: … units; integrity check: …`

**Check the integrity number.** It should end with `(0 differ)`. If it is not 0, stop and send me `regrade_console.txt`.

## Part D — First analysis (row subsets and suspicious questions)

```bash
python gt_sensitivity.py analyze --out analysis/gt 2>&1 | tee analysis/gt/analyze_console.txt
cp analysis/gt/gt_results.json analysis/gt/gt_results_no_manual.json
```

**Expected:** a block between `=== GT SENSITIVITY BEGIN ===` and `=== GT SENSITIVITY END ===` with four gradings, each with one HP2 line and one HP4 line ending in `holds` or `DOES NOT HOLD`.

## Part E — Manual check

1. Make the sheet:

```bash
python gt_sensitivity.py sheet --out analysis/gt 2>&1 | tee analysis/gt/sheet_console.txt
```

2. Download `analysis/gt/manual_sheet.csv`. **Do not open `manual_sheet_key.json`.**
3. Open the CSV in Excel. For each row fill two columns:
   - `pred_correct (Y/N/U)`
     - **Y** — the predicted SQL returns what the question asks for, given the evidence. Column order, aliases and formatting do not matter. Judge against the question, not against the gold SQL.
     - **N** — it does not.
     - **U** — you cannot tell.
   - `gold_wrong (Y/N)` — **Y** if the gold SQL itself does not answer the question.
   - `note` is optional.
4. Save as **CSV UTF-8** with the name `manual_sheet_graded.csv`. Keep the header row and the `item_id` column unchanged.
5. Upload it to `analysis/gt/` and run:

```bash
python gt_sensitivity.py analyze --out analysis/gt --graded analysis/gt/manual_sheet_graded.csv 2>&1 | tee analysis/gt/analyze_manual_console.txt
```

**Expected:** the same block as Part D, plus three lines starting `manual S0`, `manual M`, `manual F-closed` and one summary line starting `manual: gold flagged wrong`.

## Part F — Archive

```bash
cd /root/autodl-tmp/agent_rsi
sha256sum gt_sensitivity.py analysis/gt/*.txt analysis/gt/*.json analysis/gt/*.csv analysis/gt/strict.json.gz | tee analysis/ARCHIVE_SHA256_gt.txt
```

Copy `ARCHIVE_SHA256_gt.txt` into the preregistration log.

## Part G — One extra check for the manuscript (10 seconds)

This prints which learning cost was used to set N = 138 for the equal-compute voting baseline.

```bash
python - <<'EOF'
import json
P = json.load(open("runs/final/plan.json"))
for u in P["units"].values():
    for use in u["uses"]:
        if use["kind"] == "TTS_total":
            print(use)
import os
print(sorted(os.path.basename(r) for r in P["runs"] if json.load(open(os.path.join(r, "run_manifest.json")))["condition"] == "M"))
EOF
```

## What to send me

- `build_console.txt`, `regrade_console.txt`, `analyze_console.txt` (after Part D — you do not need to wait for the grading)
- `analyze_manual_console.txt` and `gt_results.json` (after Part E)
- the output of Part G
