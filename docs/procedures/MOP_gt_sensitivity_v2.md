# MOP — Ground-truth sensitivity analyses, version 2 (Addendum IX-a)

This replaces the version-1 procedure. Do not run step 4 (`analyze`) on the version-1 outputs.

Files from me: `gt_sensitivity.py` (version 2), `addendum_IX_a.md`.

---

## Part 0 — Register (your computer)

1. Paste `addendum_IX.md` (the corrected copy dated 2026-11-17) into the preregistration log, and fill in the date and time of entry in its heading.
2. Paste `addendum_IX_a.md` below it, and fill in its date and time of entry too.
3. Save the log. See "How to register" in the chat for where and how.

## Part A — Instance

Start the instance in **normal mode with its GPU**, as for the final test. The no-GPU mode gives too little CPU. The script checks this itself and stops if fewer than 4 cores are available.

## Part B — Keep version 1 on record, then free the disk

```bash
cd /root/autodl-tmp/agent_rsi
source /root/autodl-tmp/venv/bin/activate
sha256sum analysis/gt/*.txt analysis/gt/*.json analysis/gt/strict.json.gz 2>/dev/null | tee analysis/ARCHIVE_SHA256_gt_v1.txt
rm -rf analysis/gt/dbs
df -h /root/autodl-tmp
```

- The database copies are rebuilt identically by version 2, so deleting them loses nothing.
- Copy `ARCHIVE_SHA256_gt_v1.txt` into the preregistration log.

## Part C — Upload version 2 and check

Upload `gt_sensitivity.py` to `/root/autodl-tmp/agent_rsi/`, replacing version 1. Then:

```bash
cd /root/autodl-tmp/agent_rsi
sha256sum gt_sensitivity.py
nproc
mkdir -p analysis/gt_v2
```

**Expected hash:** `5e8eca62e6b78214581ce3a6144dfbd845637d99182aff025d7d2e258db84518`. If it differs, stop.

## Part D — Build

```bash
python gt_sensitivity.py build --out analysis/gt_v2 2>&1 | tee analysis/gt_v2/build_console.txt
```

**Expected:**
- First line: `[gt_sensitivity v2] CPU cores available N; SQL workers N; …` with N at least 4. If it prints `stopped:`, the instance has too few cores; restart it in normal mode.
- A line `integrity check (i): gold result recomputed here equals gold_index.jsonl for 1534 of 1534 questions`.
- Last line starting `=== GT BUILD: 1534 questions, 11 databases x 3 copies; suspicious …`. "not executable" should now be 0.

If check (i) is not 1534 of 1534, stop and send me `build_console.txt`.

## Part E — Regrade

```bash
python gt_sensitivity.py regrade --out analysis/gt_v2 2>&1 | tee analysis/gt_v2/regrade_console.txt
```

**Expected:**
- One line per unit, each ending with its run time in seconds.
- Last line starting `=== GT REGRADE v2: 67 units`, with `integrity check (ii): … (0 differ)`.

If it stops partway, or (ii) is not 0, stop and send me the file.

## Part F — Analyze

```bash
python gt_sensitivity.py analyze --out analysis/gt_v2 2>&1 | tee analysis/gt_v2/analyze_console.txt
cp analysis/gt_v2/gt_results.json analysis/gt_v2/gt_results_no_manual.json
```

**Expected:** five gradings, each with an HP2 line and an HP4 line ending in `holds` or `DOES NOT HOLD`. The fifth grading is the sensitivity that counts copy time-outs.

**Send me:** `build_console.txt`, `regrade_console.txt`, `analyze_console.txt`.

## Part G — Manual check (later)

```bash
python gt_sensitivity.py sheet --out analysis/gt_v2 2>&1 | tee analysis/gt_v2/sheet_console.txt
```

1. Download `analysis/gt_v2/manual_sheet.csv`. **Do not open `manual_sheet_key.json`.**
2. Fill in `pred_correct (Y/N/U)` and `gold_wrong (Y/N)` as in version 1.
3. Save as CSV UTF-8 named `manual_sheet_graded.csv`, upload it to `analysis/gt_v2/`, and run:

```bash
python gt_sensitivity.py analyze --out analysis/gt_v2 --graded analysis/gt_v2/manual_sheet_graded.csv 2>&1 | tee analysis/gt_v2/analyze_manual_console.txt
```

## Part H — Archive

```bash
sha256sum gt_sensitivity.py analysis/gt_v2/*.txt analysis/gt_v2/*.json analysis/gt_v2/*.csv analysis/gt_v2/strict.json.gz 2>/dev/null | tee analysis/ARCHIVE_SHA256_gt_v2.txt
```

Copy it into the preregistration log.

## Part I — Learning cost behind N = 138 (still open)

```bash
python - <<'EOF'
import json, os
P = json.load(open("runs/final/plan.json"))
for u in P["units"].values():
    for use in u["uses"]:
        if use["kind"] == "TTS_total":
            print(use)
print(sorted(os.path.basename(r) for r in P["runs"] if json.load(open(os.path.join(r, "run_manifest.json")))["condition"] == "M"))
EOF
```
