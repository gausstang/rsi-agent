#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Addendum IX-b helper (2026-11-18): builds the review workbook from the blinded sheet and the AI drafts, and turns the
reviewed workbook into manual_sheet_graded.csv for gt_sensitivity.py. Uses neither the key nor any result.

  python review_xlsx.py build   SHEET.csv DRAFTS.csv OUT.xlsx
  python review_xlsx.py convert SHEET.csv OUT.xlsx GRADED.csv

build: one row per sheet item, in sheet order. The final columns 'pred_correct (Y/N/U)' and 'gold_wrong (Y/N)' start
with the AI draft; the drafts are also kept, unchanged, in 'ai_pred_correct', 'ai_gold_wrong', 'ai_reason'. The column
'reviewed (Y)' is empty. convert: refuses unless every row has reviewed = Y and valid final verdicts, the item ids match
the sheet exactly and the draft columns are unchanged; prints how many final verdicts differ from the drafts."""
import collections
import csv
import sys

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

GRADE, GOLD, NOTE, REV = "pred_correct (Y/N/U)", "gold_wrong (Y/N)", "note", "reviewed (Y)"
AI = ["ai_pred_correct", "ai_gold_wrong", "ai_reason"]
SHOW = ["item_id", "db_id", "question", "evidence", "gold_sql", "pred_sql", "gold_result", "pred_result",
        "ai_reason", GRADE, GOLD, REV, NOTE, "ai_pred_correct", "ai_gold_wrong"]
WIDTH = {"item_id": 12, "db_id": 14, "question": 38, "evidence": 28, "gold_sql": 50, "pred_sql": 50, "gold_result": 34,
         "pred_result": 34, "ai_reason": 36, GRADE: 13, GOLD: 11, REV: 10, NOTE: 24, "ai_pred_correct": 9, "ai_gold_wrong": 9}


def read_csv(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig", newline="")))


def build(sheet, drafts, out):
    S = read_csv(sheet); D = {r["item_id"]: r for r in read_csv(drafts)}
    ids = [r["item_id"] for r in S]
    if set(D) != set(ids) or len(D) != len(ids):
        raise SystemExit(f"drafts do not cover the sheet: missing {sorted(set(ids) - set(D))}, extra {sorted(set(D) - set(ids))}")
    bad = [i for i, d in D.items() if d["ai_pred_correct"] not in ("Y", "N", "U") or d["ai_gold_wrong"] not in ("Y", "N")]
    if bad:
        raise SystemExit(f"invalid draft values for {bad}")
    wb = Workbook(); ws = wb.active; ws.title = "review"; ws.append(SHOW)
    for r in S:
        d = D[r["item_id"]]
        row = {**r, **{k: d[k] for k in AI}, GRADE: d["ai_pred_correct"], GOLD: d["ai_gold_wrong"], REV: "", NOTE: r.get(NOTE, "")}
        ws.append([row[c] for c in SHOW])
    shade = PatternFill("solid", fgColor="FFF9EEDA"); grey = PatternFill("solid", fgColor="FFF0EFEC")
    for j, name in enumerate(SHOW, 1):
        col = ws.cell(1, j).column_letter; ws.column_dimensions[col].width = WIDTH[name]; ws.cell(1, j).font = Font(bold=True)
        for i in range(1, len(S) + 2):
            c = ws.cell(i, j); c.alignment = Alignment(wrap_text=True, vertical="top")
            if name == "item_id":
                c.number_format = "@"
            if i > 1 and name in (GRADE, GOLD, REV):
                c.fill = shade
            if i > 1 and name in ("ai_pred_correct", "ai_gold_wrong", "ai_reason"):
                c.fill = grey
        if name in (GRADE, GOLD, REV):
            dv = DataValidation(type="list", formula1={GRADE: '"Y,N,U"', GOLD: '"Y,N"', REV: '"Y"'}[name], allow_blank=True)
            ws.add_data_validation(dv); dv.add(f"{col}2:{col}{len(S) + 1}")
    ws.freeze_panes = "C2"; wb.save(out)
    c1 = collections.Counter(D[i]["ai_pred_correct"] for i in ids); c2 = collections.Counter(D[i]["ai_gold_wrong"] for i in ids)
    print(f"wrote {out}: {len(S)} rows; drafts pred_correct {dict(c1)}, gold_wrong {dict(c2)}")


def convert(sheet, xlsx, out):
    S = read_csv(sheet); head = list(S[0].keys()); ids = [r["item_id"] for r in S]
    ws = load_workbook(xlsx, read_only=True, data_only=True).worksheets[0]
    rows = [["" if v is None else str(v).strip() for v in r] for r in ws.iter_rows(values_only=True)]
    if rows[0][:len(SHOW)] != SHOW:
        raise SystemExit("the header row was changed; do not rename, add or move columns")
    W = [dict(zip(SHOW, r)) for r in rows[1:] if any(r)]
    got = [w["item_id"] for w in W]
    if sorted(got) != sorted(ids):
        raise SystemExit(f"item ids differ from the sheet: missing {sorted(set(ids) - set(got))}, extra {sorted(set(got) - set(ids))}")
    errs = [w["item_id"] for w in W if w[REV].upper() != "Y" or w[GRADE].upper() not in ("Y", "N", "U") or w[GOLD].upper() not in ("Y", "N")]
    if errs:
        raise SystemExit(f"{len(errs)} rows are not marked reviewed = Y or hold an invalid verdict, e.g. {errs[:10]}")
    byid = {w["item_id"]: w for w in W}
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        cw = csv.writer(f); cw.writerow(head + AI + [REV])
        for r in S:
            w = byid[r["item_id"]]; o = dict(r); o[GRADE] = w[GRADE].upper(); o[GOLD] = w[GOLD].upper(); o[NOTE] = w[NOTE]
            cw.writerow([o[h] for h in head] + [w[k] for k in AI] + ["Y"])
    ch1 = sum(byid[i][GRADE].upper() != byid[i]["ai_pred_correct"] for i in ids)
    ch2 = sum(byid[i][GOLD].upper() != byid[i]["ai_gold_wrong"] for i in ids)
    trans = collections.Counter(f"{byid[i]['ai_pred_correct']}->{byid[i][GRADE].upper()}" for i in ids
                                if byid[i][GRADE].upper() != byid[i]["ai_pred_correct"])
    print(f"wrote {out}: {len(ids)} rows, all reviewed. Final pred_correct "
          f"{dict(collections.Counter(byid[i][GRADE].upper() for i in ids))}, gold_wrong {dict(collections.Counter(byid[i][GOLD].upper() for i in ids))}. "
          f"Changed from the AI draft: pred_correct {ch1} of {len(ids)} {dict(trans)}; gold_wrong {ch2} of {len(ids)}.")


if __name__ == "__main__":
    {"build": build, "convert": convert}[sys.argv[1]](*sys.argv[2:])
