#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helper for the manual check (no effect on any result; 2026-11-17). Converts the blinded sheet to an Excel file that
is easy to grade, and converts the graded Excel file back to the CSV that gt_sensitivity.py reads. Opening the CSV
directly in Excel can turn some item ids into numbers (e.g. '12e4567890'), which would lose those grades.

  python sheet_xlsx.py to-xlsx   --out analysis/gt_v2     # writes manual_sheet.xlsx
  python sheet_xlsx.py from-xlsx --out analysis/gt_v2     # reads manual_sheet.xlsx, writes manual_sheet_graded.csv

The Excel file has the item id stored as text, wrapped text, fixed column widths, a frozen header row, and drop-down
lists (Y/N/U and Y/N) in the two grading columns. from-xlsx checks that every item of the sheet is present exactly once
and prints how many rows carry each grade."""
import argparse
import collections
import csv
import os
import sys

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

WIDTH = {"item_id": 12, "db_id": 16, "question": 40, "evidence": 30, "gold_sql": 55, "pred_sql": 55, "gold_result": 40,
         "pred_result": 40, "pred_correct (Y/N/U)": 14, "gold_wrong (Y/N)": 12, "note": 30}
GRADE, GOLD = "pred_correct (Y/N/U)", "gold_wrong (Y/N)"


def to_xlsx(a):
    src = os.path.join(a.out, "manual_sheet.csv"); dst = os.path.join(a.out, "manual_sheet.xlsx")
    if os.path.exists(dst) and not a.force:
        raise SystemExit(f"{dst} exists; it may already hold grades. Use --force to overwrite it.")
    rows = list(csv.reader(open(src, encoding="utf-8-sig")))
    wb = Workbook(); ws = wb.active; ws.title = "grading"
    for r in rows:
        ws.append(r)
    head = rows[0]
    for j, name in enumerate(head, 1):
        col = ws.cell(1, j).column_letter
        ws.column_dimensions[col].width = WIDTH.get(name, 20)
        for i in range(1, len(rows) + 1):
            c = ws.cell(i, j); c.alignment = Alignment(wrap_text=True, vertical="top")
            if name == "item_id":
                c.number_format = "@"
        ws.cell(1, j).font = Font(bold=True)
        if name in (GRADE, GOLD):
            dv = DataValidation(type="list", formula1='"Y,N,U"' if name == GRADE else '"Y,N"', allow_blank=True)
            ws.add_data_validation(dv); dv.add(f"{col}2:{col}{len(rows)}")
            for i in range(2, len(rows) + 1):
                ws.cell(i, j).fill = PatternFill("solid", fgColor="FFF9EEDA")
    ws.freeze_panes = "C2"
    wb.save(dst)
    print(f"wrote {dst}: {len(rows) - 1} items. Grade the two shaded columns, save as .xlsx (same name), then run from-xlsx.")


def from_xlsx(a):
    src = os.path.join(a.out, "manual_sheet.xlsx"); dst = os.path.join(a.out, "manual_sheet_graded.csv")
    sheet = list(csv.reader(open(os.path.join(a.out, "manual_sheet.csv"), encoding="utf-8-sig")))
    head, ids = sheet[0], [r[0] for r in sheet[1:]]
    ws = load_workbook(src, read_only=True, data_only=True).worksheets[0]
    rows = [["" if v is None else str(v).strip() for v in r] for r in ws.iter_rows(values_only=True)]
    if [h.strip() for h in rows[0][:len(head)]] != head:
        raise SystemExit(f"the header row of {src} differs from the sheet's; do not rename or move columns")
    got = [r[0] for r in rows[1:] if any(r)]
    dup = [k for k, n in collections.Counter(got).items() if n > 1]
    missing = sorted(set(ids) - set(got)); extra = sorted(set(got) - set(ids))
    if dup or missing or extra:
        raise SystemExit(f"item ids do not match the sheet: missing {missing}, unknown {extra}, duplicated {dup}")
    g, w = head.index(GRADE), head.index(GOLD)
    with open(dst, "w", newline="", encoding="utf-8-sig") as f:
        cw = csv.writer(f); cw.writerow(head)
        for r in rows[1:]:
            if any(r):
                r = (r + [""] * len(head))[:len(head)]; r[g] = r[g].upper(); r[w] = r[w].upper(); cw.writerow(r)
    rr = [r for r in rows[1:] if any(r)]
    pc = collections.Counter((r[g] if g < len(r) else "").upper() or "(blank)" for r in rr)
    gw = collections.Counter((r[w] if w < len(r) else "").upper() or "(blank)" for r in rr)
    print(f"wrote {dst}: {len(rr)} items; pred_correct {dict(pc)}; gold_wrong {dict(gw)}")
    if pc.get("(blank)") or set(pc) - {"Y", "N", "U", "(blank)"}:
        print("WARNING: some rows are blank or hold a value other than Y/N/U; blank rows count as unsure. Fill them before the analysis.")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["to-xlsx", "from-xlsx"])
    ap.add_argument("--out", default="analysis/gt_v2"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"to-xlsx": to_xlsx, "from-xlsx": from_xlsx}[a.cmd](a)


if __name__ == "__main__":
    main()
