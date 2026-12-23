"""Parse Kenneth French Data Library CSVs (stacked blocks) into one parquet per block.

Usage: python -I parse_french.py <raw_dir> <out_dir>
Missing codes -99.99 and -999 -> NaN. Returns are kept in percent, as published.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
inventory = []


def slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s.strip()).strip("_")


for f in sorted(raw.glob("*.csv")):
    lines = f.read_text(errors="replace").replace("\r", "").split("\n")
    title, header, rows, blocks = None, None, [], []

    def flush():
        if header is not None and rows:
            blocks.append((title or "main", header, list(rows)))

    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith(","):                       # header row
            flush(); rows = []
            header = [c.strip() for c in s.split(",")[1:]]
        elif re.match(r"^\d{4,8}\s*,", s):          # data row
            if header is not None:
                rows.append([c.strip() for c in s.split(",")])
        else:                                       # free-text title / note
            if header is not None and rows:
                flush(); header, rows = None, []
            title = s
    flush()

    for bi, (t, hdr, rws) in enumerate(blocks):
        df = pd.DataFrame([r[1:len(hdr) + 1] for r in rws], columns=hdr,
                          index=[r[0] for r in rws]).apply(pd.to_numeric, errors="coerce")
        df = df.mask(df.isin([-99.99, -999.0]) | (df <= -99.99))
        k = len(df.index[0])
        freq = {8: "D", 6: "M", 4: "A"}[k]
        fmt = {8: "%Y%m%d", 6: "%Y%m", 4: "%Y"}[k]
        df.index = pd.to_datetime(df.index, format=fmt)
        df.index.name = "date"
        name = f"{f.stem}__b{bi:02d}_{slug(t)[:40]}__{freq}"
        df.to_parquet(out / f"{name}.parquet")
        inventory.append(dict(file=f.name, block=t, freq=freq, rows=len(df), cols=df.shape[1],
                              start=df.index[0].date(), end=df.index[-1].date(),
                              nan_frac=round(float(df.isna().mean().mean()), 4),
                              out=f"{name}.parquet"))

inv = pd.DataFrame(inventory)
inv.to_csv(out / "_inventory.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 70, "display.max_rows", 200)
print(inv.drop(columns="out").to_string())
