"""Turn an SPC-format block trace (UMass Trace Repository: Financial1 / Financial2) into the LPN array
that ssdgc.workloads.Replay plays.

    python scripts/prep_spc.py <trace.spc[.bz2]> <out.npy> [--asu N] [--sector 512] [--page 4096] [--max-writes N]
                               [--meta results/trace/trace_meta.json --name fin1]

SPC trace rows (SPC Trace File Format Specification 1.0.1): ASU,LBA,Size,Opcode,Timestamp
  ASU     application specific unit = one logical volume of the traced system
  LBA     block offset inside the ASU, in sectors (--sector bytes; 512 for these traces)
  Size    bytes transferred
  Opcode  r / w
Only write rows are kept; a write of `size` bytes at byte offset LBA * sector becomes the 4 KiB pages
it touches, in order.  A page is the pair (ASU, page number); pages are renumbered by first appearance
(0, 1, 2 ...) so the footprint is dense.  --asu keeps one volume only.  The device folds the numbers
with `lpn % U` (scripts/eval_trace.py).
--meta adds one entry (records, write records, page writes, footprint) to a small JSON file under --name.
The traces themselves are NOT included in this repository; the README says where they come from.
"""
from __future__ import annotations

import argparse
import bz2
import json
import os

import numpy as np


def convert(rows, page=4096, sector=512, asu=None, max_writes=None):
    remap: dict[tuple[int, int], int] = {}
    out = []
    for r in rows:
        if len(r) < 5 or r[3].strip().lower() != "w":
            continue
        a, lba, size = int(r[0]), int(r[1]), int(r[2])
        if size <= 0 or (asu is not None and a != asu):
            continue
        off = lba * sector
        for p in range(off // page, (off + size - 1) // page + 1):
            out.append(remap.setdefault((a, p), len(remap)))
            if max_writes and len(out) >= max_writes:
                return np.array(out, dtype=np.int64), len(remap)
    return np.array(out, dtype=np.int64), len(remap)


def counted(rows, cnt, asu):
    """Pass the rows through, counting all records and the write records (of the chosen volume)."""
    for r in rows:
        if len(r) >= 5:
            cnt["records"] += 1
            if r[3].strip().lower() == "w" and (asu is None or int(r[0]) == asu):
                cnt["write_records"] += 1
        yield r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("out")
    ap.add_argument("--asu", type=int, default=-1, help="keep this volume only (-1 = all volumes, in trace order)")
    ap.add_argument("--sector", type=int, default=512)
    ap.add_argument("--page", type=int, default=4096)
    ap.add_argument("--max-writes", type=int, default=0)
    ap.add_argument("--meta", default="", help="JSON file that collects the counts of every converted trace")
    ap.add_argument("--name", default="", help="key in --meta (default: the output file name)")
    a = ap.parse_args()
    asu = None if a.asu < 0 else a.asu
    cnt = {"records": 0, "write_records": 0}
    op = bz2.open if a.trace.endswith(".bz2") else open
    with op(a.trace, "rt") as fh:
        lpns, footprint = convert(counted((ln.split(",") for ln in fh), cnt, asu), a.page, a.sector, asu, a.max_writes or None)
    np.save(a.out, lpns)
    print(f"{len(lpns)} page writes, footprint {footprint} pages -> {a.out}")
    if a.meta:
        meta = json.load(open(a.meta)) if os.path.exists(a.meta) else {}
        name = a.name or os.path.splitext(os.path.basename(a.out))[0]
        meta[name] = dict(source=os.path.basename(a.trace), asu=a.asu, page=a.page, sector=a.sector, records=cnt["records"],
                          write_records=cnt["write_records"], page_writes=int(len(lpns)), footprint_pages=int(footprint))
        json.dump(meta, open(a.meta, "w"), indent=1)


if __name__ == "__main__":
    main()
