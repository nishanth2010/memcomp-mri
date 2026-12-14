#!/usr/bin/env python3
"""Collects vivado_reports/<tag>/ (synth_ooc.tcl) into vivado_reports/summary.md and summary.csv:
LUT, FF, BRAM36, URAM, DSP (used and % of the part), WNS, Fmax, total / dynamic power."""
import csv
import os
import re
import sys

ROWS = [("LUT", r"CLB LUTs\*?"), ("FF", r"CLB Registers"), ("BRAM36", r"Block RAM Tile"), ("URAM", r"URAM"),
        ("DSP", r"DSPs")]


def util(path):
    out = {}
    if not os.path.exists(path):
        return out
    txt = open(path).read()
    for name, pat in ROWS:
        m = re.search(r"^\|\s*" + pat + r"\s*\|\s*([\d.]+)\s*\|.*?\|\s*([\d.]+)\s*\|\s*([<\d.]+)\s*\|\s*$", txt, re.M)
        if m:
            out[name] = float(m.group(1))
            out[name + "_pct"] = m.group(3)
    return out


def power(path):
    if not os.path.exists(path):
        return {}
    txt = open(path).read()
    out = {}
    for key, pat in (("P_total_W", r"Total On-Chip Power \(W\)\s*\|\s*([\d.]+)"), ("P_dyn_W", r"Dynamic \(W\)\s*\|\s*([\d.]+)")):
        m = re.search(pat, txt)
        if m:
            out[key] = float(m.group(1))
    return out


def main(root):
    rows = []
    for tag in sorted(os.listdir(root)):
        d = os.path.join(root, tag)
        s = os.path.join(d, "summary.txt")
        if not os.path.isfile(s):
            continue
        kv = dict(l.rstrip("\n").split(" ", 1) for l in open(s) if " " in l)
        r = dict(tag=tag, part=kv.get("part"), generics=kv.get("generics"), implemented=kv.get("implemented"))
        r.update(util(os.path.join(d, "utilization.rpt")))
        r.update(power(os.path.join(d, "power.rpt")))
        try:
            clk, wns = float(kv["clock_ns"]), float(kv["wns_ns"])
            r["WNS_ns"] = wns
            r["Fmax_MHz"] = round(1000.0 / (clk - wns), 1)
        except (KeyError, ValueError):
            pass
        rows.append(r)
    keys = ["tag", "part", "generics", "implemented", "LUT", "LUT_pct", "FF", "FF_pct", "BRAM36", "BRAM36_pct", "URAM",
            "URAM_pct", "DSP", "DSP_pct", "WNS_ns", "Fmax_MHz", "P_total_W", "P_dyn_W"]
    with open(os.path.join(root, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(root, "summary.md"), "w") as fh:
        fh.write("| config | LUT | FF | BRAM36 | URAM | DSP | WNS ns | Fmax MHz | P total W | P dyn W |\n")
        fh.write("|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            c = lambda k: f"{r[k]:.0f} ({r.get(k + '_pct', '?')}%)" if k in r else "-"
            fh.write(f"| {r['tag']}{'' if r.get('implemented') == '1' else ' (synth only)'} | {c('LUT')} | {c('FF')} | "
                     f"{c('BRAM36')} | {c('URAM')} | {c('DSP')} | {r.get('WNS_ns', '-')} | {r.get('Fmax_MHz', '-')} | "
                     f"{r.get('P_total_W', '-')} | {r.get('P_dyn_W', '-')} |\n")
    print(open(os.path.join(root, "summary.md")).read())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "vivado_reports")
