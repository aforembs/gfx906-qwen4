#!/usr/bin/env python3
"""Summarise a rocprofv3 SQLite result database, one line per kernel dispatch.

rocprofv3 writes archlinux/<pid>_results.db with per-dispatch counters in
rocpd_pmc_event, keyed by rocpd_info_pmc.  The tables carry a UUID suffix, so
everything here is looked up by prefix.

    rocprofv3 --pmc SQ_WAVES GRBM_GUI_ACTIVE SQ_INSTS_VALU ... -- ./build/r3_focus ...
    python3 tools/prof.py archlinux/*_results.db [kernel-substring]
"""
import glob
import re
import sqlite3
import sys


def open_db(pattern):
    paths = sorted(glob.glob(pattern))
    if not paths:
        sys.exit(f"no result db matching {pattern}")
    return sqlite3.connect(paths[-1])


def tables(cur):
    out = {}
    for (name,) in cur.execute("select name from sqlite_master where type='table'"):
        m = re.match(r"(rocpd_[a-z_]+?)_[0-9a-f]{8}_", name)
        if m:
            out[m.group(1)] = name
    return out


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    only = sys.argv[2] if len(sys.argv) > 2 else ""
    cur = open_db(sys.argv[1]).cursor()
    T = tables(cur)

    kernels = {r[0]: r[1] for r in cur.execute(
        f"select id, kernel_name from {T['rocpd_info_kernel_symbol']}")}
    pmc = {r[0]: r[1] for r in cur.execute(f"select id, name from {T['rocpd_info_pmc']}")}

    agg = {}
    for did, kid, st, en in cur.execute(
            f"select id, kernel_id, start, end from {T['rocpd_kernel_dispatch']}"):
        name = kernels.get(kid, str(kid)).split('(')[0]
        if only and only not in name:
            continue
        if st is None or en is None:
            continue
        d = agg.setdefault(name, {"n": 0, "us": 0.0, "c": {}})
        d["n"] += 1
        d["us"] += (en - st) / 1000.0
        for pid, value in cur.execute(
                f"select pmc_id, value from {T['rocpd_pmc_event']} where event_id=?", (did,)):
            nm = pmc.get(pid, str(pid))
            d["c"][nm] = d["c"].get(nm, 0) + value

    for name, d in sorted(agg.items(), key=lambda kv: -kv[1]["us"]):
        n = max(1, d["n"])
        us = d["us"] / n
        print(f"\n{name[:58]}  n={d['n']}  {us:8.1f} us/dispatch")
        c = d["c"]
        for k in sorted(c):
            print(f"    {k:26s} {c[k] / n:>14.5g}")

        # derived numbers worth having in front of you
        gui = c.get("GRBM_GUI_ACTIVE")
        waves = c.get("SQ_WAVES")
        valu = c.get("SQ_INSTS_VALU", 0)
        lds = c.get("SQ_INSTS_LDS", 0)
        salu = c.get("SQ_INSTS_SALU", 0)
        hit = c.get("TCC_HIT_sum", 0)
        miss = c.get("TCC_MISS_sum", 0)
        if waves and gui:
            print(f"    -> waves per CU-cycle       {waves / gui:>14.4g}")
        if tu := (valu + lds + salu):
            print(f"    -> issue mix VALU/LDS/SALU  {valu/tu:7.1%} {lds/tu:6.1%} {salu/tu:6.1%}")
        if hit + miss:
            print(f"    -> L2 hit rate              {hit/(hit+miss):>14.1%}")


if __name__ == "__main__":
    main()
