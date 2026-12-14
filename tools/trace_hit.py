#!/usr/bin/env python3
"""Measured expert routing: hit rate vs slots, and the distribution, from a real trace.

`tools/expert_plan.py` models the hit-vs-slots curve from one measured anchor (6005 slots -> 0.82)
and flags that as R2, the plan's biggest statistical assumption.  This reads an actual routing trace
instead, so the curve is measured on this machine, on this model.

Where the trace comes from (Strata, the A/B engine on this box):

    # one real generation, with the engine's own routing capture
    cp strata-iq3_xx_s.json /tmp/trace.json      # add: "--dump-routing", "/tmp/routing.bin"
    .venv/bin/python -m serve.server --config /tmp/trace.json --port 8099 &
    curl -s localhost:8099/v1/chat/completions -d @prompt.json > /dev/null
    kill %1

The file is a sequence of dispatches -- int32 layer, int32 k, k int32 expert ids, k float weights --
written by the expert pool's doorbell, so it is the stream the arena actually sees (one record per
(position, layer) inside a decode, in completion order rather than layer order).

    python3 tools/trace_hit.py TRACE [--slots N,N,...]

Policies: `lru` (evict the least recently used slot) and `static` (keep the top-N (layer, expert)
pairs by request count -- the profile seed the plan starts from).  The engine's own policy is
profile + bounded adapt, which lands between the two (R14/R17).
"""
import argparse
import collections
import struct


def read_dispatches(path):
    """[(layer, [experts])] in the order the pool dispatched them."""
    blob = open(path, "rb").read()
    o, out = 0, []
    while o + 8 <= len(blob):
        layer, k = struct.unpack_from("<ii", blob, o)
        o += 8
        if k <= 0 or k > 64 or o + 8 * k > len(blob):
            break
        ids = struct.unpack_from("<%di" % k, blob, o)
        o += 8 * k
        out.append((layer, list(ids)))
    return out


def simulate_lru(stream, slots):
    """One slot holds one (layer, expert) pair; LRU over the whole request stream."""
    cash = collections.OrderedDict()
    hits = miss = 0
    for layer, ids in stream:
        for e in ids:
            key = (layer, e)
            if key in cash:
                cash.move_to_end(key)
                hits += 1
            else:
                miss += 1
                cash[key] = None
                if len(cash) > slots:
                    cash.popitem(last=False)
    return hits / max(1, hits + miss)


def simulate_static(stream, slots, counts):
    """The plan's seed: the top-`slots` pairs by total request count, never evicted."""
    keep = set(k for k, _ in collections.Counter(counts).most_common(slots))
    hits = sum(1 for layer, ids in stream for e in ids if (layer, e) in keep)
    total = sum(len(ids) for _, ids in stream)
    return hits / max(1, total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--slots", default="1500,3000,6005,12000")
    ap.add_argument("--layers", type=int, default=48)
    a = ap.parse_args()

    stream = read_dispatches(a.trace)
    counts = [k for _, ids in stream for k in ((_, e) for e in ids)] if False else None
    flat = [k for layer, ids in stream for k in [(layer, e) for e in ids]]
    total = len(flat)
    freq = collections.Counter(flat)
    print(f"trace {a.trace}: {len(stream)} dispatches, {total} (layer, expert) requests, "
          f"{len(freq)} distinct of {a.layers * 512}")
    print(f"  layers seen: {len(set(l for l, _ in stream))}, experts per dispatch: "
          f"{min(len(i) for _, i in stream)}..{max(len(i) for _, i in stream)}")
    # the distribution: what share of requests the hottest N pairs carry
    for n in (1500, 3000, 6005, 12000):
        share = sum(c for _, c in freq.most_common(n)) / total
        print(f"  top {n:5d} pairs carry {share * 100:5.1f}% of the requests")
    print(f"\n  {'slots':>6} {'lru':>7} {'static':>7}   (static = the plan's profile seed)")
    for slots in [int(x) for x in a.slots.split(",")]:
        print(f"  {slots:6d} {simulate_lru(stream, slots):7.4f} "
              f"{simulate_static(stream, slots, flat):7.4f}")


if __name__ == "__main__":
    main()
