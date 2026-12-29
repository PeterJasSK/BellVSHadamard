#!/usr/bin/env python3
"""
refactor3_analysis.py  —  recalculations of the third review round. No QPU time.

    python refactor3_analysis.py tests        next-bit and Markov tests against a baseline from the
                                              same test bits, chi-square test of the transitions
    python refactor3_analysis.py control      is the full-stream chi-square result of the raw
                                              Hadamard/Fez stream caused by unequal qubit biases?
    python refactor3_analysis.py templates    non-overlapping templates below the NIST limit
    python refactor3_analysis.py matching     greedy versus maximum matching
    python refactor3_analysis.py calibration  July calibration history of Fez (reads IBM records)

"tests" and "control" need the *.bits files: python refactor2_analysis.py bits
Writes to qrng_output/refactor3/. "tests" also updates the JSON files of paper_analysis.py.
"""

import glob
import itertools
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np

import paper_analysis as pa
import qrng_compare as qc
import refactor2_analysis as r2
import repeat_analysis as ra

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "qrng_output", "refactor3")
ORDERS = (1, 2, 4)


def save(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1)


def bits(stream):
    return np.fromfile(os.path.join(pa.OUT, stream + ".bits"), np.uint8) - 48


def one_stream(stream):
    a = bits(stream)
    return stream, pa.tests(a), {o: qc.transition_chi2(a, o) for o in ORDERS}


def tests():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with ProcessPoolExecutor(6) as pool:
        res = list(pool.map(one_stream, r2.STREAMS))
    out = {}
    for stream, new, full in res:
        key, part = stream.rsplit("_", 1)
        path = os.path.join(pa.OUT, key + ".json")
        with open(path) as f:
            stored = json.load(f)
        old = stored[part]
        new = json.loads(json.dumps(new))
        for w, v in old["next_bit"].items():
            for k in ("accuracy", "auc"):
                if abs(v[k] - new["next_bit"][w][k]) > 1e-9:
                    raise RuntimeError(f"{stream}: stored {k} is not reproduced")
        out[stream] = {"next_bit": new["next_bit"], "next_bit_verdict": new["next_bit_verdict"],
                       "markov_excess": new["markov_excess"], "markov_verdict": new["markov_verdict"],
                       "chi2_1e6": new["transition_chi2"], "chi2_full": full}
        stored[part] = new
        with open(path, "w") as f:
            json.dump(stored, f, indent=1)
    save("tests.json", out)
    print("next bit, W = 16: accuracy, baseline, difference, AUC | Markov excess, orders 1, 2, 4")
    for s, r in out.items():
        n = r["next_bit"]["16"]
        print(f"{s:27s}{n['accuracy']:8.4f}{n['baseline']:8.4f}{n['accuracy'] - n['baseline']:9.4f}"
              f"{n['auc']:8.4f} |" + "".join(f"{v:9.4f}" for v in r["markov_excess"].values())
              + f"  {r['next_bit_verdict']} {r['markov_verdict']}")
    worst = max(abs(n["accuracy"] - n["baseline"]) for r in out.values() for n in r["next_bit"].values())
    print(f"largest |accuracy - baseline| over all windows: {worst:.4f}")
    for name in ("chi2_1e6", "chi2_full"):
        p = [v["p_value"] for r in out.values() for v in r[name].values()]
        print(f"\n{name}: chi2 (p) for orders 1, 2, 4; smallest p {min(p):.2g}, "
              f"times {len(p)} tests {min(1, min(p) * len(p)):.2g}")
        for s, r in out.items():
            print(f"{s:27s}" + "".join(f"{v['chi2']:8.1f} ({v['p_value']:.4f})" for v in r[name].values()))


def simulate(args):
    p, shots, seed = args
    x = (np.random.default_rng(seed).random((shots, len(p)), np.float32) < p).ravel()
    return qc.transition_chi2(x, 4)["chi2"]


def control():
    _, x = pa.load("noise_fez")
    seen = qc.transition_chi2(x.ravel(), 4)
    p = x.mean(0).astype(np.float32)
    with ProcessPoolExecutor(5) as pool:
        sim = np.array(list(pool.map(simulate, [(p, len(x), s) for s in range(400)])))
    res = {"observed": seen, "simulations": len(sim), "simulated_mean": sim.mean(),
           "simulated_max": sim.max(), "simulated_at_least_observed": int((sim >= seen["chi2"]).sum()),
           "parts": {}}
    for i, half in enumerate(np.array_split(x, 2), 1):
        res["parts"][f"july fez, half {i}"] = qc.transition_chi2(half.ravel(), 4)
    for d in sorted(glob.glob(os.path.join(HERE, "qrng_output", "repeat", "ibm_*"))):
        name = os.path.basename(d).split("_")[1]
        res["parts"][f"december {name}"] = qc.transition_chi2(ra.load(d, "noise")[1].ravel(), 4)
    save("control.json", res)
    print(json.dumps(res, indent=1))


def templates():
    with open(os.path.join(OUT, "templates.csv"), "w") as out:
        out.write("stream,template_index,passed,sequences,limit,uniformity_p,fails\n")
        for s in r2.STREAMS:
            with open(os.path.join(r2.REPORTS, f"sts_{s}_short.txt")) as f:
                rows = r2.parse(f.read())["NonOverlappingTemplate"]
            k = rows[0][3]
            limit = k * (0.99 - 3 * math.sqrt(0.99 * 0.01 / k))
            low = [i for i, r in enumerate(rows, 1) if r[2] < limit]
            uneven = [i for i, r in enumerate(rows, 1) if r[1] is not None and r[1] < 1e-4]
            for i in sorted({*low, *uneven}):
                r = rows[i - 1]
                why = " and ".join(["proportion"] * (i in low) + ["uniformity"] * (i in uneven))
                out.write(f"{s},{i},{r[2]},{k},{limit:.2f},{r[1]},{why}\n")
            print(f"{s:27s} limit {limit:6.2f}/{k}  proportion fails {len(low):3d}  uniformity fails "
                  f"{len(uneven):3d}  both criteria met {len(rows) - len({*low, *uneven})}/{len(rows)}")


def matching():
    """Fez: July calibration. Marrakesh: the July run log gives 91 healthy couplers but not which
    ones, so every choice that is consistent with the stored greedy result is tried."""
    import networkx as nx
    from qiskit_ibm_runtime.fake_provider import FakeFez

    def largest(edges):
        return len(nx.max_weight_matching(nx.Graph([tuple(e) for e in edges]), maxcardinality=True))

    couplers = {frozenset(e) for e in FakeFez().coupling_map.get_edges()}     # same map on all r2
    res = {}
    for name, count in (("fez", 103), ("marrakesh", 91)):
        healthy = set(pa.load(f"noise_{name}")[0]["qubits_used"])
        pairs = {frozenset(p) for p in pa.load(f"bell_{name}")[0]["pairs_used"]}
        inside = {e for e in couplers if e <= healthy}
        if name == "fez":
            with open(os.path.join(HERE, "qrng_output", "repeat", "july_calibration",
                                   "ibm_fez_20260707.json")) as f:
                gates = json.load(f)["properties"]["gates"]
            err = {frozenset(g["qubits"]): x["value"] for g in gates if g["gate"] == "cz"
                   for x in g["parameters"] if x["name"] == "gate_error"}
            good = {e for e in inside if err[e] <= 0.02}
            assert len(good) == count
            sizes = [largest(good)]
        else:
            matched = set().union(*pairs)
            # greedy would have taken a healthy coupler between two unmatched qubits
            removed = {e for e in inside if not e & matched}
            free = sorted(inside - pairs - removed, key=sorted)
            sizes = [largest(inside - removed - set(c)) for c in
                     itertools.combinations(free, len(inside) - count - len(removed))]
        res[name] = {"greedy": len(pairs), "maximum_low": min(sizes), "maximum_high": max(sizes),
                     "cases": len(sizes)}
    save("matching.json", res)
    print(res)


def calibration():
    from qiskit_ibm_runtime import QiskitRuntimeService
    import repeat_run as rr
    backend = QiskitRuntimeService().backend("ibm_fez")
    low, high = (datetime(2026, 7, 7, 11, m, tzinfo=timezone.utc) for m in (35, 55))

    def stamp(t):
        return backend.properties(datetime=t).last_update_date.astimezone(timezone.utc)
    first, last = stamp(low), stamp(high)
    while high - low > timedelta(seconds=10):              # when does IBM start to return the new one
        mid = low + (high - low) / 2
        low, high = (mid, high) if stamp(mid) == first else (low, mid)
    path = os.path.join(rr.ROOT, "july_calibration", "ibm_fez_20260707_1155.json")
    rr.save_calibration(backend, path, datetime(2026, 7, 7, 11, 55, tzinfo=timezone.utc))
    res = {"record_before": first.isoformat(), "record_after": last.isoformat(),
           "new_record_returned_from": high.isoformat()}
    save("calibration.json", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    commands = {f.__name__: f for f in (tests, control, templates, matching, calibration)}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    os.makedirs(OUT, exist_ok=True)
    commands[sys.argv[1]]()
