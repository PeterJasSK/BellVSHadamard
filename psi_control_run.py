#!/usr/bin/env python3
"""
psi_control_run.py  —  Phi+ versus Psi+ versus Hadamard on the same pairs, in one job.

After discarding forbidden outcomes, the bias of a pair follows exactly from the biases b1, b2 of
its two qubits (b = p1 - 0.5, r = fraction discarded):

    Phi+ (keep 00, 11):  (b1 + b2) / (2 (1 - r))
    Psi+ (keep 01, 10):  (b1 - b2) / (2 (1 - r)),  bit taken from the first qubit

Equal biases add up in Phi+ and cancel in Psi+, but b1 and b2 must be measured in each circuit:
the X gate may change them. Psi+ is Phi+ with an X on the second qubit before the CNOT. After
transpilation both circuits have the same physical gates and differ only in virtual RZ phases.

    prep00, prep01, prep10, prep11    readout matrix of each pair
    phi, psi                          the two Bell states
    h_all                             the Hadamard generator, every qubit measured

    python psi_control_run.py dry    <repeat run directory>          local simulation, no QPU
    python psi_control_run.py plan   <repeat run directory>          checks and estimate, no job
    python psi_control_run.py run    <repeat run directory> --live   REAL RUN, about 95 s of QPU time
    python psi_control_run.py resume <run directory>                 fetch a submitted job
    python psi_control_run.py analyse <run directory>                summary.json
    python psi_control_run.py estimate                               Psi+ from the stored Phi+ data
"""

import argparse
import glob
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

import followup_run as fr
import qrng_bell_pairs as bell
import repeat_run as rr
from readout_pair_bias import outcomes

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "qrng_output", "psi_control")
PREP = ["prep00", "prep01", "prep10", "prep11"]
NAMES = PREP + ["phi", "psi", "h_all"]
SHOTS = 50_000
SEC_PER_SHOT = 106 / 400_000             # the follow-up jobs: 8 circuits x 50,000 shots = 106 s


def circuit(name, n_paired, n_all):
    if name not in ("phi", "psi"):
        return fr.circuit(name, n_paired, n_all)
    qc = QuantumCircuit(n_paired, n_paired)
    first, second = range(0, n_paired, 2), range(1, n_paired, 2)
    if name == "psi":
        qc.x(second)
    qc.h(first)
    qc.cx(first, second)
    qc.measure(range(n_paired), range(n_paired))
    return qc


def transpile(backend, paired, others):
    out, physical = [], {}
    for name in NAMES:
        layout = paired + (others if name == "h_all" else [])
        pm = generate_preset_pass_manager(optimization_level=1, backend=backend,
                                          initial_layout=layout)
        qc = pm.run(circuit(name, len(paired), len(paired) + len(others)))
        measured = [None] * qc.num_clbits
        for i in qc.data:
            if i.operation.name == "measure":
                measured[qc.find_bit(i.clbits[0]).index] = qc.find_bit(i.qubits[0]).index
        if measured != layout:
            raise RuntimeError(f"{name}: qubits were moved by the transpiler")
        physical[name] = [(i.operation.name, tuple(qc.find_bit(q).index for q in i.qubits))
                          for i in qc.data if i.operation.name in ("sx", "x", "cz")]
        out.append(qc)
    k = len(paired) // 2
    if sorted(physical["phi"]) != sorted(physical["psi"]) or len(physical["phi"]) != 4 * k:
        raise RuntimeError("phi and psi do not have the same physical gates")
    return out


def pair_bias(p, state):
    """Signed bias of the output bit after discard. p: pairs x (00, 01, 10, 11)."""
    zero, one = (0, 3) if state == "phi" else (1, 2)
    return p[:, one] / (p[:, zero] + p[:, one]) - 0.5


def stat(x):
    x = np.asarray(x)
    pick = np.random.default_rng(0).integers(0, len(x), (10_000, len(x)))
    low, high = np.percentile(x[pick].mean(1), [2.5, 97.5])
    return {"mean": float(x.mean()), "low95": float(low), "high95": float(high)}


def analyse(out):
    with open(os.path.join(out, "manifest.json")) as f:
        m = json.load(f)
    k = len(m["pairs"])
    p = {name: outcomes(out, name, k) for name in NAMES}
    readout = np.stack([p[name] for name in PREP], axis=2)
    res = {"backend": m["backend"], "dry_run": m["dry_run"], "pairs": k,
           "quantum_seconds": m.get("quantum_seconds"),
           "discarded": {"phi": float((p["phi"][:, 1] + p["phi"][:, 2]).mean()),
                         "psi": float((p["psi"][:, 0] + p["psi"][:, 3]).mean())}}
    for label, data in (("measured", p),
                        ("corrected", {n: np.linalg.solve(readout, p[n][:, :, None])[:, :, 0]
                                       for n in ("phi", "psi", "h_all")})):
        phi, psi = pair_bias(data["phi"], "phi"), pair_bias(data["psi"], "psi")
        h = data["h_all"]
        had = np.stack([h[:, 2] + h[:, 3], h[:, 1] + h[:, 3]], axis=1) - 0.5
        size = {"phi": abs(phi), "psi": abs(psi), "hadamard": abs(had).mean(1)}
        res[label] = {"size of bias": {n: stat(v) for n, v in size.items()},
                      "signed bias": {"phi": stat(phi), "psi": stat(psi), "hadamard": stat(had.mean(1))},
                      "difference of sizes": {"phi - hadamard": stat(size["phi"] - size["hadamard"]),
                                              "psi - hadamard": stat(size["psi"] - size["hadamard"]),
                                              "phi - psi": stat(size["phi"] - size["psi"])},
                      "qubit bias": {f"{n} {w}": stat(data[n][:, a] + data[n][:, 3] - 0.5)
                                     for n in ("phi", "psi") for w, a in (("first", 2), ("second", 1))}}
    rr.write_json(os.path.join(out, "summary.json"), res)
    print(f"{m['backend']}, {k} pairs" + "  (DRY RUN: simulated, not a result)" * m["dry_run"])
    print(f"discarded: phi {res['discarded']['phi']:.4f}, psi {res['discarded']['psi']:.4f}")
    for label in ("measured", "corrected"):
        for part, rows in res[label].items():
            for n, v in rows.items():
                print(f"{label:10s}{part:21s}{n:16s}{v['mean']:9.4f}  95% {v['low95']:.4f} to {v['high95']:.4f}")


def estimate():
    """What Psi+ would give if b1 and b2 were the same as in the stored Phi+ circuit."""
    for d in sorted(glob.glob(os.path.join(fr.ROOT, "ibm_*"))):
        with open(os.path.join(d, "manifest.json")) as f:
            m = json.load(f)
        p = outcomes(d, "bell", len(m["pairs"]))
        b1, b2, keep = p[:, 2] + p[:, 3] - 0.5, p[:, 1] + p[:, 3] - 0.5, p[:, 0] + p[:, 3]
        phi = pair_bias(p, "phi")
        assert np.allclose(phi, (b1 + b2) / (2 * keep))
        print(f"{m['backend']:14s} mean size: Phi+ measured {abs(phi).mean():.4f}, "
              f"Psi+ estimate {abs((b1 - b2) / (2 * keep)).mean():.4f}")


def finish(job, m, out, backend):
    for name, r in zip(NAMES, job.result()):
        rr.write_json(os.path.join(out, f"{name}_raw.json"),
                      {"run": {"circuit": name, "backend": m["backend"], "pairs_used": m["pairs"],
                               "other_qubits": m["others"], "job_id": m["job_id"]},
                       "raw_measurements": list(r.data.values())[0].get_bitstrings()})
    if not m["dry_run"]:
        rr.refresh(backend, False)
        rr.save_calibration(backend, os.path.join(out, "calibration_after.json"))
        m.update(quantum_seconds=bell.qpu_seconds(job), metrics=bell._safe(job.metrics))
    m["finished"] = datetime.now(timezone.utc).isoformat()
    rr.write_json(os.path.join(out, "manifest.json"), m)
    analyse(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["dry", "plan", "run", "resume", "analyse", "estimate"])
    ap.add_argument("directory", nargs="?")
    ap.add_argument("--live", action="store_true", help="required for run")
    ap.add_argument("--shots", type=int)
    a = ap.parse_args()
    if a.command == "estimate":
        return estimate()
    if not a.directory:
        ap.error("a directory is needed")
    if a.command == "run" and not a.live:
        ap.error("run uses real QPU time; add --live to confirm")
    d = os.path.abspath(a.directory)
    if a.command == "analyse":
        return analyse(d)
    if a.command == "resume":
        with open(os.path.join(d, "manifest.json")) as f:
            m = json.load(f)
        service = QiskitRuntimeService()
        return finish(service.job(m["job_id"]), m, d, service.backend(m["backend"]))

    name, paired, others = fr.layout_of(d)
    dry = a.command == "dry"
    shots = a.shots or (400 if dry else SHOTS)
    if dry:
        from qiskit_aer import AerSimulator
        from qiskit_ibm_runtime.fake_provider import FakeFez
        backend = FakeFez()
        mode = AerSimulator.from_backend(backend, method="matrix_product_state")
    else:
        service = QiskitRuntimeService()
        backend = mode = service.backend(name)
        rr.refresh(backend, False)
        props = backend.properties()
        poor = [q for q in paired if not bell.qubit_is_good(props, q)]
        print(f"paired qubits outside the thresholds today: {poor or 'none'}")
        left = service.usage().get("usage_remaining_seconds")
        need = len(NAMES) * shots * SEC_PER_SHOT
        print(f"about {need:.0f} s of QPU time, quota left {left} s")
        if left is not None and left < need:
            sys.exit("Not enough QPU quota.")
    isa = transpile(backend, paired, others)
    print(f"{backend.name}: {len(paired) // 2} pairs, {len(NAMES)} circuits x {shots:,} shots")
    if a.command == "plan":
        return print("Circuits are as expected. Nothing was submitted.")

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = os.path.join(ROOT, f"{'dry_' if dry else ''}{backend.name}_{ts}")
    os.makedirs(out)
    if not dry:
        rr.save_calibration(backend, os.path.join(out, "calibration_before.json"))
    job = Sampler(mode=mode).run(isa, shots=shots)
    m = {"backend": backend.name, "timestamp": ts, "dry_run": dry, "shots": shots,
         "source": os.path.relpath(d, HERE), "circuits": NAMES, "job_id": job.job_id(),
         "pairs": [list(q) for q in zip(paired[::2], paired[1::2])], "others": others}
    rr.write_json(os.path.join(out, "manifest.json"), m)
    print(f"job {job.job_id()} -> {out}")
    finish(job, m, out, backend)


if __name__ == "__main__":
    main()
