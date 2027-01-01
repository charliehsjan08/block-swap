"""EPR-pair fidelity against local noise, for Block SWAP and pure Telegate with full gate teleportation.

    python sweep_epr.py --quick            # small grid, under a minute
    python sweep_epr.py                    # 8 degrees, 11 x 11 grid, exact density matrices
    python sweep_epr.py --quick --shots 300   # sampled circuits with mid-circuit measurement

Both architectures use the same noise model, teleportation circuit, readout mitigation and ZNE.
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

from qft_experiment_harness import (
    build_block_swap_circuit_dd, build_test_circuit_dd, get_exact_fidelity, get_zne_mitigated_fidelity)

OUTPUT_DIR = "results_epr"
ARCHITECTURES = {"telegate": build_test_circuit_dd, "block_swap": build_block_swap_circuit_dd}
COLUMNS = ["noise", "architecture", "degree", "epr_fidelity", "noise_value",
           "raw", "raw_x3", "raw_x5", "zne"]

# Same ranges as the other sweeps: (largest value, argument name). "combined" scales all four together.
MAX_NOISE = {"1q": 0.01, "2q": 0.025, "spam": 0.025, "decoherence": 0.05}


def noise_settings(kind, value):
    """Harness arguments. `value` is the error rate, 1/T in 1/us, or the combined scale from 0 to 1."""
    rates = {k: 0.0 for k in MAX_NOISE}
    if kind == "combined":
        rates = {k: value * top for k, top in MAX_NOISE.items()}
    else:
        rates[kind] = value
    rate = rates["decoherence"]
    t_us = 1.0 / rate if rate > 0 else np.inf
    drift = (np.pi / 48) * (rate / 0.02)
    # DD only where there is a phase drift to cancel; elsewhere its pulses would just add 1Q errors.
    dd = 1.0 if kind in ("decoherence", "combined") else 0.0
    return dict(builder_kwargs={"dd_ratio": dd, "phase_drift_per_epoch": drift},
                t1_us=t_us, t2_us=t_us, err_1q=rates["1q"], err_2q=rates["2q"], spam_err=rates["spam"])


def run_point(task):
    kind, arch, degree, epr, value, shots = task
    kwargs = dict(test_degree=degree, builder_func=ARCHITECTURES[arch], epr_fidelity=epr,
                  **noise_settings(kind, value))
    if shots:
        zne, raw = get_zne_mitigated_fidelity(shots=shots, return_scales=True, **kwargs)
    else:
        zne, raw = get_exact_fidelity(**kwargs)
    return [kind, arch, degree, round(epr, 6), round(value, 6), *(f"{v:.6f}" for v in (*raw, zne))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="degree 0 only, 3 x 3 grid")
    p.add_argument("--shots", type=int, default=0, help="sample this many shots instead of the exact simulation")
    p.add_argument("--min-epr", type=float, default=0.9, help="lowest EPR fidelity (default 0.9)")
    p.add_argument("--noise", nargs="+", choices=[*MAX_NOISE, "combined"], default=[*MAX_NOISE, "combined"])
    p.add_argument("--workers", type=int, default=os.cpu_count())
    a = p.parse_args()

    degrees, steps = ([0], 3) if a.quick else (range(8), 11)
    tasks = [(kind, arch, deg, epr, value, a.shots)
             for kind in a.noise for deg in degrees for arch in ARCHITECTURES
             for value in np.linspace(0, MAX_NOISE.get(kind, 1.0), steps)
             for epr in np.linspace(a.min_epr, 1.0, steps)]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = f"{OUTPUT_DIR}/epr_sweep.csv"
    print(f"{len(tasks)} points, {a.workers} workers, {'%d shots' % a.shots if a.shots else 'exact'}")
    start = time.time()
    with ProcessPoolExecutor(a.workers) as pool, open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for i, row in enumerate(pool.map(run_point, tasks, chunksize=8), 1):
            writer.writerow(row)
            if i % 500 == 0:
                f.flush()
                print(f"{i}/{len(tasks)}  {time.time() - start:.0f} s", flush=True)
    print("wrote", path)


if __name__ == "__main__":
    main()
