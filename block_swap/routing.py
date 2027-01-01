"""Block SWAP routing for a distributed QFT.

Each chip holds `block_size` data qubits. When two blocks meet, every facing pair (a, b) does
one remote controlled-phase and one remote SWAP. After the SWAP, the remaining controlled-phase
gates between the two blocks act on qubits that share a chip, so they are local.
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFT
from qiskit.quantum_info import random_statevector, state_fidelity


def pipeline_schedule(n_chips):
    """Return a list of steps; each step is a list of operations that can run in parallel.

    ("LOCAL", chip)   : QFT inside the block that currently sits on `chip`
    ("BRIDGE", chip)  : the blocks on `chip` and `chip + 1` interact and swap places
    """
    tasks = [["LOCAL"] + ["BRIDGE"] * (n_chips - 1 - i) for i in range(n_chips)]
    chip_of = list(range(n_chips))    # data block -> chip
    block_on = list(range(n_chips))   # chip -> data block
    schedule = []
    while any(tasks):
        busy, step = set(), []
        for block in range(n_chips):
            if not tasks[block]:
                continue
            chip = chip_of[block]
            if tasks[block][0] == "LOCAL":
                if chip == 0 and chip not in busy:
                    busy.add(chip)
                    step.append(("LOCAL", chip))
                    tasks[block].pop(0)
            elif chip not in busy and chip + 1 not in busy:
                busy.update((chip, chip + 1))
                step.append(("BRIDGE", chip))
                tasks[block].pop(0)
                other = block_on[chip + 1]
                block_on[chip], block_on[chip + 1] = other, block
                chip_of[block], chip_of[other] = chip + 1, chip
        if not step:
            raise RuntimeError("the schedule is stuck")
        schedule.append(step)
    return schedule


def block_swap_qft(n_chips=2, block_size=4):
    """Build the routed QFT. Returns (circuit, remote), where remote counts cross-chip CP and SWAP gates.

    Cross-chip gates appear as plain `cp` and `swap` gates; on hardware each one has to be
    executed through the quantum link (for example with gate teleportation).
    """
    m, n = block_size, n_chips * block_size
    qc = QuantumCircuit(n, name=f"block_swap_qft_{n_chips}x{m}")
    logical = list(range(n))          # physical position -> logical qubit
    remote = {"cp": 0, "swap": 0}

    def cp(a, b):
        qc.cp(np.pi / 2 ** abs(logical[a] - logical[b]), a, b)
        remote["cp"] += a // m != b // m

    def swap(a, b):
        qc.swap(a, b)
        logical[a], logical[b] = logical[b], logical[a]
        remote["swap"] += a // m != b // m

    for step in pipeline_schedule(n_chips):
        for kind, chip in step:
            left = [chip * m + i for i in range(m)]
            if kind == "LOCAL":
                for i in range(m):
                    qc.h(left[i])
                    for j in range(i + 1, m):
                        cp(left[j], left[i])
                continue
            right = [q + m for q in left]
            for i in range(m):
                cp(left[i], right[i])
                swap(left[i], right[i])
                for j in range(i + 1, m):
                    cp(right[i], right[j])
                    cp(left[i], left[j])
        qc.barrier()

    # Blocks end up in reversed order; reverse the qubits inside each chip (local SWAPs).
    for chip in range(n_chips):
        for i in range(m // 2):
            swap(chip * m + i, chip * m + m - 1 - i)
    return qc, remote


def verify(n_chips=2, block_size=4, seed=None):
    """Fidelity between the routed circuit and the textbook QFT on a random state (noiseless)."""
    qc, _ = block_swap_qft(n_chips, block_size)
    state = random_statevector(2 ** qc.num_qubits, seed=seed)
    exact = QFT(qc.num_qubits, do_swaps=True).reverse_bits()
    return float(state_fidelity(state.evolve(exact), state.evolve(qc)))
