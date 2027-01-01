# Block SWAP: routing a QFT across several quantum chips

A QFT needs a controlled-phase (CP) gate between every pair of qubits. When it is split over several QPUs, most of these gates cross a chip boundary, and each crossing costs entanglement.

Block SWAP does one remote CP and one remote SWAP for each facing pair of qubits. After the SWAP, the remaining CP gates between the two blocks are local.

![Which gates are remote, and the number of cross-chip CX gates](assets/overview.png)

With `m` data qubits per chip, each chip pair needs `5m` cross-chip CX gates, compared with `2m²` when every CP is teleported. This is an improvement for `m ≥ 3`.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/charliehsjan08/block-swap.git
cd block-swap
pip install -r requirements.txt
```

## Use the router

Run these from the repository root.

```bash
python -m block_swap verify --chips 3 --block-size 4    # compare with the textbook QFT
python -m block_swap cost   --chips 3 --block-size 4    # count cross-chip CX gates
python -m block_swap export --chips 2 --block-size 4 -o qft8.qasm
```

Expected output of the first two commands:

```
3 chips x 4 qubits: fidelity = 1.000000000000
3 chips x 4 qubits: direct = 96 remote CX, Block SWAP = 60 remote CX
```

| Option | Meaning | Default |
|---|---|---|
| `--chips` | number of QPUs (at least 2) | 2 |
| `--block-size` | data qubits per QPU, `m` | 4 |
| `--seed` | random input state (`verify` only) | 0 |
| `-o` | output file (`export` only) | `block_swap_qft.qasm` |

`verify` simulates the full state vector, so keep `chips × block-size` at about 20 or less.

From Python:

```python
from block_swap import block_swap_qft, remote_cx, verify

circuit, remote = block_swap_qft(n_chips=2, block_size=4)
print(remote)             # {'cp': 4, 'swap': 4}
print(remote_cx(2, 4))    # (32, 20): direct, Block SWAP
print(verify(2, 4))       # 1.0 up to rounding
```

Cross-chip gates appear in the circuit as ordinary `cp` and `swap` gates. The output qubit order is that of `QFT(n, do_swaps=True).reverse_bits()` in Qiskit.

## Run the noise study

An 8-qubit QFT on two chips, simulated with Qiskit Aer. Each script sweeps an error rate against the dynamical-decoupling (DD) ratio for AQFT approximation degrees 0–7.

```bash
cd noise_study
python sweep_telegate.py --quick      # about 40 s
python sweep_block_swap.py --quick    # about 15 s
python sweep_combined.py --quick      # about 15 s
```

| Script | What it sweeps | Output folder |
|---|---|---|
| `sweep_telegate.py` | 1Q, 2Q, SPAM and decoherence errors; every cross-chip CX is teleported | `results/` |
| `sweep_block_swap.py` | the same four errors with Block SWAP routing | `results_blockswap/` |
| `sweep_combined.py` | all errors together, both routings | `results_combined_noise/` |

Without `--quick`, each script runs 8 degrees on an 11 × 11 grid with 3000 shots per circuit. That is meant for a cluster. Each grid is saved as `.npy` and `.png`. An interactive view of the full results is in [qft-noise-dashboard](https://github.com/charliehsjan08/qft-noise-dashboard).

> **The two noise results are not directly comparable.** The Telegate circuits include EPR pairs, mid-circuit measurement and feed-forward. The Block SWAP circuits model cross-chip gates as direct local gates, so they leave out that noise. A fair comparison needs Block SWAP with teleported gates, which is not done yet.

## Files

```
block_swap/     routing.py (circuit and schedule), cost.py, command line
noise_study/    Telegate circuit builder, noise model, readout mitigation, ZNE, sweeps
```

## Scope

- The linear cost `5m` is per chip pair. For a fixed chip size and a growing number of chips, both methods grow with the number of chip pairs; the saving is then a constant factor of `2m/5`.
- Results are from simulation only.

Internship project, summer 2026, by Cheng-Yen Hsieh. The Telegate protocol follows [Gupta et al., arXiv:2510.08894](https://arxiv.org/abs/2510.08894).
