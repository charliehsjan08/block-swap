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

An 8-qubit QFT on two chips, with either routing. Every cross-chip CX is a full gate teleportation: an EPR pair, two local CX, two mid-circuit measurements and two conditional corrections. Both routings share one noise model and one teleportation circuit.

```bash
cd noise_study
python sweep_epr.py --quick           # under a minute
python sweep_telegate.py --quick      # one to two minutes each
python sweep_block_swap.py --quick
python sweep_combined.py --quick
```

| Script | What it sweeps | Output folder |
|---|---|---|
| `sweep_epr.py` | EPR-pair fidelity against 1Q, 2Q, readout, decoherence and combined errors, both routings | `results_epr/` |
| `plot_epr.py` | figures from the full `sweep_epr.py` run | `results_epr/` |
| `sweep_telegate.py` | 1Q, 2Q, SPAM and decoherence errors against the dynamical-decoupling (DD) ratio | `results/` |
| `sweep_block_swap.py` | the same four errors with Block SWAP routing | `results_blockswap/` |
| `sweep_combined.py` | all errors together against the DD ratio, both routings | `results_combined_noise/` |

Without `--quick`, `sweep_epr.py` covers AQFT degrees 0–7 on an 11 × 11 grid (about 20 minutes on 4 cores). It uses exact density matrices, so there is no shot noise; `--shots N` samples the full circuits instead. The other three scripts always sample (3000 shots) and are meant for a cluster.

**EPR fidelity.** `--min-epr` sets the lowest value (default 0.9). A value `F` turns the perfect pair into a Werner state of fidelity `F`. The local gates that make the pair add their own errors on top, so the delivered pair is slightly worse than `F`. At `F = 1` the noise model is the original one.

![Output fidelity against EPR fidelity, and the difference between the two routings](assets/epr_sweep.png)

Result for 8 qubits, without error mitigation. "10%" means 0.1% 1Q, 0.25% 2Q and 0.25% readout error, T1 = T2 = 200 us, with DD.

| AQFT degree | EPR pairs: Telegate / Block SWAP | EPR F = 0.97, no local error | EPR F = 0.97, local errors at 10% |
|---|---|---|---|
| 0 (exact QFT) | 32 / 20 | 0.43 / 0.61 | 0.12 / 0.22 |
| 3 | 20 / 16 | 0.57 / 0.67 | 0.21 / 0.27 |
| 4 | 12 / 16 | 0.71 / 0.67 | 0.33 / 0.28 |
| 6 | 2 / 14 | 0.80 / 0.61 | 0.55 / 0.30 |

- Up to degree 3, Block SWAP uses fewer EPR pairs and has the higher fidelity. From degree 4 on, Telegate does.
- The approximation removes long-range CP gates but not the remote SWAPs, so Block SWAP gains little from it. If the degree can be chosen freely, Telegate with an approximate QFT gives the best fidelity in this study.
- These numbers are for one input state. Three other random inputs gave the same crossover within one degree at F = 0.97; the best degree depends on the input.

**Model limits.** H and Z gates on the communication qubits have no error, and qubits do not decohere while they wait for an EPR pair or a measurement. Phase drift grows with each teleported CX. Zero-noise extrapolation scales the simulated error rates, including `1 - F`, which hardware cannot do directly.

An earlier version modelled the cross-chip gates of Block SWAP as local gates. [qft-noise-dashboard](https://github.com/charliehsjan08/qft-noise-dashboard) still shows those results, so its Block SWAP numbers are too optimistic.

## Files

```
block_swap/     routing.py (circuit and schedule), cost.py, command line
noise_study/    both circuit builders, telegate, noise model, exact and sampled simulation, sweeps
```

## Scope

- The linear cost `5m` is per chip pair. For a fixed chip size and a growing number of chips, both methods grow with the number of chip pairs; the saving is then a constant factor of `2m/5`.
- Results are from simulation only.

Internship project, summer 2026, by Cheng-Yen Hsieh. The Telegate protocol follows [Gupta et al., arXiv:2510.08894](https://arxiv.org/abs/2510.08894).
