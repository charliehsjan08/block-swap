"""Command line: python -m block_swap {verify,cost,export} ..."""
import argparse

from . import block_swap_qft, remote_cx, verify


def main():
    p = argparse.ArgumentParser(prog="block_swap", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, text in (("verify", "compare with the textbook QFT on a random state"),
                       ("cost", "count cross-chip CX gates"),
                       ("export", "write the circuit as OpenQASM 2")):
        s = sub.add_parser(name, help=text)
        s.add_argument("--chips", type=int, default=2)
        s.add_argument("--block-size", type=int, default=4, help="data qubits per chip")
        if name == "verify":
            s.add_argument("--seed", type=int, default=0)
        if name == "export":
            s.add_argument("-o", "--output", default="block_swap_qft.qasm")
    a = p.parse_args()
    if a.chips < 2 or a.block_size < 1:
        p.error("need at least 2 chips and 1 data qubit per chip")
    if a.command == "verify":
        print(f"{a.chips} chips x {a.block_size} qubits: fidelity = {verify(a.chips, a.block_size, a.seed):.12f}")
    elif a.command == "cost":
        direct, routed = remote_cx(a.chips, a.block_size)
        print(f"{a.chips} chips x {a.block_size} qubits: direct = {direct} remote CX, Block SWAP = {routed} remote CX")
    else:
        from qiskit import qasm2
        circuit, _ = block_swap_qft(a.chips, a.block_size)
        qasm2.dump(circuit, a.output)
        print("wrote", a.output)


if __name__ == "__main__":
    main()
