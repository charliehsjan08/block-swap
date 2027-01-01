"""Exact (shot-noise-free) counterpart of the sampled simulation, using the same noise model.

A teleported CX starts by resetting both communication qubits and ends by measuring them, so it acts
on the two data qubits as one fixed channel. That channel is computed once from the full 4-qubit
telegate (EPR pair, link error, gate noise, readout errors and conditional corrections). The QFT is
then an 8-qubit density-matrix simulation without mid-circuit measurements.
"""
from functools import lru_cache

import numpy as np
from qiskit.circuit.library import SXGate
from qiskit.quantum_info import Kraus, Operator, SuperOp

from .hardware_noise import epr_link_error, get_comprehensive_noise_model
from .readout_mitigation import apply_matrix_inversion

_GATES = {name: Operator.from_label(name.upper()) for name in ('h', 'x', 'z')}
_GATES['sx'] = Operator(SXGate())
_CX = Operator([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]])   # control = qubit 0


@lru_cache(maxsize=None)
def _gate_errors(noise_items):
    """Errors on a 1Q gate and on a CX, read from the noise model used by the sampled runs."""
    model = get_comprehensive_noise_model(**dict(noise_items))
    errors = model._default_quantum_errors
    return tuple(SuperOp(errors[g]) if g in errors else SuperOp(np.eye(4 ** n))
                 for g, n in (('x', 1), ('cx', 2)))


@lru_cache(maxsize=None)
def telegate_channel(epr_fidelity, noise_items):
    """Two-qubit channel (control, target) of a noisy teleported CX."""
    err_1q, err_2q = _gate_errors(noise_items)
    ctrl, comm_c, comm_t, targ = range(4)
    spam = dict(noise_items)['spam_error']

    chan = SuperOp(np.eye(256))

    def add(op, qubits):
        nonlocal chan
        chan = chan.compose(SuperOp(op), qargs=qubits)

    def cx(a, b):
        add(_CX, [a, b])
        add(err_2q, [a, b])

    add(_GATES['h'], [comm_c])
    cx(comm_c, comm_t)
    if epr_fidelity < 1:
        add(epr_link_error(epr_fidelity), [comm_c, comm_t])
    cx(ctrl, comm_c)
    cx(comm_t, targ)
    add(_GATES['h'], [comm_t])

    def measure_and_correct(comm, data, gate, error):
        """Measure `comm`; apply `gate` if the recorded bit, flipped with probability spam, is 1."""
        correct = SuperOp(_GATES[gate])
        if error is not None:
            correct = correct.compose(error)
        keep = SuperOp(np.eye(4))
        total = None
        for bit in (0, 1):
            proj = np.zeros((2, 2))
            proj[bit, bit] = 1
            p_fix = 1 - spam if bit else spam
            term = SuperOp(Kraus([proj])).expand(p_fix * correct + (1 - p_fix) * keep)
            total = term if total is None else total + term
        add(total, [comm, data])

    measure_and_correct(comm_t, ctrl, 'z', None)     # the noise model has no error on z
    measure_and_correct(comm_c, targ, 'x', err_1q)

    # Communication qubits start in |00> and are traced out at the end.
    full = chan.data.reshape([2] * 16)   # out col q3..q0, out row q3..q0, in col, in row
    full = full[:, :, :, :, :, :, :, :, :, 0, 0, :, :, 0, 0, :]
    return SuperOp(np.einsum('abcdebcf...->adef...', full).reshape(16, 16))




class _State:
    """8-qubit density matrix stored as a tensor; `axes` records which index sits where."""

    def __init__(self):
        self.axes = [(side, q) for side in 'cr' for q in reversed(range(8))]   # column, then row bits
        self.tensor = np.zeros([2] * 16, dtype=complex)
        self.tensor[(0,) * 16] = 1

    def apply(self, chan, qubits):
        """Apply a superoperator (Qiskit column-stacking convention) to 1 or 2 qubits."""
        target = [(side, q) for side in 'cr' for q in reversed(qubits)]
        k = len(target)
        self.tensor = np.tensordot(chan.reshape([2] * 2 * k), self.tensor,
                                   axes=(range(k, 2 * k), [self.axes.index(t) for t in target]))
        self.axes = target + [x for x in self.axes if x not in target]

    def matrix(self):
        order = [self.axes.index((side, q)) for side in 'rc' for q in reversed(range(8))]
        return self.tensor.transpose(order).reshape(256, 256)


def _unitary_superop(name, angle=0.0):
    if name == 'rz':
        u = np.diag(np.exp([-0.5j * angle, 0.5j * angle]))
    else:
        u = _GATES[name].data
    return np.kron(u.conj(), u)


def exact_probabilities(segments, final_unitary, epr_fidelity, noise):
    """Ideal-readout output distribution.

    segments: list of (name, qubits, params) with name in rz, sx, x, cx, telegate.
    final_unitary: noiseless 8-qubit matrix applied before the measurement.
    """
    noise_items = tuple(sorted(noise.items()))
    err_1q, err_2q = _gate_errors(noise_items)
    two_qubit = {'telegate': telegate_channel(epr_fidelity, noise_items).data,
                 'cx': SuperOp(_CX).compose(err_2q).data}

    # 1Q gates are merged into the next 2Q channel, which leaves far fewer channels to simulate.
    state = _State()
    pending = [np.eye(4)] * 8
    for name, qubits, params in segments:
        if name in two_qubit:
            a, b = (pending[q].reshape(2, 2, 2, 2) for q in qubits)
            chan = two_qubit[name].reshape(16, 2, 2, 2, 2)       # out, then in: col b, col a, row b, row a
            chan = np.einsum('zijkl,ikmn,jlop->zmonp', chan, b, a, optimize=True).reshape(16, 16)
            state.apply(chan, qubits)
            for q in qubits:
                pending[q] = np.eye(4)
        else:
            q, = qubits
            pending[q] = err_1q.data @ _unitary_superop(name, *params) @ pending[q]
    for q, chan in enumerate(pending):
        state.apply(chan, [q])
    rho = state.matrix()
    return np.sum((final_unitary @ rho) * final_unitary.conj(), axis=1).real


def mitigated_probability(probs, spam_error, mitigation_err):
    """Apply readout flips, then the same readout mitigation as the sampled runs."""
    flip = np.array([[1 - spam_error, spam_error], [spam_error, 1 - spam_error]])
    p = probs.reshape([2] * 8)
    for axis in range(8):
        p = np.moveaxis(np.tensordot(flip, p, axes=(1, axis)), 0, axis)
    counts = {format(i, '08b'): v for i, v in enumerate(p.ravel())}
    return apply_matrix_inversion(counts, 1, mitigation_err)
