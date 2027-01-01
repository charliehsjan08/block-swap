"""
qft_experiment_harness.py
Master framework for testing distributed QFT architectures under various noise models.
Separates state preparation, test circuit execution, ideal uncomputation, and ZNE.
"""

import warnings
from functools import lru_cache
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFT, UnitaryGate
from qiskit.quantum_info import Operator

# Ensure your local src modules are accessible
from src.circuits import create_registers, build_state_preparation
from src.hardware_noise import EPR_LINK_LABEL, get_comprehensive_noise_model
from src.exact import exact_probabilities, mitigated_probability
from src.execution import run_local_simulation
from src.readout_mitigation import apply_matrix_inversion

# Suppress warnings for clean execution logs
warnings.filterwarnings("ignore", category=DeprecationWarning)


NATIVE_BASIS = ['cx', 'rz', 'sx', 'x']


def get_total_crossings(approx_degree):
    """Utility function to calculate total cross-chip teleportation epochs."""
    return count_remote_cx(unroll_qft(approx_degree))


# ==========================================
# STAGE 1: Random State Preparation
# ==========================================
def apply_state_preparation(circuit, data_qubits):
    """
    Creates and applies the random initial state.
    Returns the V_prep circuit so it can be perfectly inverted later.
    """
    v_prep = build_state_preparation(data_qubits)
    circuit.compose(v_prep, qubits=data_qubits, inplace=True)
    return v_prep


# ==========================================
# STAGE 2: Test Circuits (The "Red Ring")
# ==========================================
@lru_cache(maxsize=None)
def unroll_qft(approx_degree):
    """Textbook AQFT in the native basis; every CP that crosses the chips becomes two remote CX."""
    qft = QFT(num_qubits=8, approximation_degree=approx_degree, do_swaps=False)
    return transpile(qft, basis_gates=NATIVE_BASIS, optimization_level=1)


@lru_cache(maxsize=None)
def unroll_block_swap_qft(approx_degree):
    """Block SWAP routed AQFT in the same native basis, compiled the same way as `unroll_qft`.

    Qubits 0-3 sit on chip A and 4-7 on chip B. Each facing pair (k, 7-k) does one remote CP and
    one remote SWAP, so the remaining CP gates between the blocks are local.

    Routing starts from qubit 7, like `QFT`. The result is the same logical AQFT on the same input
    as `unroll_qft`; only the output qubit order is reversed (see `block_swap_target`).
    """
    qc = QuantumCircuit(8)
    logical = list(range(8))          # physical position -> logical qubit

    def cp(a, b):
        dist = abs(logical[a] - logical[b])
        if dist <= 7 - approx_degree:
            qc.cp(np.pi / 2 ** dist, 7 - a, 7 - b)

    for i in range(4):
        qc.h(7 - i)
        for j in range(i + 1, 4):
            cp(j, i)
    for a in range(4):
        b = 7 - a
        cp(a, b)
        qc.swap(7 - a, 7 - b)
        logical[a], logical[b] = logical[b], logical[a]
        for q in range(4, b):
            cp(b, q)
        for q in range(a + 1, 4):
            cp(a, q)
    for i in reversed(range(4)):
        qc.h(7 - i)
        for j in reversed(range(i)):
            cp(j, i)
    return transpile(qc, basis_gates=NATIVE_BASIS, optimization_level=1)


def count_remote_cx(unrolled):
    """Cross-chip CX gates in an unrolled 8-qubit circuit. Each one consumes one EPR pair."""
    return sum(1 for inst in unrolled.data if inst.operation.name == 'cx' and
               len({unrolled.find_bit(q).index < 4 for q in inst.qubits}) == 2)


def append_telegate_cx(circuit, registers, q_ctrl, q_targ, epr_fidelity=1.0):
    """Teleported CX: EPR pair, two local CX, two mid-circuit measurements, two conditional corrections."""
    qr_data_A, qr_comm_A, qr_comm_B, qr_data_B, cr_tele, _ = registers
    data = [*qr_data_A, *qr_data_B]
    phys_ctrl, phys_targ = data[q_ctrl], data[q_targ]

    circuit.reset(qr_comm_A); circuit.reset(qr_comm_B)
    circuit.h(qr_comm_A); circuit.cx(qr_comm_A, qr_comm_B)
    if epr_fidelity < 1.0:
        # Identity gate that only carries the link error defined in the noise model.
        circuit.append(UnitaryGate(np.eye(4), label=EPR_LINK_LABEL), [qr_comm_A[0], qr_comm_B[0]])

    if q_ctrl < 4:
        circuit.cx(phys_ctrl, qr_comm_A); circuit.cx(qr_comm_B, phys_targ); circuit.h(qr_comm_B)
        circuit.measure(qr_comm_A, cr_tele[0]); circuit.measure(qr_comm_B, cr_tele[1])
        with circuit.if_test((cr_tele[1], 1)): circuit.z(phys_ctrl)
        with circuit.if_test((cr_tele[0], 1)): circuit.x(phys_targ)
    else:
        circuit.cx(phys_ctrl, qr_comm_B); circuit.cx(qr_comm_A, phys_targ); circuit.h(qr_comm_A)
        circuit.measure(qr_comm_B, cr_tele[1]); circuit.measure(qr_comm_A, cr_tele[0])
        with circuit.if_test((cr_tele[0], 1)): circuit.z(phys_ctrl)
        with circuit.if_test((cr_tele[1], 1)): circuit.x(phys_targ)


def distributed_segments(unrolled, dd_ratio=0.0, zne_scale=1, phase_drift_per_epoch=0.0):
    """List of (gate, qubits, params) in which every CX that crosses the chips is a 'telegate'.

    Both architectures go through this function, so they see the same phase drift and DD rule.
    One epoch is one teleported CX; the other six data qubits idle during it.
    """
    total_crossings = count_remote_cx(unrolled)
    num_dd_epochs = int(round(dd_ratio * total_crossings))
    protection_map = ['DD'] * num_dd_epochs + ['None'] * (total_crossings - num_dd_epochs)
    np.random.shuffle(protection_map)

    segments, epoch = [], 0
    for inst in unrolled.data:
        qubits = [unrolled.find_bit(q).index for q in inst.qubits]
        name = inst.operation.name
        if name != 'cx' or (qubits[0] < 4) == (qubits[1] < 4):
            segments.append((name, qubits, inst.operation.params))
            continue
        segments.append(('telegate', qubits, []))

        # Idle Qubit Phase Drift and DD Protection
        strat = protection_map[epoch]
        epoch += 1
        drift = phase_drift_per_epoch * epoch * zne_scale
        for idx in [i for i in range(8) if i not in qubits]:
            if strat == 'DD':
                segments += [('rz', [idx], [drift / 2]), ('x', [idx], [])] * 2
            else:
                segments.append(('rz', [idx], [drift]))
    return segments


def append_distributed(circuit, registers, unrolled, epr_fidelity=1.0, **kwargs):
    """Append an unrolled 8-qubit circuit to the two chips, with the full telegate for every remote CX."""
    data = [*registers[0], *registers[3]]
    for name, qubits, params in distributed_segments(unrolled, **kwargs):
        if name == 'telegate':
            append_telegate_cx(circuit, registers, *qubits, epr_fidelity=epr_fidelity)
        else:
            getattr(circuit, name)(*params, *[data[q] for q in qubits])


def build_test_circuit_dd(circuit, registers, approx_degree=4, **kwargs):
    """Pure Telegate: textbook AQFT with every cross-chip CX teleported."""
    append_distributed(circuit, registers, unroll_qft(approx_degree), **kwargs)


def build_block_swap_circuit_dd(circuit, registers, approx_degree=4, **kwargs):
    """Block SWAP routing with every cross-chip CX (from the remote CPs and SWAPs) teleported."""
    append_distributed(circuit, registers, unroll_block_swap_qft(approx_degree), **kwargs)


def block_swap_target():
    """Exact QFT in the output qubit order of the Block SWAP circuit."""
    return QFT(num_qubits=8, do_swaps=True)


def build_test_circuit_hybrid(circuit, registers, approx_degree=4, num_locc=0, total_crossings=0, zne_scale=1):
    """Builds the distributed QFT integrating ideal LOCC cuts alongside physical Telegates."""
    qr_data_A, qr_comm_A, qr_comm_B, qr_data_B, cr_tele, _ = registers
    
    def get_physical_qubit(logical_index):
        return qr_data_A[logical_index] if logical_index < 4 else qr_data_B[logical_index - 4]

    qft_perfect = QFT(num_qubits=8, approximation_degree=approx_degree, do_swaps=False)
    unrolled = transpile(qft_perfect, basis_gates=['cx', 'rz', 'sx', 'x'], optimization_level=1)

    method_map = ['LOCC'] * min(num_locc, total_crossings) + ['Telegate'] * (total_crossings - min(num_locc, total_crossings))
    np.random.shuffle(method_map)

    for inst in unrolled.data:
        gate_name = inst.operation.name
        logical_qubits = [unrolled.find_bit(q).index for q in inst.qubits]

        if gate_name == 'cx':
            q_ctrl, q_targ = logical_qubits[0], logical_qubits[1]
            if (q_ctrl < 4) != (q_targ < 4):
                phys_ctrl, phys_targ = get_physical_qubit(q_ctrl), get_physical_qubit(q_targ)
                
                if method_map.pop(0) == 'Telegate':
                    circuit.reset(qr_comm_A); circuit.reset(qr_comm_B)
                    circuit.h(qr_comm_A); circuit.cx(qr_comm_A, qr_comm_B)
                    if q_ctrl < 4:
                        circuit.cx(phys_ctrl, qr_comm_A); circuit.cx(qr_comm_B, phys_targ); circuit.h(qr_comm_B)
                        circuit.measure(qr_comm_A, cr_tele[0]); circuit.measure(qr_comm_B, cr_tele[1])
                        with circuit.if_test((cr_tele[1], 1)): circuit.z(phys_ctrl)
                        with circuit.if_test((cr_tele[0], 1)): circuit.x(phys_targ)
                    else:
                        circuit.cx(phys_ctrl, qr_comm_B); circuit.cx(qr_comm_A, phys_targ); circuit.h(qr_comm_A)
                        circuit.measure(qr_comm_B, cr_tele[1]); circuit.measure(qr_comm_A, cr_tele[0])
                        with circuit.if_test((cr_tele[0], 1)): circuit.z(phys_ctrl)
                        with circuit.if_test((cr_tele[1], 1)): circuit.x(phys_targ)
                else:
                    # LOCC bypass uses a mathematically perfect Unitary matrix (0% Hardware Noise)
                    cx_matrix = Operator([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]]).data
                    circuit.append(UnitaryGate(cx_matrix, label="LOCC_CX"), [phys_ctrl, phys_targ])
            else:
                circuit.cx(get_physical_qubit(q_ctrl), get_physical_qubit(q_targ))
        else:
            circuit.append(inst.operation, [get_physical_qubit(q) for q in logical_qubits])


# ==========================================
# STAGE 3: Exact Uncompute & Measure
# ==========================================
def apply_ideal_uncompute_and_measure(circuit, data_qubits, cr_out, v_prep, qft_exact=None):
    """
    Applies the mathematically perfect QFT^-1 and V_prep^-1 as a single unitary,
    preventing the simulator from injecting arbitrary gate noise into this stage.
    """
    if qft_exact is None:
        qft_exact = QFT(num_qubits=8, approximation_degree=0, do_swaps=False)
    ideal_inverse_circ = QuantumCircuit(8)
    ideal_inverse_circ.compose(qft_exact.inverse(), inplace=True)
    ideal_inverse_circ.compose(v_prep.inverse(), inplace=True)
    
    inv_gate = UnitaryGate(Operator(ideal_inverse_circ).data, label="Exact_Uncompute")
    circuit.append(inv_gate, data_qubits)
    circuit.measure(data_qubits, cr_out)


# ==========================================
# STAGE 4: Hardware Execution & ZNE
# ==========================================
def execute_noisy_simulation(circuit, shots, t1_us, t2_us, err_1q, err_2q, spam_err, mitigation_target_err, epr_fidelity=1.0):
    """Executes a single simulation run and applies readout mitigation if requested."""
    noise_model = get_comprehensive_noise_model(
        t1_us=t1_us, t2_us=t2_us, 
        pulse_err_1q=err_1q, pulse_err_2q=err_2q, spam_error=spam_err,
        epr_fidelity=epr_fidelity
    )
    counts = run_local_simulation(circuit, noise_model=noise_model, shots=shots)
    return apply_matrix_inversion(counts, shots, p_error=mitigation_target_err)

def apply_richardson_extrapolation(f1, f3, f5):
    """Geometrically extrapolates the Zero-Noise limit using 1x, 3x, and 5x scaled results."""
    mitigated_fid = (15 * f1 - 10 * f3 + 3 * f5) / 8
    return min(max(mitigated_fid, 0.0), 1.0)


# ==========================================
# EXPERIMENT CONTROLLER (For External Import)
# ==========================================
def get_zne_mitigated_fidelity(
    test_degree=4, 
    shots=3000, 
    builder_func=None, 
    builder_kwargs=None,
    t1_us=np.inf, 
    t2_us=np.inf, 
    err_1q=0.001, 
    err_2q=0.01, 
    spam_err=0.02,
    mitigation_target_err=None,
    epr_fidelity=1.0,
    return_scales=False
):
    """
    Executes a complete ZNE pipeline for a specific hardware and architectural configuration.
    
    Args:
        test_degree (int): AQFT approximation degree.
        shots (int): Number of measurement shots per circuit.
        builder_func (callable): The function used to build Stage 2 (e.g., build_test_circuit_dd).
        builder_kwargs (dict): Specific parameters for the builder (e.g., {'dd_ratio': 0.5}).
        t1_us, t2_us, err_1q, err_2q, spam_err: Base hardware noise parameters.
        mitigation_target_err: SPAM mitigation parameter. Defaults to spam_err if None.
        epr_fidelity: Fidelity of the EPR link, before local gate noise. 1.0 adds no link error.
            ZNE scales the infidelity (1 - epr_fidelity) like every other error.
        return_scales: Also return the three fidelities at noise scale 1, 3 and 5.
        
    Returns:
        float: The final ZNE mitigated fidelity (0.0 to 1.0).
    """
    if builder_func is None:
        raise ValueError("A builder_func (e.g., build_test_circuit_dd) must be provided.")
    
    builder_kwargs = dict(builder_kwargs or {})
    if mitigation_target_err is None:
        mitigation_target_err = spam_err
        
    qft_exact = block_swap_target() if builder_func is build_block_swap_circuit_dd else None
    m3_fidelities = []
    
    # Run the ZNE loop (Scales: 1, 3, 5)
    for scale in [1, 3, 5]:
        
        qr_data_A, qr_comm_A, qr_comm_B, qr_data_B, cr_tele, cr_out = create_registers()
        data_qubits = [qr_data_A[i] if i < 4 else qr_data_B[i-4] for i in range(8)]
        circuit = QuantumCircuit(qr_data_A, qr_comm_A, qr_comm_B, qr_data_B, cr_tele, cr_out)
        
        # [STAGE 1]
        v_prep = apply_state_preparation(circuit, data_qubits)
        circuit.barrier()
        
        # [STAGE 2] Dynamically inject the correct scale and architecture details
        builder_kwargs['approx_degree'] = test_degree
        if builder_func is build_test_circuit_hybrid:
            builder_kwargs['total_crossings'] = get_total_crossings(test_degree)
        else:
            builder_kwargs['epr_fidelity'] = epr_fidelity
        builder_kwargs['zne_scale'] = scale

        builder_func(
            circuit=circuit, 
            registers=(qr_data_A, qr_comm_A, qr_comm_B, qr_data_B, cr_tele, cr_out),
            **builder_kwargs
        )
        circuit.barrier()
        
        # [STAGE 3]
        apply_ideal_uncompute_and_measure(circuit, data_qubits, cr_out, v_prep, qft_exact)
        
        # [STAGE 4] Execute with scaled noise
        fidelity = execute_noisy_simulation(
            circuit=circuit, shots=shots,
            t1_us=t1_us / scale if not np.isinf(t1_us) else np.inf, 
            t2_us=t2_us / scale if not np.isinf(t2_us) else np.inf,
            err_1q=err_1q * scale, 
            err_2q=err_2q * scale, 
            spam_err=spam_err * scale,
            mitigation_target_err=mitigation_target_err * scale,
            epr_fidelity=1 - (1 - epr_fidelity) * scale
        )
        m3_fidelities.append(fidelity)
        
    # Extrapolate Final Data Point
    mitigated = apply_richardson_extrapolation(*m3_fidelities)
    return (mitigated, m3_fidelities) if return_scales else mitigated


# ==========================================
# EXACT COUNTERPART (no shot noise)
# ==========================================
@lru_cache(maxsize=2)
def _final_unitary(block_swap):
    """Noiseless inverse of the exact QFT and of the state preparation."""
    qft = block_swap_target() if block_swap else QFT(num_qubits=8, do_swaps=False)
    inverse = QuantumCircuit(8)
    inverse.compose(qft.inverse(), inplace=True)
    inverse.compose(build_state_preparation(None).inverse(), inplace=True)
    return Operator(inverse).data


def get_exact_fidelity(test_degree=4, builder_func=None, builder_kwargs=None, t1_us=np.inf, t2_us=np.inf,
                       err_1q=0.0, err_2q=0.0, spam_err=0.0, mitigation_target_err=None, epr_fidelity=1.0):
    """Exact version of `get_zne_mitigated_fidelity(..., return_scales=True)`.

    Same circuits, noise model, readout mitigation and ZNE, evaluated with density matrices.
    """
    builder_kwargs = dict(builder_kwargs or {})
    if mitigation_target_err is None:
        mitigation_target_err = spam_err
    v_prep = build_state_preparation(None)
    prep = [(i.operation.name, [v_prep.find_bit(q).index for q in i.qubits], i.operation.params) for i in v_prep.data]
    final = _final_unitary(builder_func is build_block_swap_circuit_dd)
    unroll = unroll_block_swap_qft if builder_func is build_block_swap_circuit_dd else unroll_qft

    fidelities = []
    for scale in [1, 3, 5]:
        segments = prep + distributed_segments(unroll(test_degree), zne_scale=scale, **builder_kwargs)
        noise = dict(t1_us=t1_us / scale, t2_us=t2_us / scale, pulse_err_1q=err_1q * scale,
                     pulse_err_2q=err_2q * scale, spam_error=spam_err * scale)
        probs = exact_probabilities(segments, final, 1 - (1 - epr_fidelity) * scale, noise)
        fidelities.append(mitigated_probability(probs, spam_err * scale, mitigation_target_err * scale))
    return apply_richardson_extrapolation(*fidelities), fidelities
