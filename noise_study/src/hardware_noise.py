import numpy as np
from qiskit_aer.noise import depolarizing_error, NoiseModel, thermal_relaxation_error, ReadoutError

EPR_LINK_LABEL = 'epr_link'


def epr_link_error(epr_fidelity):
    """Depolarizing error that turns a perfect Bell pair into a Werner state of the given fidelity.

    depolarizing_error(p) leaves the pair with fidelity 1 - 3p/4, so p = 4(1 - F)/3.
    F is clipped at 0.25, the fully mixed state.
    """
    return depolarizing_error(4 * (1 - max(epr_fidelity, 0.25)) / 3, 2)


def get_comprehensive_noise_model(t1_us=100.0, t2_us=120.0, pulse_err_1q=0.001, pulse_err_2q=0.01, spam_error=0.03, epr_fidelity=1.0):
    """
    Generalized physics NoiseModel. 
    To isolate an error, set others to ideal (e.g., t1_us=np.inf, pulse_err_2q=0.0).
    """
    model = NoiseModel()
    
    # Timing constraints (microseconds)
    time_cx = 0.4
    time_single = 0.05
    
    # 1. Thermal relaxation
    if t1_us != np.inf and t2_us != np.inf:
        err_t1t2_1q = thermal_relaxation_error(t1_us, t2_us, time_single)
        err_t1t2_2q = thermal_relaxation_error(t1_us, t2_us, time_cx).expand(
                      thermal_relaxation_error(t1_us, t2_us, time_cx))
    else:
        err_t1t2_1q = None
        err_t1t2_2q = None

    # 2. Gate Pulse errors
    err_depol_1q = depolarizing_error(pulse_err_1q, 1) if pulse_err_1q > 0 else None
    err_depol_2q = depolarizing_error(pulse_err_2q, 2) if pulse_err_2q > 0 else None
    
    # Combine 1Q errors
    combined_1q = None
    if err_t1t2_1q and err_depol_1q: combined_1q = err_depol_1q.compose(err_t1t2_1q)
    elif err_t1t2_1q: combined_1q = err_t1t2_1q
    elif err_depol_1q: combined_1q = err_depol_1q

    # Combine 2Q errors
    combined_2q = None
    if err_t1t2_2q and err_depol_2q: combined_2q = err_depol_2q.compose(err_t1t2_2q)
    elif err_t1t2_2q: combined_2q = err_t1t2_2q
    elif err_depol_2q: combined_2q = err_depol_2q

    # Apply to model
    if combined_1q: model.add_all_qubit_quantum_error(combined_1q, ['x', 'sx', 'rz'])
    if combined_2q: model.add_all_qubit_quantum_error(combined_2q, ['cx'])
    
    # 3. SPAM readout errors
    if spam_error > 0:
        model.add_all_qubit_readout_error(ReadoutError([[1 - spam_error, spam_error], [spam_error, 1 - spam_error]]))
    
    # 4. EPR link error, on top of the local gate errors of the h and cx that make the pair
    if epr_fidelity < 1.0:
        model.add_all_qubit_quantum_error(epr_link_error(epr_fidelity), [EPR_LINK_LABEL])

    return model
