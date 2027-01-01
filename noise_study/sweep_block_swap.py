"""1Q, 2Q, SPAM and decoherence sweeps for the Block SWAP QFT (every cross-chip CX is teleported).

    python sweep_block_swap.py --quick   # small grid, a few seconds to a minute
    python sweep_block_swap.py           # full grid, intended for a cluster
"""
import os
import sys
import warnings
import numpy as np
import matplotlib.pyplot
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

def plot_combined_threshold_boundaries(matrices_by_degree, x_values, y_values, x_label, y_label, 
                                       x_tick_format, y_tick_format, filename, title, folder_name, threshold=0.8):
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.get_cmap('tab10').colors
    
    legend_lines = []
    
    for deg, data in matrices_by_degree.items():
        color = colors[deg % len(colors)]
        rows, cols = data.shape
        legend_lines.append(mlines.Line2D([], [], color=color, lw=3, label=f'Degree {deg}'))
        
        for i in range(rows):
            for j in range(cols):
                if j < cols - 1:
                    if (data[i, j] >= threshold) != (data[i, j+1] >= threshold):
                        ax.plot([j + 0.5, j + 0.5], [i - 0.5, i + 0.5], color=color, lw=3)
                if i < rows - 1:
                    if (data[i, j] >= threshold) != (data[i+1, j] >= threshold):
                        ax.plot([j - 0.5, j + 0.5], [i + 0.5, i + 0.5], color=color, lw=3)

    ax.set_xticks(np.arange(len(x_values)))
    ax.set_xticklabels([x_tick_format(x) for x in x_values])
    ax.set_yticks(np.arange(len(y_values)))
    ax.set_yticklabels([y_tick_format(y) for y in y_values])
    
    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylabel(y_label, fontsize=12)
    ax.set_title(title, fontsize=14)
    
    ax.set_xticks(np.arange(-0.5, len(x_values), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(y_values), 1), minor=True)
    ax.grid(which="minor", color="lightgray", linestyle='--', linewidth=0.5)
    ax.tick_params(which="minor", length=0)
    
    ax.legend(handles=legend_lines, loc='upper right', bbox_to_anchor=(1.25, 1))
    
    plt.tight_layout()
    plt.savefig(f'{folder_name}/{filename}.png', dpi=300)
    plt.close()

warnings.filterwarnings("ignore", category=DeprecationWarning)

from qft_experiment_harness import get_zne_mitigated_fidelity, build_block_swap_circuit_dd

LOCAL_TEST_MODE = "--quick" in sys.argv
DEGREES_TO_TEST = [1] if LOCAL_TEST_MODE else list(range(8))
STEPS = 3 if LOCAL_TEST_MODE else 11
SHOTS = 100 if LOCAL_TEST_MODE else 3000

os.makedirs("results_blockswap", exist_ok=True)

def produce_2d_heatmap(target_degree, x_values, y_values, x_label, y_label, 
                       x_tick_format, y_tick_format, config_mapper, filename, title):
    print(f"[{title}] - Degree {target_degree}")
    fidelity_matrix = np.zeros((len(y_values), len(x_values)))
    
    for i, y_val in enumerate(y_values):
        for j, x_val in enumerate(x_values):
            experiment_kwargs = config_mapper(x_val, y_val)
            fid = get_zne_mitigated_fidelity(test_degree=target_degree, shots=SHOTS, **experiment_kwargs)
            fidelity_matrix[i, j] = fid
            print(f"  └─ X: {x_tick_format(x_val):>5} | Y: {y_tick_format(y_val):>7} -> Fidelity: {fid*100:5.1f}%")

    plt.figure(figsize=(10, 8))
    dx = (x_values[1] - x_values[0]) / 2 if len(x_values) > 1 else 0.5
    dy = (y_values[1] - y_values[0]) / 2 if len(y_values) > 1 else 0.5
    extent = [x_values[0]-dx, x_values[-1]+dx, y_values[0]-dy, y_values[-1]+dy]
    
    im = plt.imshow(fidelity_matrix * 100, cmap='plasma', aspect='auto', origin='lower', extent=extent, vmin=0, vmax=100)
    cbar = plt.colorbar(im)
    cbar.set_label('Mitigated Output Fidelity (%)', rotation=270, labelpad=20)
    
    plt.xticks(x_values, [x_tick_format(x) for x in x_values])
    plt.yticks(y_values, [y_tick_format(y) for y in y_values])
    plt.xlabel(x_label, fontsize=12)
    plt.ylabel(y_label, fontsize=12)
    plt.title(f'{title} (Degree {target_degree})', fontsize=14)
    
    for i in range(len(y_values)):
        for j in range(len(x_values)):
            val = fidelity_matrix[i, j] * 100
            text_color = "black" if val > 70 else "white"
            plt.text(x_values[j], y_values[i], f'{val:.1f}', ha="center", va="center", color=text_color, fontsize=9)
                     
    plt.tight_layout()
    plt.savefig(f'results_blockswap/{filename}.png', dpi=300)

    np.save(f'results_blockswap/{filename}.npy', fidelity_matrix)
    
    plt.close()

    return fidelity_matrix

def run_all_experiments():
    x_vals = np.linspace(0.0, 1.0, STEPS)
    y_vals_1q = np.linspace(0.0, 0.01, STEPS)
    y_vals_2q = np.linspace(0.0, 0.025, STEPS)
    y_vals_spam = np.linspace(0.0, 0.025, STEPS)
    y_vals_dec = np.linspace(0.0, 0.05, STEPS)
    
    mat_1q, mat_2q, mat_spam, mat_dec = {}, {}, {}, {}
    
    for deg in DEGREES_TO_TEST:
        # Exp 1: 1Q Error
        mat_1q[deg] = produce_2d_heatmap(
            deg, x_vals, y_vals_1q, "DD Ratio", "1Q Gate Error (%)",
            lambda x: f"{x:.1f}", lambda y: f"{y*100:.1f}%",
            lambda x, y: {'builder_func': build_block_swap_circuit_dd, 'mitigation_target_err': 0.0, 'builder_kwargs': {'dd_ratio': x, 'phase_drift_per_epoch': 0.0}, 't1_us': np.inf, 't2_us': np.inf, 'err_1q': y, 'err_2q': 0.0, 'spam_err': 0.0},
            f"Exp1_BS_1Q_vs_DD_deg{deg}", "Block Swap: 1Q Error vs DD"
        )
        
        # Exp 2: 2Q Error
        mat_2q[deg] = produce_2d_heatmap(
            deg, x_vals, y_vals_2q, "DD Ratio", "2Q Gate Error (%)",
            lambda x: f"{x:.1f}", lambda y: f"{y*100:.2f}%",
            lambda x, y: {'builder_func': build_block_swap_circuit_dd, 'mitigation_target_err': 0.0, 'builder_kwargs': {'dd_ratio': x, 'phase_drift_per_epoch': 0.0}, 't1_us': np.inf, 't2_us': np.inf, 'err_1q': 0.0, 'err_2q': y, 'spam_err': 0.0},
            f"Exp2_BS_2Q_vs_DD_deg{deg}", "Block Swap: 2Q Error vs DD"
        )
        
        # Exp 3: SPAM Error
        mat_spam[deg] = produce_2d_heatmap(
            deg, x_vals, y_vals_spam, "DD Ratio", "SPAM Error (%)",
            lambda x: f"{x:.1f}", lambda y: f"{y*100:.2f}%",
            lambda x, y: {'builder_func': build_block_swap_circuit_dd, 'mitigation_target_err': 0.0, 'builder_kwargs': {'dd_ratio': x, 'phase_drift_per_epoch': 0.0}, 't1_us': np.inf, 't2_us': np.inf, 'err_1q': 0.0, 'err_2q': 0.0, 'spam_err': y},
            f"Exp3_BS_SPAM_vs_DD_deg{deg}", "Block Swap: SPAM vs DD"
        )
        
        # Exp 4: Decoherence
        mat_dec[deg] = produce_2d_heatmap(
            deg, x_vals, y_vals_dec, "DD Ratio", r"Decoherence Rate $\Gamma = 1/T$ ($1/\mu s$)",
            lambda x: f"{x:.1f}", lambda y: f"inf" if y==0 else f"{int(1.0/y)}us",
            lambda x, y: {'builder_func': build_block_swap_circuit_dd, 'mitigation_target_err': 0.0, 'builder_kwargs': {'dd_ratio': x, 'phase_drift_per_epoch': (np.pi / 48) * (y / 0.02) if y > 0 else 0.0}, 't1_us': 1.0/y if y>0 else np.inf, 't2_us': 1.0/y if y>0 else np.inf, 'err_1q': 0.0, 'err_2q': 0.0, 'spam_err': 0.0},
            f"Exp4_BS_Decoherence_vs_DD_deg{deg}", "Block Swap: T1/T2 vs DD"
        )

    print("\nDrawing threshold plots...")
    folder = "results_blockswap"
    plot_combined_threshold_boundaries(mat_1q, x_vals, y_vals_1q, "DD Ratio", "1Q Gate Error (%)", lambda x: f"{x:.1f}", lambda y: f"{y*100:.1f}%", "Exp1_BS_Combined", "Block Swap: 1Q Error (80% Threshold)", folder)
    plot_combined_threshold_boundaries(mat_2q, x_vals, y_vals_2q, "DD Ratio", "2Q Gate Error (%)", lambda x: f"{x:.1f}", lambda y: f"{y*100:.2f}%", "Exp2_BS_Combined", "Block Swap: 2Q Error (80% Threshold)", folder)
    plot_combined_threshold_boundaries(mat_spam, x_vals, y_vals_spam, "DD Ratio", "SPAM Error (%)", lambda x: f"{x:.1f}", lambda y: f"{y*100:.2f}%", "Exp3_BS_Combined", "Block Swap: SPAM Error (80% Threshold)", folder)
    plot_combined_threshold_boundaries(mat_dec, x_vals, y_vals_dec, "DD Ratio", r"Decoherence Rate $\Gamma = 1/T$ ($1/\mu s$)", lambda x: f"{x:.1f}", lambda y: f"inf" if y==0 else f"{int(1.0/y)}us", "Exp4_BS_Combined", "Block Swap: T1/T2 (80% Threshold)", folder)

if __name__ == "__main__":
    print("====== Block SWAP noise sweeps ======\n")
    run_all_experiments()
    print("\n====== Done. Results are in results_blockswap/ ======")