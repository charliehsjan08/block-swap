"""All noise sources together, for both architectures, with every cross-chip CX teleported.

    python sweep_combined.py --quick   # small grid, a few seconds to a minute
    python sweep_combined.py           # full grid, intended for a cluster
"""
import os
import sys
import warnings
import numpy as np
import matplotlib.pyplot
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

warnings.filterwarnings("ignore", category=DeprecationWarning)

from qft_experiment_harness import (
    get_zne_mitigated_fidelity, build_block_swap_circuit_dd, build_test_circuit_dd)

LOCAL_TEST_MODE = "--quick" in sys.argv

if LOCAL_TEST_MODE:
    print("Quick mode: small grid, 100 shots")
    DEGREES_TO_TEST = [4]
    STEPS = 3
    SHOTS = 100
else:
    print("Full mode: 8 degrees, 11 x 11 grid, 3000 shots")
    DEGREES_TO_TEST = list(range(8))
    STEPS = 11
    SHOTS = 3000

OUTPUT_DIR = "results_combined_noise"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def produce_2d_heatmap(target_degree, architecture, x_values, y_values, x_label, y_label, 
                       x_tick_format, y_tick_format, config_mapper, filename, title):
    print(f"[{title}] - {architecture} | Degree {target_degree}")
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
    plt.savefig(f'{OUTPUT_DIR}/{filename}.png', dpi=300)
    np.save(f'{OUTPUT_DIR}/{filename}.npy', fidelity_matrix)
    plt.close()

    return fidelity_matrix

def plot_combined_threshold_boundaries(matrices_by_degree, x_values, y_values, x_label, y_label, 
                                       x_tick_format, y_tick_format, filename, title, threshold=0.8):
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.get_cmap('tab10').colors
    legend_lines = []
    
    for deg, data in matrices_by_degree.items():
        color = colors[deg % len(colors)]
        rows, cols = data.shape
        legend_lines.append(mlines.Line2D([], [], color=color, lw=3, label=f'Degree {deg}'))
        
        for i in range(rows):
            for j in range(cols):
                if j < cols - 1 and (data[i, j] >= threshold) != (data[i, j+1] >= threshold):
                    ax.plot([j + 0.5, j + 0.5], [i - 0.5, i + 0.5], color=color, lw=3)
                if i < rows - 1 and (data[i, j] >= threshold) != (data[i+1, j] >= threshold):
                    ax.plot([j - 0.5, j + 0.5], [i + 0.5, i + 0.5], color=color, lw=3)

    _apply_plot_styling(ax, x_values, y_values, x_label, y_label, x_tick_format, y_tick_format, title, legend_lines)
    plt.savefig(f'{OUTPUT_DIR}/{filename}.png', dpi=300)
    plt.close()

def plot_superimposed_threshold_boundaries(mat_pure_telegate, mat_bs, x_values, y_values, x_label, y_label, 
                                           x_tick_format, y_tick_format, filename, title, threshold=0.8):
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.get_cmap('tab10').colors
    legend_lines = []
    
    legend_lines.append(mlines.Line2D([], [], color='black', lw=2, linestyle='-', label='Pure Telegate Arch'))
    legend_lines.append(mlines.Line2D([], [], color='black', lw=2, linestyle='--', label='Block Swap Arch'))

    for deg, data in mat_pure_telegate.items():
        color = colors[deg % len(colors)]
        legend_lines.append(mlines.Line2D([], [], color=color, lw=2, label=f'Degree {deg}'))
        rows, cols = data.shape
        for i in range(rows):
            for j in range(cols):
                if j < cols - 1 and (data[i, j] >= threshold) != (data[i, j+1] >= threshold):
                    ax.plot([j + 0.5, j + 0.5], [i - 0.5, i + 0.5], color=color, lw=2, linestyle='-')
                if i < rows - 1 and (data[i, j] >= threshold) != (data[i+1, j] >= threshold):
                    ax.plot([j - 0.5, j + 0.5], [i + 0.5, i + 0.5], color=color, lw=2, linestyle='-')

    for deg, data in mat_bs.items():
        color = colors[deg % len(colors)]
        rows, cols = data.shape
        for i in range(rows):
            for j in range(cols):
                if j < cols - 1 and (data[i, j] >= threshold) != (data[i, j+1] >= threshold):
                    ax.plot([j + 0.5, j + 0.5], [i - 0.5, i + 0.5], color=color, lw=2, linestyle='--')
                if i < rows - 1 and (data[i, j] >= threshold) != (data[i+1, j] >= threshold):
                    ax.plot([j - 0.5, j + 0.5], [i + 0.5, i + 0.5], color=color, lw=2, linestyle='--')

    _apply_plot_styling(ax, x_values, y_values, x_label, y_label, x_tick_format, y_tick_format, title, legend_lines)
    plt.savefig(f'{OUTPUT_DIR}/{filename}.png', dpi=300)
    plt.close()

def _apply_plot_styling(ax, x_values, y_values, x_label, y_label, x_tick_format, y_tick_format, title, legend_lines):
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
    
    ax.legend(handles=legend_lines, loc='upper left', bbox_to_anchor=(1.05, 1))
    plt.tight_layout()

def run_combined_noise_experiment():
    # X: DD Ratio (0~1, step=0.1)
    x_vals = np.linspace(0.0, 1.0, STEPS)
    
    y_vals = np.linspace(0.0, 1.0, STEPS)
    
    MAX_1Q = 0.01
    MAX_2Q = 0.025
    MAX_SPAM = 0.025
    MAX_DEC_RATE = 0.05

    def get_combined_noise_params(y_scale):
        y_1q = y_scale * MAX_1Q
        y_2q = y_scale * MAX_2Q
        y_spam = y_scale * MAX_SPAM
        y_dec_rate = y_scale * MAX_DEC_RATE
        
        drift = (np.pi / 48) * (y_dec_rate / 0.02) if y_dec_rate > 0 else 0.0
        t_us = 1.0 / y_dec_rate if y_dec_rate > 0 else np.inf
        
        return y_1q, y_2q, y_spam, drift, t_us

    def combined_map(builder_func):
        def mapper(x_dd, y_scale):
            y_1q, y_2q, y_spam, drift, t_us = get_combined_noise_params(y_scale)
            return {
                'builder_func': builder_func,
                'builder_kwargs': {'dd_ratio': x_dd, 'phase_drift_per_epoch': drift},
                't1_us': t_us, 't2_us': t_us,
                'err_1q': y_1q, 'err_2q': y_2q, 'spam_err': y_spam,
                'mitigation_target_err': 0.02 if y_spam > 0 else 0.0
            }
        return mapper

    mat_pure_telegate = {}
    mat_bs = {}
    
    exp_name = "Combined All Noise Sources"
    exp_id = "Exp_AllNoise"
    
    x_label = "DD Ratio"
    y_label = "Combined Noise Scale (% of Max Noise)"
    x_fmt = lambda x: f"{x:.1f}"
    y_fmt = lambda y: f"{y*100:.0f}%"

    for deg in DEGREES_TO_TEST:
        mat_pure_telegate[deg] = produce_2d_heatmap(
            deg, "Pure Telegate", x_vals, y_vals, x_label, y_label, x_fmt, y_fmt,
            combined_map(build_test_circuit_dd), f"{exp_id}_PureTelegate_deg{deg}", f"Pure Telegate: {exp_name}"
        )
        
        mat_bs[deg] = produce_2d_heatmap(
            deg, "BlockSwap", x_vals, y_vals, x_label, y_label, x_fmt, y_fmt,
            combined_map(build_block_swap_circuit_dd), f"{exp_id}_BlockSwap_deg{deg}", f"Block Swap: {exp_name}"
        )

    print(f"\n[{exp_name}] Drawing threshold plots...")
    
    plot_combined_threshold_boundaries(
        mat_pure_telegate, x_vals, y_vals, x_label, y_label, x_fmt, y_fmt,
        f"{exp_id}_PureTelegate_Combined", f"Pure Telegate: {exp_name} (80% Threshold)"
    )
    plot_combined_threshold_boundaries(
        mat_bs, x_vals, y_vals, x_label, y_label, x_fmt, y_fmt,
        f"{exp_id}_BlockSwap_Combined", f"Block Swap: {exp_name} (80% Threshold)"
    )
    plot_superimposed_threshold_boundaries(
        mat_pure_telegate, mat_bs, x_vals, y_vals, x_label, y_label, x_fmt, y_fmt,
        f"{exp_id}_Superimposed_Combined", f"Comparison: {exp_name} (80% Threshold)"
    )

if __name__ == "__main__":
    print("====== Combined-noise sweep: pure Telegate and Block SWAP ======\n")
    run_combined_noise_experiment()
    print("\n====== Done. Results are in results_combined_noise/ ======")