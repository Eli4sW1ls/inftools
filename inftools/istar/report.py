"""Write an iSTAR analysis report (JSON + text summary + figures) to a directory.

Ported from ``examples/staple_test/infretis_istar_workflow.ipynb``.
"""

import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np


def save_analysis_report(data_dir, weight_results, weight_matrices_results, istar_global_pcross, plocs,
                         data_file="infretis_data.txt"):
    """
    Save a comprehensive analysis report to the data directory with visualizations.
    
    Parameters:
    -----------
    data_dir : str
        Directory where the report will be saved
    data_file : str
        infretis data file; its name tags the report files
    weight_results : dict
        Results from calculate_infretis_weights
    weight_matrices_results : dict
        Results from compute_weight_matrices_weights
    istar_global_pcross : float
        Global crossing probability from iSTAR analysis
    plocs : list
        Local crossing probabilities
    """
    
    # Create report dictionarynary
    report = {
        "analysis_info": {
            "timestamp": datetime.now().isoformat(),
            "data_directory": data_dir,
            "analysis_type": "iSTAR Workflow with Infretis Weights",
            "version": "2024.1"
        },
        
        "system_configuration": {
            "interfaces": weight_results['interfaces'],
            "n_interfaces": len(weight_results['interfaces']),
            "n_ensembles": len(weight_matrices_results['weight_matrix_3d']),
            "total_paths": weight_matrices_results['total_paths_processed'],
            "has_ptype_info": weight_results['has_ptype'],
        },
        
        "crossing_probabilities": {
            "istar_global_pcross": float(istar_global_pcross[0]) if hasattr(istar_global_pcross, '__len__') else float(istar_global_pcross),
            "local_pcross": plocs,
            "flux_ratios": [plocs[i+1]/plocs[i] for i in range(len(plocs)-1)]
        },
        
        "transition_statistics": weight_matrices_results['transition_summary'],
        
        "ensemble_weights": {
            f"ensemble_{i}": float(weight_matrices_results['ensemble_totals'][i])
            for i in range(len(weight_matrices_results['ensemble_totals']))
        },
        
        "transition_matrix_analysis": {
            "total_weight": float(weight_matrices_results['transition_summary']['total_weight']),
            "forward_weight_fraction": weight_matrices_results['transition_summary']['forward_weight_fraction'],
            "backward_weight_fraction": weight_matrices_results['transition_summary']['backward_weight_fraction'],
            "self_weight_fraction": weight_matrices_results['transition_summary']['self_weight_fraction'],
            "time_reversal_applied": weight_matrices_results['tr_applied']
        },
        
        "path_statistics": {
            "maxop_range": {
                "min": float(np.min(weight_results['path_data']['maxop'])),
                "max": float(np.max(weight_results['path_data']['maxop']))
            },
            "path_length_stats": {
                "min": int(np.min(weight_results['path_data']['len'])),
                "max": int(np.max(weight_results['path_data']['len'])),
                "mean": float(np.mean(weight_results['path_data']['len']))
            }
        },

        "interface_analysis": []
    }
    
    # Add per-interface analysis
    for i, intf in enumerate(weight_results['interfaces']):
        maxops = weight_results['path_data']['maxop'][:, 0]
        n_crossing = int(np.sum(maxops >= intf))
        
        interface_stats = {
            "interface_index": i,
            "position": float(intf),
            "paths_crossing": n_crossing,
            "local_pcross": plocs[i] if i < len(plocs) else None
        }
        
        if i < len(plocs) - 1:
            interface_stats["flux_ratio_to_next"] = plocs[i+1] / plocs[i]
            
        report["interface_analysis"].append(interface_stats)

    # Add transition matrix summary (2D matrix)
    w_matrix_2d = weight_matrices_results['weight_matrix_2d']
    report["transition_matrix_2d"] = {
        "shape": list(w_matrix_2d.shape),
        "total_weight": float(np.sum(w_matrix_2d)),
        "non_zero_elements": int(np.count_nonzero(w_matrix_2d)),
        "matrix_data": w_matrix_2d.tolist()  # Full matrix as nested list
    }
    
    # Add detailed ensemble analysis
    ensemble_details = {}
    for i in range(len(weight_matrices_results['weight_matrix_3d'])):
        w_ens = weight_matrices_results['weight_matrix_3d'][i]
        ensemble_details[f"ensemble_{i}"] = {
            "total_weight": float(np.sum(w_ens)),
            "non_zero_transitions": int(np.count_nonzero(w_ens)),
            "dominant_transitions": []
        }
        
        # Find top 5 transitions by weight for this ensemble
        flat_indices = np.argsort(w_ens.flatten())[-5:]
        for flat_idx in reversed(flat_indices):
            if w_ens.flat[flat_idx] > 0:
                row, col = np.unravel_index(flat_idx, w_ens.shape)
                ensemble_details[f"ensemble_{i}"]["dominant_transitions"].append({
                    "from_interface": int(row),
                    "to_interface": int(col),
                    "weight": float(w_ens[row, col])
                })
    
    report["ensemble_analysis"] = ensemble_details
    
    # Create visualizations
    create_analysis_plots(data_dir, weight_results, weight_matrices_results, istar_global_pcross, plocs, report)
    
    # Save JSON report (named after the data file, e.g. infretis_data)
    tag = os.path.splitext(os.path.basename(str(data_file)))[0]
    report_file = os.path.join(data_dir, f"istar_analysis_report_{tag}.json")
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2)
    
    # Save human-readable summary
    summary_file = os.path.join(data_dir, f"istar_analysis_summary_{tag}.txt")
    with open(summary_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("iSTAR ANALYSIS SUMMARY REPORT\n")
        f.write("="*80 + "\n")
        f.write(f"Generated: {report['analysis_info']['timestamp']}\n")
        f.write(f"Data Directory: {data_dir}\n")
        f.write(f"Analysis Type: {report['analysis_info']['analysis_type']}\n\n")
        
        f.write("SYSTEM CONFIGURATION\n")
        f.write("-" * 40 + "\n")
        f.write(f"Number of interfaces: {report['system_configuration']['n_interfaces']}\n")
        f.write(f"Interface positions: {report['system_configuration']['interfaces']}\n")
        f.write(f"Total paths processed: {report['system_configuration']['total_paths']}\n")
        f.write(f"Has ptype information: {report['system_configuration']['has_ptype_info']}\n\n")
        
        f.write("CROSSING PROBABILITIES\n")
        f.write("-" * 40 + "\n")
        f.write(f"Global crossing probability (iSTAR): {report['crossing_probabilities']['istar_global_pcross']:.8e}\n")
        f.write("Local crossing probabilities:\n")
        for i, ploc in enumerate(report['crossing_probabilities']['local_pcross']):
            f.write(f"  Interface {i} (λ={report['system_configuration']['interfaces'][i]:.3f}): {ploc:.8e}\n")
        f.write("\nFlux ratios (P[i+1]/P[i]):\n")
        for i, ratio in enumerate(report['crossing_probabilities']['flux_ratios']):
            f.write(f"  λ{i} → λ{i+1}: {ratio:.6f}\n")
        f.write("\n")
        
        f.write("TRANSITION STATISTICS\n")
        f.write("-" * 40 + "\n")
        f.write(f"Total weight: {report['transition_matrix_analysis']['total_weight']:.1f}\n")
        f.write(f"Forward transitions: {report['transition_matrix_analysis']['forward_weight_fraction']:.1%}\n")
        f.write(f"Backward transitions: {report['transition_matrix_analysis']['backward_weight_fraction']:.1%}\n")
        f.write(f"Self transitions: {report['transition_matrix_analysis']['self_weight_fraction']:.1%}\n")
        f.write(f"Time-reversal symmetry applied: {report['transition_matrix_analysis']['time_reversal_applied']}\n\n")
        
        f.write("ENSEMBLE WEIGHTS\n")
        f.write("-" * 40 + "\n")
        for ens, weight in report['ensemble_weights'].items():
            f.write(f"{ens}: {weight:.1f}\n")
        f.write("\n")
        
        f.write("PATH STATISTICS\n")
        f.write("-" * 40 + "\n")
        f.write(f"Order parameter range: {report['path_statistics']['maxop_range']['min']:.6f} to {report['path_statistics']['maxop_range']['max']:.6f}\n")
        f.write(f"Path length range: {report['path_statistics']['path_length_stats']['min']} to {report['path_statistics']['path_length_stats']['max']} (mean: {report['path_statistics']['path_length_stats']['mean']:.1f})\n\n")
        
        f.write("INTERFACE ANALYSIS\n")
        f.write("-" * 40 + "\n")
        for intf_data in report['interface_analysis']:
            f.write(f"Interface {intf_data['interface_index']} (λ={intf_data['position']:.3f}):\n")
            f.write(f"  Paths crossing: {intf_data['paths_crossing']}\n")
            if intf_data['local_pcross'] is not None:
                f.write(f"  Local P_cross: {intf_data['local_pcross']:.8e}\n")
            if 'flux_ratio_to_next' in intf_data:
                f.write(f"  Flux ratio to next: {intf_data['flux_ratio_to_next']:.6f}\n")
            f.write("\n")
        
        f.write("VISUALIZATIONS\n")
        f.write("-" * 40 + "\n")
        f.write("The following plots have been generated:\n")
        f.write("• crossing_probabilities.png - Local crossing probabilities vs interface position\n")
        f.write("• flux_ratios.png - Flux ratios between consecutive interfaces\n")
        f.write("• transition_matrix_heatmap.png - 2D transition matrix visualization\n")
        f.write("• ensemble_weights.png - Weight distribution across ensembles\n")
        f.write("• path_statistics.png - Path length and order parameter distributions\n")
        f.write("• transition_fractions.png - Forward/backward/self transition fractions\n")
        f.write("\n")
        
        f.write("="*80 + "\n")
        f.write("Analysis complete. See istar_analysis_report.json for detailed data.\n")
    
    print(f"Analysis report saved to:")
    print(f"  JSON format: {report_file}")
    print(f"  Summary format: {summary_file}")
    print(f"  Visualizations: {data_dir}/plots/")
    
    return report_file, summary_file


def create_analysis_plots(data_dir, weight_results, weight_matrices_results, istar_global_pcross, plocs, report):
    """Create visualization plots for the analysis results."""
    
    # Create plots directory
    plots_dir = os.path.join(data_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # Set up matplotlib parameters
    plt.style.use('default')
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 12
    
    # 1. Crossing probabilities plot
    fig, ax = plt.subplots(figsize=(10, 6))
    interfaces = weight_results['interfaces'][:len(plocs)]
    ax.semilogy(interfaces, plocs, 'bo-', linewidth=2, markersize=8, label='Local P_cross')
    ax.axhline(y=float(istar_global_pcross[0]) if hasattr(istar_global_pcross, '__len__') else float(istar_global_pcross), 
               color='red', linestyle='--', linewidth=2, label=f'Global P_cross (iSTAR) = {float(istar_global_pcross[0]) if hasattr(istar_global_pcross, "__len__") else float(istar_global_pcross):.2e}')
    ax.set_xlabel('Interface Position (λ)')
    ax.set_ylabel('Crossing Probability')
    ax.set_title('Crossing Probabilities vs Interface Position')
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "crossing_probabilities.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Flux ratios plot
    if len(plocs) > 1:
        fig, ax = plt.subplots(figsize=(10, 6))
        flux_ratios = [plocs[i+1]/plocs[i] for i in range(len(plocs)-1)]
        transition_labels = [f'λ{i} → λ{i+1}' for i in range(len(flux_ratios))]
        bars = ax.bar(transition_labels, flux_ratios, color='skyblue', edgecolor='navy', alpha=0.7)
        ax.set_ylabel('Flux Ratio P[i+1]/P[i]')
        ax.set_title('Flux Ratios Between Consecutive Interfaces')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, ratio in zip(bars, flux_ratios):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{ratio:.3f}', ha='center', va='bottom')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, "flux_ratios.png"), dpi=300, bbox_inches='tight')
        plt.close()
    
    # 3. Transition matrix heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    w_matrix_2d = weight_matrices_results['weight_matrix_2d']
    im = ax.imshow(w_matrix_2d, cmap='viridis', aspect='auto')
    ax.set_xlabel('To Interface')
    ax.set_ylabel('From Interface')
    ax.set_title('2D Transition Weight Matrix')
    
    # Add interface labels
    n_intf = len(weight_results['interfaces'])
    ax.set_xticks(range(n_intf))
    ax.set_yticks(range(n_intf))
    ax.set_xticklabels([f'λ{i}' for i in range(n_intf)])
    ax.set_yticklabels([f'λ{i}' for i in range(n_intf)])
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Weight')
    
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "transition_matrix_heatmap.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Ensemble weights plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ensemble_totals = weight_matrices_results['ensemble_totals']
    ensemble_labels = [f'Ensemble {i}' for i in range(len(ensemble_totals))]
    bars = ax.bar(ensemble_labels, ensemble_totals, color='lightcoral', edgecolor='darkred', alpha=0.7)
    ax.set_ylabel('Total Weight')
    ax.set_title('Weight Distribution Across Ensembles')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, weight in zip(bars, ensemble_totals):
        height = bar.get_height()
        if height > 0:
            ax.text(bar.get_x() + bar.get_width()/2., height + max(ensemble_totals)*0.01,
                   f'{weight:.0f}', ha='center', va='bottom', rotation=0)
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "ensemble_weights.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. Path statistics plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Path lengths histogram
    path_lengths = weight_results['path_data']['len'][:, 0]
    ax1.hist(path_lengths, bins=50, alpha=0.7, color='green', edgecolor='black')
    ax1.set_xlabel('Path Length')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Path Length Distribution')
    ax1.grid(True, alpha=0.3)
    
    # Order parameter histogram
    maxops = weight_results['path_data']['maxop'][:, 0]
    ax2.hist(maxops, bins=50, alpha=0.7, color='orange', edgecolor='black')
    ax2.set_xlabel('Maximum Order Parameter')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Order Parameter Distribution')
    ax2.grid(True, alpha=0.3)
    
    # Add interface lines to order parameter plot
    for i, intf in enumerate(weight_results['interfaces']):
        ax2.axvline(x=intf, color='red', linestyle='--', alpha=0.7, label=f'λ{i}' if i < 3 else '')
    if len(weight_results['interfaces']) <= 3:
        ax2.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "path_statistics.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 6. Transition fractions pie chart
    fig, ax = plt.subplots(figsize=(8, 8))
    transition_summary = weight_matrices_results['transition_summary']
    
    labels = ['Forward\nTransitions', 'Backward\nTransitions', 'Self\nTransitions']
    sizes = [
        transition_summary['forward_weight_fraction'],
        transition_summary['backward_weight_fraction'],
        transition_summary['self_weight_fraction']
    ]
    colors = ['lightblue', 'lightgreen', 'lightyellow']
    explode = (0.05, 0.05, 0.05)  # slightly separate all slices
    
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
                                     explode=explode, shadow=True, startangle=90)
    
    ax.set_title('Transition Weight Fractions')
    
    # Make percentage text more readable
    for autotext in autotexts:
        autotext.set_color('black')
        autotext.set_fontweight('bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "transition_fractions.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Generated 6 visualization plots in {plots_dir}/")
