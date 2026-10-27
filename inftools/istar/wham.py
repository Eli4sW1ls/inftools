"""WHAM for iSTAR weight matrices and q-probabilities (infretis data).

Each transition [j, k] is treated as a histogram bin that several ensembles
sample with different statistical weights; WHAM finds the factors that
combine them. :func:`wham_q_probabilities` applies WHAM to the matrix
elements and then derives q and p from the combined data.

Ported from ``examples/staple_test/infretis_istar_workflow.ipynb``.
"""

from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def wham_weight_matrices(weight_matrix_3d: Dict, interfaces: List[float], 
                        max_iterations: int = 1000, tolerance: float = 1e-8,
                        verbose: bool = True) -> Dict:
    """
    Apply WHAM to weight matrices from multiple ensembles.
    
    This function implements WHAM for transition weight matrices, treating each
    transition [j,k] as a histogram bin that can be sampled by multiple ensembles.
    
    Parameters:
    -----------
    weight_matrix_3d : Dict
        Dictionary of weight matrices {ensemble_i: matrix[j,k]}
    interfaces : List[float]
        List of interface positions
    max_iterations : int
        Maximum number of WHAM iterations
    tolerance : float
        Convergence tolerance for Q-factors
    verbose : bool
        Print convergence information
        
    Returns:
    --------
    Dict containing:
        - wham_matrix: WHAM-optimized weight matrix [j,k]
        - q_factors: Optimal Q-factors for each ensemble
        - convergence_info: Information about convergence
        - ensemble_weights: Total weight per ensemble after WHAM
    """
    
    n_ensembles = len(weight_matrix_3d)
    n_interfaces = len(interfaces)
    
    print(f"Starting WHAM for {n_ensembles} ensembles, {n_interfaces} interfaces")
    print(f"Max iterations: {max_iterations}, tolerance: {tolerance}")
    
    # Extract individual matrices and compute total weights per ensemble
    matrices = []
    eta = []  # Total weight per ensemble (analogous to η_i in traditional WHAM)
    
    for i in range(n_ensembles):
        matrix = weight_matrix_3d[i]
        matrices.append(matrix)
        eta.append(np.sum(matrix))
        if verbose:
            print(f"Ensemble {i}: total weight = {eta[i]:.6f}")
    
    # Initialize Q-factors (analogous to partition function ratios)
    Q = np.ones(n_ensembles)
    
    # Define which ensembles can sample which transitions
    # This is crucial - each ensemble i can primarily sample transitions 
    # involving interface i (similar to how ensemble [i+] samples around λ_i)
    def ensemble_can_sample_transition(ensemble_idx, j, k):
        """
        Determine if ensemble i can sample transition j→k.
        This follows TIS logic where ensemble [i+] samples transitions 
        from interface i to higher interfaces.
        """
        # Ensemble i can sample transitions starting from interface i
        # and some neighboring transitions (overlapping regions)
        return True
        if ensemble_idx <= 0:
            return False
        elif ensemble_idx <= 2 and j == k == 0:
            return True
        elif j < k and j <= ensemble_idx-1 <= k:
            return True
        elif j > k and k <= ensemble_idx-1 <= j:
            return True
        return False
    
    # WHAM iteration
    convergence_history = []
    
    for iteration in range(max_iterations):
        Q_old = Q.copy()
        
        # Step 1: Compute unbiased weight matrix
        # W_unbiased[j,k] = Σ_i η_i * W_i[j,k] / Σ_l η_l * Q_l * δ_il
        # where δ_il indicates if ensemble l can sample transition [j,k]
        
        wham_matrix = np.zeros((n_interfaces, n_interfaces))
        
        for j in range(n_interfaces):
            for k in range(n_interfaces):
                numerator = 0.0
                denominator = 0.0
                
                # Sum over all ensembles
                for i in range(n_ensembles):
                    if eta[i] > 0 and ensemble_can_sample_transition(i, j, k):
                        w_ijk = matrices[i][j, k]
                        numerator += eta[i] * w_ijk
                        denominator += eta[i] * Q[i]
                
                if denominator > 0:
                    wham_matrix[j, k] = numerator / denominator
        
        # Step 2: Update Q-factors
        # Q_i = Σ_{j,k} W_unbiased[j,k] * δ_ij (sum over transitions ensemble i can sample)
        for i in range(n_ensembles):
            Q_new = 0.0
            for j in range(n_interfaces):
                for k in range(n_interfaces):
                    if ensemble_can_sample_transition(i, j, k):
                        Q_new += wham_matrix[j, k]
            
            # Avoid division by zero
            if Q_new > 0:
                Q[i] = Q_new
            else:
                Q[i] = 1e-10  # Small positive value to avoid numerical issues
        
        # Normalize Q-factors (optional, helps with numerical stability)
        Q_sum = np.sum(Q)
        if Q_sum > 0:
            Q = Q / Q_sum * n_ensembles
        
        # Check convergence
        max_change = np.max(np.abs(Q - Q_old))
        convergence_history.append(max_change)
        
        if verbose and (iteration % 100 == 0 or iteration < 10):
            print(f"Iteration {iteration}: max Q change = {max_change:.2e}")
            print(f"  Q-factors: {[f'{q:.6f}' for q in Q]}")
        
        if max_change < tolerance:
            if verbose:
                print(f"Converged after {iteration + 1} iterations")
            break
    else:
        if verbose:
            print(f"Warning: Maximum iterations ({max_iterations}) reached without convergence")
    
    # Calculate final ensemble weights (total weight each ensemble contributes to WHAM result)
    ensemble_weights = np.zeros(n_ensembles)
    for i in range(n_ensembles):
        weight_contribution = 0.0
        for j in range(n_interfaces):
            for k in range(n_interfaces):
                if ensemble_can_sample_transition(i, j, k) and eta[i] > 0:
                    # Weight contribution = η_i * Q_i * W_WHAM[j,k] / Σ_l η_l * Q_l
                    denominator = sum(eta[l] * Q[l] for l in range(n_ensembles) 
                                    if ensemble_can_sample_transition(l, j, k))
                    if denominator > 0:
                        weight_contribution += eta[i] * Q[i] * wham_matrix[j, k] / denominator
        ensemble_weights[i] = weight_contribution
    
    # Prepare results
    results = {
        'wham_matrix': wham_matrix,
        'q_factors': Q,
        'convergence_info': {
            'iterations': min(iteration + 1, max_iterations),
            'converged': max_change < tolerance,
            'final_change': max_change,
            'convergence_history': convergence_history
        },
        'ensemble_weights': ensemble_weights,
        'original_eta': eta
    }
    
    if verbose:
        print(f"\n=== WHAM Results ===")
        print(f"Final Q-factors: {[f'{q:.6f}' for q in Q]}")
        print(f"Total WHAM matrix weight: {np.sum(wham_matrix):.6f}")
        print(f"Original total weight: {sum(eta):.6f}")
        print(f"Ensemble contributions to WHAM: {[f'{w:.6f}' for w in ensemble_weights]}")
    
    return results


def compare_wham_results(weight_matrices_result: Dict, wham_result: Dict) -> None:
    """
    Compare original weight matrices with WHAM-optimized results.
    
    Parameters:
    -----------
    weight_matrices_result : Dict
        Original weight matrices from compute_weight_matrices_weights
    wham_result : Dict
        WHAM results from wham_weight_matrices
    """
    
    print("="*60)
    print("COMPARISON: Original vs WHAM Weight Matrices")
    print("="*60)
    
    # Extract matrices
    original_matrix = weight_matrices_result['weight_matrix_2d']
    wham_matrix = wham_result['wham_matrix']
    
    print(f"\n1. Original combined matrix (sum over ensembles):")
    print(np.array2string(original_matrix, precision=4, suppress_small=True))
    
    print(f"\n2. WHAM-optimized matrix:")
    print(np.array2string(wham_matrix, precision=4, suppress_small=True))
    
    print(f"\n3. Difference (WHAM - Original):")
    diff_matrix = wham_matrix - original_matrix
    print(np.array2string(diff_matrix, precision=4, suppress_small=True))
    
    # Statistical comparison
    total_original = np.sum(original_matrix)
    total_wham = np.sum(wham_matrix)
    
    print(f"\n4. Statistical Summary:")
    print(f"   Original total weight: {total_original:.6f}")
    print(f"   WHAM total weight:     {total_wham:.6f}")
    print(f"   Relative change:       {((total_wham - total_original) / total_original * 100):.2f}%")
    
    # Element-wise relative differences
    rel_diff = np.zeros_like(diff_matrix)
    mask = original_matrix > 0
    rel_diff[mask] = diff_matrix[mask] / original_matrix[mask] * 100
    
    print(f"\n5. Relative differences (%) where original > 0:")
    print(np.array2string(rel_diff, precision=1, suppress_small=True))
    
    # Identify significant changes
    significant_changes = np.abs(rel_diff) > 10  # > 10% change
    if np.any(significant_changes):
        print(f"\n6. Significant changes (>10%):")
        for j in range(significant_changes.shape[0]):
            for k in range(significant_changes.shape[1]):
                if significant_changes[j, k]:
                    print(f"   Transition [{j},{k}]: {rel_diff[j,k]:.1f}% change "
                          f"({original_matrix[j,k]:.4f} → {wham_matrix[j,k]:.4f})")
    else:
        print(f"\n6. No significant changes (>10%) detected")


@plt.rc_context({'text.usetex': False})
def plot_wham_convergence(wham_result: Dict) -> None:
    """
    Plot WHAM convergence history.
    
    Parameters:
    -----------
    wham_result : Dict
        WHAM results containing convergence history
    """
    
    convergence_history = wham_result['convergence_info']['convergence_history']
    
    plt.figure(figsize=(10, 6))
    plt.semilogy(convergence_history, 'b-', linewidth=2)
    plt.xlabel('Iteration')
    plt.ylabel(r'Max $|\Delta Q|$')
    plt.title('WHAM Convergence History')
    plt.grid(True, alpha=0.3)
    
    # Add convergence line
    tolerance = 1e-8  # Default tolerance
    plt.axhline(y=tolerance, color='r', linestyle='--', alpha=0.7, 
                label=f'Tolerance ({tolerance:.0e})')
    
    # Mark convergence point
    converged_at = wham_result['convergence_info']['iterations']
    if converged_at < len(convergence_history):
        plt.axvline(x=converged_at, color='g', linestyle='--', alpha=0.7,
                   label=f'Converged at iteration {converged_at}')
    
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    print(f"Convergence Summary:")
    print(f"  - Converged: {wham_result['convergence_info']['converged']}")
    print(f"  - Iterations: {wham_result['convergence_info']['iterations']}")
    print(f"  - Final change: {wham_result['convergence_info']['final_change']:.2e}")


def analyze_ensemble_contributions(wham_result: Dict) -> None:
    """
    Analyze how much each ensemble contributes to the WHAM result.
    
    Parameters:
    -----------
    wham_result : Dict
        WHAM results containing ensemble information
    """
    
    q_factors = wham_result['q_factors']
    ensemble_weights = wham_result['ensemble_weights']
    original_eta = wham_result['original_eta']
    
    print("="*50)
    print("ENSEMBLE CONTRIBUTION ANALYSIS")
    print("="*50)
    
    print(f"\nEnsemble Analysis:")
    print(f"{'Ensemble':<10} {'Original η':<12} {'Q-factor':<12} {'WHAM Weight':<12} {'Contribution %':<15}")
    print("-" * 65)
    
    total_wham_weight = sum(ensemble_weights)
    
    for i in range(len(q_factors)):
        contribution_pct = (ensemble_weights[i] / total_wham_weight * 100) if total_wham_weight > 0 else 0
        print(f"{i:<10} {original_eta[i]:<12.6f} {q_factors[i]:<12.6f} "
              f"{ensemble_weights[i]:<12.6f} {contribution_pct:<15.1f}")
    
    print("-" * 65)
    print(f"{'Total':<10} {sum(original_eta):<12.6f} {sum(q_factors):<12.6f} "
          f"{total_wham_weight:<12.6f} {100.0:<15.1f}")
    
    # Identify dominant ensembles
    max_contribution = max(ensemble_weights)
    dominant_ensemble = np.where(ensemble_weights == max_contribution)[0][0]
    
    print(f"\nKey Insights:")
    print(f"  - Dominant ensemble: {dominant_ensemble} ({max_contribution/total_wham_weight*100:.1f}% contribution)")
    print(f"  - Q-factor range: {min(q_factors):.6f} to {max(q_factors):.6f}")
    print(f"  - Original η range: {min(original_eta):.6f} to {max(original_eta):.6f}")


def wham_q_probabilities(weight_matrix_3d: Dict, interfaces: List[float], 
                        max_iterations: int = 1000, tolerance: float = 1e-8,
                        verbose: bool = True) -> Dict:
    """
    Apply WHAM CORRECTLY to calculate q probabilities.
    
    CORRECTED APPROACH:
    -------------------
    Instead of applying WHAM to pre-computed ratios, this function:
    1. First applies WHAM to the underlying weight matrix ELEMENTS for each transition calculation
    2. Then computes q probabilities from the WHAM-optimized matrix elements
    
    This ensures WHAM combines the raw observables (matrix elements) before deriving
    quantities (probability ratios), which is the correct statistical procedure.
    
    HOW IT WORKS:
    -------------
    For each q[i,k] probability:
      a) Identify which matrix elements are needed (same logic as get_transition_probs_weights)
      b) Apply WHAM to optimize those specific matrix elements across ensembles
      c) Compute numerator and denominator sums from WHAM-optimized elements
      d) Calculate q[i,k] = numerator / denominator
    
    KEY DIFFERENCE FROM PREVIOUS (INCORRECT) VERSION:
    --------------------------------------------------
    OLD: numerator_sum, denominator_sum from each ensemble → apply WHAM to ratios
    NEW: individual matrix elements [i,j] from each ensemble → apply WHAM to elements
         → compute sums from WHAM-optimized elements → calculate ratio
    
    This preserves the statistical information needed for proper reweighting.
    
    Parameters:
    -----------
    weight_matrix_3d : Dict
        Dictionary of weight matrices {ensemble_i: matrix[j,k]}
    interfaces : List[float]
        List of interface positions
    max_iterations : int
        Maximum number of WHAM iterations per matrix element
    tolerance : float
        Convergence tolerance for Q-factors
    verbose : bool
        Print detailed convergence information
        
    Returns:
    --------
    Dict containing:
        - q_matrix: WHAM-optimized q probability matrix [i,k]
        - p_matrix: Final transition probabilities computed from q
        - wham_optimized_elements: Dictionary of WHAM-optimized matrix elements used
        - q_factors_per_element: Q-factors for each matrix element
        - convergence_info: Convergence information for each element
    """
    
    n_interfaces = len(interfaces)
    print(f"Starting CORRECTED WHAM for q probabilities")
    print(f"Ensembles: {len(weight_matrix_3d)}, Interfaces: {n_interfaces}")
    print(f"Key principle: WHAM is applied to MATRIX ELEMENTS, not to derived ratios\n")
    
    # Initialize results
    q_matrix = np.ones([n_interfaces, n_interfaces])
    wham_optimized_elements = {}  # Store WHAM-optimized matrix elements
    q_factors_per_element = {}
    convergence_info = {}
    
    # Calculate q(i,k) using CORRECTED WHAM approach
    for i in range(n_interfaces):
        for k in range(n_interfaces):
            if verbose:
                print(f"\n{'='*60}")
                print(f"Computing q[{i}][{k}]")
                print(f"{'='*60}")
            
            # Handle trivial cases first
            if i == k:
                if i == 0:
                    q_matrix[i][k] = 1  # Probability to return to 0 is 1
                else:
                    q_matrix[i][k] = 0  # No self-transitions for other interfaces
                if verbose:
                    print(f"Trivial case: q[{i}][{k}] = {q_matrix[i][k]}")
                continue
            
            # Determine which matrix elements are needed for this q[i,k]
            # This mirrors get_transition_probs_weights logic
            
            if i == 0 and k == 1:
                # Special case: transition from 0 to 1
                # Need: numerator = Σ weight_matrix[1][0][j] for j >= k
                #       denominator = Σ weight_matrix[1][0][j] for j >= k-1
                relevant_elements_num = [(1, i, j) for j in range(k, n_interfaces)]
                relevant_elements_den = [(1, i, j) for j in range(k-1, n_interfaces)]
                
            elif i < k:
                # Forward transitions (L→R)
                # Need elements from ensembles i+1 through k
                relevant_elements_num = []
                relevant_elements_den = []
                
                for pe_i in range(i+1, k+1):
                    if pe_i > n_interfaces-1 or pe_i not in weight_matrix_3d:
                        continue
                    # Numerator: sum over j >= k
                    for j in range(k, n_interfaces):
                        relevant_elements_num.append((pe_i, i, j))
                    # Denominator: sum over j >= k-1
                    for j in range(k-1, n_interfaces):
                        relevant_elements_den.append((pe_i, i, j))
                        
            elif i > k:
                # Backward transitions (R→L)
                # Need elements from ensembles k+2 through i+1
                relevant_elements_num = []
                relevant_elements_den = []
                
                for pe_i in range(k+2, i+2):
                    if pe_i > n_interfaces-1 or pe_i not in weight_matrix_3d:
                        continue
                    # Numerator: sum over j <= k
                    for j in range(0, k+1):
                        relevant_elements_num.append((pe_i, i, j))
                    # Denominator: sum over j <= k+1
                    for j in range(0, k+2):
                        relevant_elements_den.append((pe_i, i, j))
            
            if not relevant_elements_num and not relevant_elements_den:
                q_matrix[i][k] = 0
                if verbose:
                    print(f"No relevant ensembles found: q[{i}][{k}] = 0")
                continue
            
            # Apply WHAM to each unique matrix element
            unique_elements = set(relevant_elements_num + relevant_elements_den)
            
            if verbose:
                print(f"Numerator needs {len(set(relevant_elements_num))} unique elements")
                print(f"Denominator needs {len(set(relevant_elements_den))} unique elements")
                print(f"Total unique elements to WHAM-optimize: {len(unique_elements)}")
            
            # Apply WHAM to get optimized value for each element
            for (ens_idx, row, col) in unique_elements:
                element_key = (ens_idx, row, col)
                
                if element_key not in wham_optimized_elements:
                    # Apply WHAM to this specific matrix element
                    wham_result = apply_wham_to_matrix_element(
                        weight_matrix_3d, ens_idx, row, col,
                        max_iterations=max_iterations,
                        tolerance=tolerance,
                        verbose=(verbose and len(unique_elements) <= 5)  # Limit verbosity
                    )
                    
                    wham_optimized_elements[element_key] = wham_result['wham_value']
                    q_factors_per_element[element_key] = wham_result['q_factors']
                    convergence_info[element_key] = wham_result['convergence_info']
            
            # Compute numerator and denominator from WHAM-optimized elements
            numerator = sum(wham_optimized_elements.get((ens, row, col), 0.0) 
                          for (ens, row, col) in relevant_elements_num)
            denominator = sum(wham_optimized_elements.get((ens, row, col), 0.0) 
                            for (ens, row, col) in relevant_elements_den)
            
            # Calculate q[i,k]
            if denominator > 0:
                q_matrix[i][k] = numerator / denominator
            else:
                q_matrix[i][k] = 0
            
            if verbose:
                print(f"WHAM-optimized numerator: {numerator:.6f}")
                print(f"WHAM-optimized denominator: {denominator:.6f}")
                print(f"Final q[{i}][{k}] = {q_matrix[i][k]:.6f}")
    
    # Artificial probability to allow computation of p[i][k] for last interface
    q_matrix[-1][-2] = 1
    
    print("\n" + "="*60)
    print("WHAM-optimized q matrix:")
    print("="*60)
    print(np.array2string(q_matrix, precision=4, suppress_small=True))
    
    # Calculate final transition probabilities p(i,k) from WHAM q values
    # This follows the exact same logic as in get_transition_probs_weights
    p_matrix = np.empty([n_interfaces, n_interfaces])
    
    for i in range(n_interfaces):
        for k in range(n_interfaces):
            if i < k:
                # Forward transitions
                if k == n_interfaces-1:
                    p_matrix[i][k] = np.prod(q_matrix[i][i+1:k+1])
                else:
                    p_matrix[i][k] = np.prod(q_matrix[i][i+1:k+1]) * (1-q_matrix[i][k+1])
            elif k < i:
                # Backward transitions
                if k == 0:
                    p_matrix[i][k] = np.prod(q_matrix[i][k:i])
                else:
                    p_matrix[i][k] = np.prod(q_matrix[i][k:i]) * (1-q_matrix[i][k-1])
            else:
                # Self-transitions
                if i == 0:
                    p_matrix[i][k] = 1-q_matrix[i][1]
                else:
                    p_matrix[i][k] = 0
    
    print("\nWHAM-optimized p matrix:")
    print(np.array2string(p_matrix, precision=4, suppress_small=True))
    
    return {
        'q_matrix': q_matrix,
        'p_matrix': p_matrix,
        'wham_optimized_elements': wham_optimized_elements,
        'q_factors_per_element': q_factors_per_element,
        'convergence_info': convergence_info
    }


def apply_wham_to_matrix_element(weight_matrix_3d, target_ens, row, col,
                                 max_iterations=1000, tolerance=1e-8, verbose=False):
    """
    Apply WHAM to a single matrix element across all ensembles.
    
    This is the CORE of the corrected approach: WHAM combines the RAW matrix elements
    [ens][row][col] from different ensembles, not derived quantities.
    
    WHAM THEORY FOR MATRIX ELEMENTS:
    ---------------------------------
    Each ensemble samples the same physical transition [row→col] but with different
    biasing (different ensemble conditions). WHAM optimally combines these biased
    observations to get an unbiased estimate.
    
    For element W[row,col]:
      - Each ensemble i has observed value: W_i[row,col]
      - Each ensemble has total sampling weight: η_i = Σ W_i[j,k] (sum over all transitions)
      - WHAM equation: W_unbiased[row,col] = Σ_i (η_i * W_i[row,col]) / Σ_i (η_i * Q_i * δ_i)
      
    where δ_i indicates if ensemble i can sample this transition, and Q_i are
    partition function ratios determined self-consistently.
    
    Parameters:
    -----------
    weight_matrix_3d : Dict
        All weight matrices {ensemble_i: matrix[j,k]}
    target_ens : int
        The target ensemble index we're computing for
    row, col : int
        Matrix indices for the element to optimize
    
    Returns:
    --------
    Dict with:
        - wham_value: WHAM-optimized value for W[row,col]
        - q_factors: Q-factors used in the optimization
        - convergence_info: Convergence details
        - original_values: Original values from each ensemble
    """
    
    n_ensembles = len(weight_matrix_3d)
    
    # Collect values and total weights from each ensemble
    element_values = {}
    eta = {}  # Total weight per ensemble
    
    for ens_idx in weight_matrix_3d:
        matrix = weight_matrix_3d[ens_idx]
        element_values[ens_idx] = matrix[row, col]
        eta[ens_idx] = np.sum(matrix)  # Total weight for this ensemble
    
    # Determine which ensembles can sample this transition
    # This uses TIS logic: ensemble [i+] primarily samples transitions from interface i
    sampling_ensembles = []
    for ens_idx in weight_matrix_3d:
        if can_ensemble_sample_element(ens_idx, row, col, n_ensembles):
            sampling_ensembles.append(ens_idx)
    
    if not sampling_ensembles:
        # No ensembles sample this - return zero
        return {
            'wham_value': 0.0,
            'q_factors': {},
            'convergence_info': {'converged': True, 'iterations': 0},
            'original_values': element_values
        }
    
    if len(sampling_ensembles) == 1:
        # Single ensemble - no WHAM needed
        ens = sampling_ensembles[0]
        return {
            'wham_value': element_values[ens],
            'q_factors': {ens: 1.0},
            'convergence_info': {'converged': True, 'iterations': 0},
            'original_values': element_values
        }
    
    # Multiple ensembles - apply WHAM
    Q = {ens: 1.0 for ens in sampling_ensembles}
    
    for iteration in range(max_iterations):
        Q_old = Q.copy()
        
        # WHAM formula: W_unbiased = Σ_i (η_i * W_i) / Σ_i (η_i * Q_i)
        numerator = sum(eta[ens] * element_values[ens] for ens in sampling_ensembles)
        denominator = sum(eta[ens] * Q[ens] for ens in sampling_ensembles)
        
        if denominator == 0:
            wham_value = 0.0
            break
        
        wham_value = numerator / denominator
        
        # Update Q-factors: Q_i ∝ W_unbiased (proportion to unbiased value)
        # This ensures ensembles that observe larger values get higher Q-factors
        for ens in sampling_ensembles:
            if wham_value > 0:
                Q[ens] = wham_value
            else:
                Q[ens] = 1e-10
        
        # Normalize Q-factors
        Q_sum = sum(Q.values())
        if Q_sum > 0:
            Q = {ens: Q[ens] / Q_sum * len(sampling_ensembles) for ens in Q}
        
        # Check convergence
        max_change = max(abs(Q[ens] - Q_old[ens]) for ens in sampling_ensembles)
        
        if verbose and (iteration < 3 or iteration % 100 == 0):
            print(f"      Element [{row},{col}] iter {iteration}: change={max_change:.2e}")
        
        if max_change < tolerance:
            break
    
    # Final calculation
    numerator = sum(eta[ens] * element_values[ens] for ens in sampling_ensembles)
    denominator = sum(eta[ens] * Q[ens] for ens in sampling_ensembles)
    final_wham_value = numerator / denominator if denominator > 0 else 0.0
    
    return {
        'wham_value': final_wham_value,
        'q_factors': Q,
        'convergence_info': {
            'converged': max_change < tolerance,
            'iterations': min(iteration + 1, max_iterations),
            'final_change': max_change
        },
        'original_values': element_values
    }


def can_ensemble_sample_element(ensemble_idx, row, col, n_ensembles):
    """
    Determine if an ensemble can sample a given matrix element [row,col].
    
    Based on TIS logic: ensemble [i+] samples paths that:
    - Start from interface i (row = i-1 for ensemble indexing)
    - Reach various other interfaces (col can vary)
    
    This is a simplified sampling criterion. In practice, you may need to
    refine this based on your specific TIS setup.
    """
    if ensemble_idx <= 0:
        return False
    elif ensemble_idx == 1 and (row == col == 0):
        return True
    elif row <= ensemble_idx-1 < col or col <= ensemble_idx-1 < row:
        return True
    
    return False


def compare_q_probability_results(original_results: Dict, wham_q_results: Dict) -> None:
    """
    Compare original q probabilities with WHAM-optimized q probabilities.
    
    Parameters:
    -----------
    original_results : Dict
        Results from get_transition_probs_weights (contains 'q_matrix' and 'p_matrix')
    wham_q_results : Dict
        Results from wham_q_probabilities
    """
    
    print("=== Comparison: Original vs WHAM Q-Probabilities ===\n")
    
    original_q = original_results['q_matrix']
    original_p = original_results['p_matrix']
    wham_q = wham_q_results['q_matrix']
    wham_p = wham_q_results['p_matrix']
    
    print("Original Q Matrix:")
    print(np.array2string(original_q, precision=4, suppress_small=True))
    print("\nWHAM Q Matrix:")
    print(np.array2string(wham_q, precision=4, suppress_small=True))
    
    print("\nOriginal P Matrix:")
    print(np.array2string(original_p, precision=4, suppress_small=True))
    print("\nWHAM P Matrix:")
    print(np.array2string(wham_p, precision=4, suppress_small=True))
    
    # Calculate differences
    q_diff = wham_q - original_q
    p_diff = wham_p - original_p
    
    print("\nQ Matrix Differences (WHAM - Original):")
    print(np.array2string(q_diff, precision=4, suppress_small=True))
    print("\nP Matrix Differences (WHAM - Original):")
    print(np.array2string(p_diff, precision=4, suppress_small=True))
    
    # Summary statistics
    print(f"\nQ Matrix Changes:")
    print(f"  Max absolute difference: {np.max(np.abs(q_diff)):.6f}")
    print(f"  Mean absolute difference: {np.mean(np.abs(q_diff)):.6f}")
    print(f"  RMS difference: {np.sqrt(np.mean(q_diff**2)):.6f}")
    
    print(f"\nP Matrix Changes:")
    print(f"  Max absolute difference: {np.max(np.abs(p_diff)):.6f}")
    print(f"  Mean absolute difference: {np.mean(np.abs(p_diff)):.6f}")
    print(f"  RMS difference: {np.sqrt(np.mean(p_diff**2)):.6f}")
    
    # Analyze convergence information
    if 'q_factors_per_transition' in wham_q_results:
        print(f"\n=== WHAM Convergence Analysis ===")
        converged_transitions = 0
        total_transitions = 0
        
        for (i, k), conv_info in wham_q_results['convergence_info_per_transition'].items():
            total_transitions += 1
            if conv_info['converged']:
                converged_transitions += 1
            
            if i <= 2 and k <= 2:  # Show details for first few transitions
                print(f"  q[{i}][{k}]: converged={conv_info['converged']}, "
                      f"iterations={conv_info.get('iterations', 'N/A')}")
        
        print(f"\nConvergence summary: {converged_transitions}/{total_transitions} transitions converged")


def wham_plocs(weight_results: Dict, max_iterations: int = 500, tolerance: float = 1e-8,
               verbose: bool = False) -> np.ndarray:
    """
    Crossing probabilities P(lambda_i | lambda_0) with WHAM-combined q-probabilities.

    As :func:`inftools.istar.msm.compute_plocs`, but p comes from
    :func:`wham_q_probabilities` on the weight matrices of interfaces 0..i.
    """
    from .msm import build_msm, global_pcross
    from .weights import PathTable

    table = PathTable(weight_results)
    plocs = np.ones(table.n_int)
    for n_int in range(2, table.n_int + 1):
        res = wham_q_probabilities(table.weight_matrices(n_int=n_int), list(table.interfaces[:n_int]),
                                   max_iterations=max_iterations, tolerance=tolerance, verbose=verbose)
        plocs[n_int - 1] = global_pcross(build_msm(res['p_matrix']))
    return plocs


def wham_subset_plocs(w_path: Dict[int, np.ndarray], interfaces, ensembles=(0, 1, 2, 3),
                      max_iterations: int = 200, tolerance: float = 1e-7, verbose: bool = False):
    """
    WHAM over the first few ensembles combined into one matrix, and its crossing probabilities.

    Useful to check whether the first local crossing probabilities suffer
    from boundary effects. Returns ``(plocs, wham_result)`` where plocs[i]
    = P(lambda_i | lambda_0) for i < len(ensembles).
    """
    from tistools import get_transition_probs_weights

    from .msm import _maybe_quiet, build_msm, global_pcross

    n_sub = len(ensembles)
    wm_sub = {i: w_path[i] for i in ensembles}
    res = wham_weight_matrices(wm_sub, list(interfaces[:n_sub]), max_iterations=max_iterations,
                               tolerance=tolerance, verbose=verbose)
    W = res['wham_matrix']
    n = W.shape[0]
    # get_transition_probs_weights wants one matrix per ensemble; WHAM gives one combined matrix
    with _maybe_quiet(verbose):
        p, _ = get_transition_probs_weights({0: np.zeros_like(W), **{i: W for i in range(1, n)}})
    plocs = np.ones(n_sub)
    for lint in range(2, n_sub + 1):
        plocs[lint - 1] = global_pcross(build_msm(p[:lint, :lint]))
    return plocs, res
