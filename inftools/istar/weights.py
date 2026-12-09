"""Weight and path-length matrices for iSTAR from infretis path data.

Two implementations of the same bookkeeping:

* :func:`compute_weight_matrices_weights` / :func:`compute_tau_matrices` loop
  over paths and mirror ``istar_analysis.compute_weight_matrices`` in
  tistools line by line. They also give counts, per-ensemble matrices and the
  time-reversal option, and are the reference.
* :class:`PathTable` does the same with numpy masks on per-path arrays. It is
  what makes running estimates (one MSM per prefix of the paths) and the
  local crossing probabilities (one MSM per number of interfaces) fast.

Matrices are indexed ``[ensemble][start_interface, end_interface]``; the 2D
interface-space matrices are ``(N+1) x N`` with row 0 for the [0-] ensemble
(start interface -1).
"""

from typing import Dict, Optional

import numpy as np


def _silent(*args, **kwargs):
    pass


def compute_weight_matrices_weights(weight_results: Dict, n_int: Optional[int] = None, tr: bool = True,
                                    verbose: bool = True) -> Dict:
    """
    Compute 3D weight matrices from path data following original istar_analysis logic.
    
    This function constructs weight matrices [i,j,k] where:
    - i: ensemble index (path ensemble)
    - j: starting interface index
    - k: ending interface index
    
    Implements the original istar_analysis.py logic for:
    - tr (time reversal): boolean for applying time-reversal symmetry
    - Edge case handling for specific interface transitions
    - Proper direction mask logic and boundary conditions
    
    Parameters:
    -----------
    weight_results : Dict
        Results from calculate_infretis_weights function containing:
        - path_data (D): Dictionary with path information including path_f and path_w
        - interfaces: List of interface positions
        - has_ptype: Boolean indicating if ptype information is available
    tr : bool, optional
        If True, applies time-reversal symmetry by symmetrizing weight matrices.
        Default is False.
        
    Returns:
    --------
    Dict containing:
        - weight_matrix_3d: 3D array [i,j,k] with weights for ensemble i, from interface j to k
        - count_matrix_3d: 3D array [i,j,k] with path counts for ensemble i, from interface j to k
        - weight_matrix_2d: 2D array [j,k] with total weights (summed over ensembles)
        - count_matrix_2d: 2D array [j,k] with total count (summed over ensembles)
        - ensemble_totals: 1D array with total weights per ensemble
        - transition_summary: Dictionary with detailed transition statistics
        - tr_applied: Boolean indicating if time-reversal symmetry was applied
    """
    _log = print if verbose else _silent
    
    # Extract data from weight_results
    D = weight_results['path_data']
    if n_int is None:
        interfaces = weight_results['interfaces']
    else:
        interfaces = weight_results['interfaces'][:n_int]
    has_ptype = weight_results.get('has_ptype', False)
    
    n_interfaces = len(interfaces)
    n_ensembles = len(interfaces)  # Number of ensembles equals number of interfaces
    n_paths = len(D['pnr'])
    
    _log(f"Computing weight matrices for {n_paths} paths")
    _log(f"Structure: Dictionary of 2D matrices [ensemble_idx][start_interface, end_interface]")
    _log(f"Dimensions: {n_ensembles} ensembles x {n_interfaces} interfaces x {n_interfaces} interfaces")
    _log(f"Following original istar_analysis.py logic with tr={tr}")
    
    # Initialize dictionaries of 2D matrices {ensemble_i: [start_interface_j, end_interface_k]}
    weight_matrix_3d = {i: np.zeros((n_interfaces, n_interfaces)) for i in range(n_ensembles)}
    weight_matrix_3d_norm = {i: np.zeros((n_interfaces, n_interfaces)) for i in range(n_ensembles)}
    count_matrix_3d = {i: np.zeros((n_interfaces, n_interfaces)) for i in range(n_ensembles)}
    
    # Arrays to track totals
    ensemble_totals = np.zeros(n_ensembles)
    
    if has_ptype and 'start_intf' in D and 'end_intf' in D and 'direction' in D:
        _log("Using ptype information with direction for istar_analysis-style computation")
        
        # Pre-compute the normalization factor once (moved outside the loop for efficiency)
        # This computes: sum(path_f) / sum(path_f / path_w) for each ensemble
        normalization_factor = np.nan_to_num(
            np.sum(D['path_f'], axis=0) / np.sum(np.nan_to_num(D['path_f'] / D['path_w']), axis=0)
        )
        
        # Process each path
        for path_idx in range(n_paths):
            ptype = D['ptype'][path_idx]
            start_intf = int(D['start_intf'][path_idx])
            end_intf = int(D['end_intf'][path_idx])
            direction = int(D['direction'][path_idx])  # 1 for forward, -1 for backward, 0 for other
            
            # Validate interface indices
            if (((start_intf < 0 or start_intf >= n_interfaces) and
                (end_intf < 0 or end_intf >= n_interfaces)) or
                (start_intf >= n_interfaces-1 and end_intf >= n_interfaces-1 and n_int is not None)):
                continue

            start_intf = min(start_intf, n_interfaces - 1)  # Ensure within bounds
            end_intf = min(end_intf, n_interfaces - 1)  # Ensure within bounds
                
            # Process each ensemble for this path (following original istar_analysis logic)
            # Calculate weight as path_f / path_w
            path_f_k = D['path_f'][path_idx, :]
            path_w_k = np.array([min(D['path_w'][path_idx, i], 1.) for i in range(len(D['path_w'][path_idx, :]))])  # TODO: why min()?
            weight_k = np.nan_to_num(path_f_k / path_w_k) if np.sum(path_w_k) != 0 else np.zeros_like(path_f_k)
            weight_k *= normalization_factor  # Use pre-computed normalization factor
            # DONT ENABLE NORMALIZATION PER ROW, wrong results
            # weight_k = np.nan_to_num(weight_k / np.sum(weight_k) * np.sum(path_f_k)) if (np.sum(path_w_k) != 0 or np.sum(path_f_k) != 0) else 0  # TODO: normalization?

            if weight_k[0] == 0:
                for i in range(1,n_ensembles):
                    if np.sum(path_w_k) != 0 and np.sum(path_f_k) != 0:  # Only process non-zero entries
                    # if weight_results['weights_matrix'][path_idx, i] != 0:
                        # weight = weight_results['weights_matrix'][path_idx, i]
                        weight = weight_k[i]
                        # assert(weight == weight_results['weights_matrix'][path_idx, i]), f"Weight mismatch for path {path_idx}, ensemble {i}: {weight} != {weight_results['weights_matrix'][path_idx, i]}"
                        # if not tr and ((i == 2 and "LML" in ptype) or (i == len(interfaces) - 1 and "RMR" in ptype)):
                        #     weight /= 2
                        #     if (i == 2 and "LML" in ptype):
                        #         weight /= 2  # Additional halving for LML in ensemble 2
                        # Apply original istar_analysis logic for j→k transitions
                        j, k = start_intf, end_intf
                        
                        # Determine if this path should be counted in ensemble i
                        should_count = False
                        
                        if weight == 0:
                            continue
                        
                        if j == k:
                            # Self-transitions: Special case for i==1 (ensemble 1) and j==0
                            if j == 0:
                                # Original logic: count LMR paths in ensemble 1 for 0→0 transitions
                                # if 'LMR' in D['ptype'][path_idx] or ('LML' in D['ptype'][path_idx] and D['maxop'][path_idx] >= interfaces[1]):
                                #     k = 1  # Adjust to next interface for ensemble 1
                                should_count = True
                            elif j == len(interfaces) - 1:
                                # should not happen with new implementation
                                # _log("nooooo")
                                k = len(interfaces) - 2  # Last interface self-transition
                                should_count = True  # Original logic: count RMR paths in last ensemble
                            else:
                                _log(j,k, ptype)
                                should_count = False
                                
                        elif j < k:
                            # Forward transitions (j → k where j < k)
                            
                            # Edge case 1: j==0 and k==1 (first interface to second)
                            if j == 0 and k == 1:
                                # _log("shouldnt happen first")
                                if i != 2:
                                    # Use direction==1 for forward paths
                                    should_count = (direction == 1)
                                    assert should_count
                                elif i == 2:
                                    # Special case: ensemble 2 uses different logic
                                    # In original: dir_mask = masks[i]["LML"]
                                    should_count = True  # Simplified - would need LML mask
                                    
                            # Edge case 2: Last interface transition
                            elif j == len(interfaces)-2 and k == len(interfaces)-1:
                                # _log("shouldnt happen last")
                                # Original: dir_mask = masks[i]["RMR"]
                                should_count = True  # Simplified - would need RMR mask

                            elif i-1 in [j, k] and 1 < i < len(interfaces):
                                # _log(f"path_w: {D['path_w'][path_idx, i]}, path_f: {D['path_f'][path_idx, i]}, weight: {weight}, j: {j}, k: {k}, i: {i}, ptype: {ptype}")
                                # weight *= 2
                                should_count = True
                            else:
                                # Standard forward transitions
                                should_count = (direction == 1)
                                assert should_count
                                
                        else:
                            # Backward transitions (j → k where j > k)
                            
                            # Edge case 1: j==1 and k==0 (second interface to first)
                            if j == 1 and k == 0:
                                # _log("shouldnt happen first backward")
                                if i != 2:
                                    # Use direction==-1 for backward paths
                                    should_count = (direction == -1)
                                    assert should_count
                                elif i == 2:
                                    # Special case: ensemble 2 uses different logic
                                    should_count = True  # Simplified - would need LML mask
                                    
                            # Edge case 2: Last interface backward transition
                            elif j == len(interfaces)-1 and k == len(interfaces)-2:
                                # _log("shouldnt happen last backward")
                                # Original: dir_mask = masks[i]["RMR"]
                                should_count = True  # Simplified - would need RMR mask
                                
                            elif i-1 in [j, k] and 1 < i < len(interfaces):
                                # _log(f"path_w: {D['path_w'][path_idx, i]}, path_f: {D['path_f'][path_idx, i]}, weight: {weight}, j: {j}, k: {k}, i: {i}, ptype: {ptype}")
                                # weight *= 2
                                should_count = True
                            else:
                                # Standard backward transitions
                                should_count = (direction == -1)
                                assert should_count
                        
                        # Count the transition if criteria are met
                        if should_count:
                            
                            weight_matrix_3d[i][j, k] += weight
                            count_matrix_3d[i][j, k] += 1
                            ensemble_totals[i] += weight
            else:
                weight = weight_k[0]
                weight_matrix_3d[0][0, 0] += weight
                count_matrix_3d[0][0, 0] += 1
                ensemble_totals[0] += weight
    
    else:
        _log("No ptype information with direction available")
        raise ValueError("Path data must contain 'start_intf', 'end_intf', and 'direction' for istar_analysis-style computation.")
    
    # Apply time-reversal symmetry if requested (following original istar_analysis logic)
    weight_matrix_3d_notr = {i: weight_matrix_3d[i].copy() for i in range(n_ensembles)}
    count_matrix_3d_notr = {i: count_matrix_3d[i].copy() for i in range(n_ensembles)}
    weight_matrix_2d_notr = np.zeros((n_interfaces, n_interfaces))
    count_matrix_2d_notr = np.zeros((n_interfaces, n_interfaces))
    if tr:
        _log("Applying time-reversal symmetry (tr=True)")
        
        for i in range(n_ensembles):
            # Original edge case logic for time reversal
            # if i == 2 and weight_matrix_3d[i][1, 0] == 0:
            #     # In [1*] all LML paths are classified as 1 → 0 (for now).
            #     # Time reversal needs to be adjusted to compensate for this
            #     weight_matrix_3d[i][0, 1] *= 2
            #     _log(f"  Applied tr edge case for ensemble 2: doubled weight_matrix_3d[{i}, 0, 1]")
                
            # elif i == len(interfaces)-1 and weight_matrix_3d[i][-2, -1] == 0:
            #     weight_matrix_3d[i][-1, -2] *= 2
            #     _log(f"  Applied tr edge case for last ensemble: doubled weight_matrix_3d[{i}, -1, -2]")
            
            # Properly symmetrize the matrix: X[i] = (X[i] + X[i].T) / 2.0
            weight_matrix_3d[i] = (weight_matrix_3d[i] + weight_matrix_3d[i].T) / 2.0
            count_matrix_3d[i] = (count_matrix_3d[i] + count_matrix_3d[i].T) / 2.0
    
    # Calculate 2D matrices by summing over ensembles
    weight_matrix_2d = np.zeros((n_interfaces, n_interfaces))
    count_matrix_2d = np.zeros((n_interfaces, n_interfaces))

    for i in range(n_ensembles):
        weight_matrix_2d += weight_matrix_3d[i]
        count_matrix_2d += count_matrix_3d[i]
        weight_matrix_2d_notr += weight_matrix_3d_notr[i]
        count_matrix_2d_notr += count_matrix_3d_notr[i]
    
    # Create transition summary
    total_weight = sum(np.sum(weight_matrix_3d[i]) for i in range(n_ensembles))
    total_transitions = sum(np.sum(count_matrix_3d[i]) for i in range(n_ensembles))
    
    # Analyze transition types across all ensembles
    forward_transitions = 0
    backward_transitions = 0
    self_transitions = 0
    forward_weight = 0
    backward_weight = 0
    self_weight = 0 
    
    for i in range(n_ensembles):
        for j in range(n_interfaces):
            for k in range(n_interfaces):
                weight_ijk = weight_matrix_3d[i][j, k]
                count_ijk = count_matrix_3d[i][j, k]
                
                if count_ijk > 0:
                    if j < k:  # Forward transition
                        forward_transitions += count_ijk
                        forward_weight += weight_ijk
                    elif j > k:  # Backward transition
                        backward_transitions += count_ijk
                        backward_weight += weight_ijk
                    else:  # Self transition
                        self_transitions += count_ijk
                        self_weight += weight_ijk
    
    transition_summary = {
        'total_weight': total_weight,
        'total_transitions': total_transitions,
        'forward_transitions': forward_transitions,
        'backward_transitions': backward_transitions,
        'self_transitions': self_transitions,
        'forward_weight': forward_weight,
        'backward_weight': backward_weight,
        'self_weight': self_weight,
        'forward_weight_fraction': forward_weight / total_weight if total_weight > 0 else 0,
        'backward_weight_fraction': backward_weight / total_weight if total_weight > 0 else 0,
        'self_weight_fraction': self_weight / total_weight if total_weight > 0 else 0
    }
    
    # Print detailed results following original istar_analysis style
    _log(f"\n=== 3D WEIGHT MATRICES RESULTS (istar_analysis style) ===")
    _log(f"3D Matrix dimensions: {n_ensembles} x {n_interfaces} x {n_interfaces}")
    _log(f"Total weight processed: {total_weight:.6f}")
    _log(f"Total transitions: {total_transitions}")
    _log(f"Non-zero 3D matrix elements: {sum(np.count_nonzero(weight_matrix_3d[i]) for i in range(n_ensembles))}")
    _log(f"Time-reversal symmetry applied: {tr}")
    
    # Print ensemble weights (like original "Sum weights ensemble i")
    _log(f"\nEnsemble weight totals:")
    for i in range(n_ensembles):
        ensemble_sum = np.sum(weight_matrix_3d[i])
        _log(f"  Sum weights ensemble {i}: {ensemble_sum:.4f}")
    
    _log(f"\n2D Weight Matrix [start_interface, end_interface] (summed over ensembles):")
    _log("Rows = start interface, Columns = end interface")
    for j in range(n_interfaces):
        row_str = f"Interface {j}: "
        for k in range(n_interfaces):
            row_str += f"{weight_matrix_2d[j, k]:8.4f} "
        _log(row_str)
    
    _log(f"\nTransition Analysis:")
    _log(f"Forward transitions (j<k):  {forward_transitions:4f} paths, {forward_weight:8.4f} weight ({transition_summary['forward_weight_fraction']:.1%})")
    _log(f"Backward transitions (j>k): {backward_transitions:4f} paths, {backward_weight:8.4f} weight ({transition_summary['backward_weight_fraction']:.1%})")
    _log(f"Self transitions (j=k):     {self_transitions:4f} paths, {self_weight:8.4f} weight ({transition_summary['self_weight_fraction']:.1%})")

    # Show some 3D matrix details for non-zero entries
    _log(f"\nNon-zero 3D matrix entries (first 10):")
    count = 0
    for i in range(n_ensembles):
        for j in range(n_interfaces):
            for k in range(n_interfaces):
                if weight_matrix_3d[i][j, k] > 0 and count < 10:
                    _log(f"  weights[{i},{j},{k}] = {weight_matrix_3d[i][j, k]:.6f} (count: {count_matrix_3d[i][j, k]:.1f})")
                    count += 1
                if count >= 10:
                    break
            if count >= 10:
                break
        if count >= 10:
            break
    
    # Store and return results
    results = {
        'weight_matrix_3d': weight_matrix_3d,
        'count_matrix_3d': count_matrix_3d,
        'weight_matrix_3d_notr': weight_matrix_3d_notr,
        'count_matrix_3d_notr': count_matrix_3d_notr,
        'weight_matrix_2d': weight_matrix_2d,
        'count_matrix_2d': count_matrix_2d,
        'weight_matrix_2d_notr': weight_matrix_2d_notr,
        'count_matrix_2d_notr': count_matrix_2d_notr,
        'ensemble_totals': ensemble_totals,
        'transition_summary': transition_summary,
        'tr_applied': tr,
        'interfaces': interfaces,
        'n_interfaces': n_interfaces,
        'n_ensembles': n_ensembles,
        'total_paths_processed': n_paths
    }
    
    return results


def compute_tau_matrices(weight_results: Dict, n_int: Optional[int] = None, tr: bool = False,
                         verbose: bool = True) -> Dict:
    """
    Compute 3D tau matrices (weight-normalized average tau values) from path data.
    
    This function constructs tau matrices [i,j,k] where:
    - i: ensemble index (path ensemble)
    - j: starting interface index
    - k: ending interface index
    
    For each (i,j,k) cell, computes weight-normalized average tau values:
        tau_avg[i,j,k] = sum(weight * tau) / sum(weight)
    
    This is analogous to compute_weight_matrices_weights but for tau values.
    
    The 2D matrices are (N+1) x N, with the first row (index 0) containing
    the tau values for paths starting before interface 0 (from ensemble 0's [0,0]).
    
    Parameters:
    -----------
    weight_results : Dict
        Results from calculate_infretis_weights function with tau values computed.
        Must contain path_data with: tau, tau1, tau2, taum, has_tau, start_intf, end_intf
    n_int : int, optional
        Number of interfaces to use. If None, uses all interfaces.
    tr : bool, optional
        If True, applies time-reversal symmetry by symmetrizing matrices.
        Default is False.
        
    Returns:
    --------
    Dict containing:
        - tau_matrix_3d: Dict {ensemble_i: 2D array [j,k]} with weight-normalized average tau (N x N)
        - tau1_matrix_3d, tau2_matrix_3d, taum_matrix_3d: Same structure (N x N)
        - tau_matrix_2d: 2D array [(N+1) x N] with globally weight-normalized average tau
          Row 0 = start_intf = -1 (from ensemble 0), Rows 1-N = start_intf 0 to N-1
        - tau1_matrix_2d, tau2_matrix_2d, taum_matrix_2d: Same structure ((N+1) x N)
        - weight_sum_3d: Dict {ensemble_i: 2D array [j,k]} with sum of weights
        - count_3d: Dict {ensemble_i: 2D array [j,k]} with path counts
        - tr_applied: Boolean indicating if time-reversal symmetry was applied
    """
    _log = print if verbose else _silent
    
    # Extract data from weight_results
    D = weight_results['path_data']
    if n_int is None:
        interfaces = weight_results['interfaces']
    else:
        interfaces = weight_results['interfaces'][:n_int]
    
    n_interfaces = len(interfaces)
    n_ensembles = len(interfaces)
    n_paths = len(D['pnr'])
    
    # Check if tau values are available
    if 'tau' not in D or 'has_tau' not in D:
        raise ValueError("Tau values not found. Run compute_path_taus first.")
    
    _log(f"Computing tau matrices for {n_paths} paths")
    _log(f"Structure: Dictionary of 2D matrices [ensemble_idx][start_interface, end_interface]")
    _log(f"Dimensions: {n_ensembles} ensembles x {n_interfaces} interfaces x {n_interfaces} interfaces")
    
    # Initialize dictionaries for accumulating weighted sums
    # For each tau type: tau_sum[i][j,k] accumulates sum(weight * tau)
    tau_sum_3d = {i: np.zeros((n_interfaces, n_interfaces)) for i in range(n_ensembles)}
    tau1_sum_3d = {i: np.zeros((n_interfaces, n_interfaces)) for i in range(n_ensembles)}
    tau2_sum_3d = {i: np.zeros((n_interfaces, n_interfaces)) for i in range(n_ensembles)}
    taum_sum_3d = {i: np.zeros((n_interfaces, n_interfaces)) for i in range(n_ensembles)}
    weight_sum_3d = {i: np.zeros((n_interfaces, n_interfaces)) for i in range(n_ensembles)}
    count_3d = {i: np.zeros((n_interfaces, n_interfaces)) for i in range(n_ensembles)}
    
    # Pre-compute the normalization factor (same as in compute_weight_matrices_weights)
    normalization_factor = np.nan_to_num(
        np.sum(D['path_f'], axis=0) / np.sum(np.nan_to_num(D['path_f'] / D['path_w']), axis=0)
    )
    
    # Process each path
    for path_idx in range(n_paths):
        # Skip paths without tau values
        if not D['has_tau'][path_idx]:
            continue
        
        start_intf = int(D['start_intf'][path_idx])
        end_intf = int(D['end_intf'][path_idx])
        direction = int(D['direction'][path_idx])
        ptype = D['ptype'][path_idx]
        
        # Get tau values for this path
        tau_val = D['tau'][path_idx]
        tau1_val = D['tau1'][path_idx]
        tau2_val = D['tau2'][path_idx]
        taum_val = D['taum'][path_idx]
        
        # Validate interface indices
        if (((start_intf < -1 or start_intf >= n_interfaces) and
            (end_intf < 0 or end_intf >= n_interfaces)) or
            (start_intf >= n_interfaces-1 and end_intf >= n_interfaces-1 and n_int is not None)):
            continue
        
        start_intf = min(start_intf, n_interfaces - 1)
        end_intf = min(end_intf, n_interfaces - 1)
        
        # Calculate weight (same logic as compute_weight_matrices_weights)
        path_f_k = D['path_f'][path_idx, :]
        path_w_k = np.array([min(D['path_w'][path_idx, i], 1.) for i in range(len(D['path_w'][path_idx, :]))])
        weight_k = np.nan_to_num(path_f_k / path_w_k) if np.sum(path_w_k) != 0 else 0
        weight_k *= normalization_factor
        
        j, k = start_intf, end_intf
        
        # Process each ensemble (same logic as compute_weight_matrices_weights)
        for i in range(n_ensembles):
            if np.sum(path_w_k) == 0 or np.sum(path_f_k) == 0:
                continue
            
            weight = weight_k[i]
            if weight == 0:
                continue
            
            # Determine if this path should be counted (same logic as compute_weight_matrices_weights)
            should_count = False
            
            if j == k:
                if j == 0:
                    should_count = True
                elif j == len(interfaces) - 1:
                    k = len(interfaces) - 2
                    should_count = True
                else:
                    should_count = False
            elif j < k:
                if j == 0 and k == 1:
                    if i != 2:
                        should_count = (direction == 1)
                    else:
                        should_count = True
                elif j == len(interfaces)-2 and k == len(interfaces)-1:
                    should_count = True
                elif i-1 in [j, k] and 1 < i < len(interfaces):
                    should_count = True
                elif j == -1 and k == 0 and i == 0:
                    j = 0
                    should_count = True
                else:
                    should_count = (direction == 1)
            else:  # j > k (backward)
                if j == 1 and k == 0:
                    if i != 2:
                        should_count = (direction == -1)
                    else:
                        should_count = True
                elif j == len(interfaces)-1 and k == len(interfaces)-2:
                    should_count = True
                elif i-1 in [j, k] and 1 < i < len(interfaces):
                    should_count = True
                else:
                    should_count = (direction == -1)
            
            # Accumulate weighted tau values
            if should_count:
                tau_sum_3d[i][j, k] += weight * tau_val
                tau1_sum_3d[i][j, k] += weight * tau1_val
                tau2_sum_3d[i][j, k] += weight * tau2_val
                taum_sum_3d[i][j, k] += weight * taum_val
                weight_sum_3d[i][j, k] += weight
                count_3d[i][j, k] += 1
    
    # Compute weight-normalized averages for each ensemble
    tau_matrix_3d = {i: np.zeros((n_interfaces, n_interfaces)) for i in range(n_ensembles)}
    tau1_matrix_3d = {i: np.zeros((n_interfaces, n_interfaces)) for i in range(n_ensembles)}
    tau2_matrix_3d = {i: np.zeros((n_interfaces, n_interfaces)) for i in range(n_ensembles)}
    taum_matrix_3d = {i: np.zeros((n_interfaces, n_interfaces)) for i in range(n_ensembles)}
    
    for i in range(n_ensembles):
        mask = weight_sum_3d[i] > 0
        tau_matrix_3d[i][mask] = tau_sum_3d[i][mask] / weight_sum_3d[i][mask]
        tau1_matrix_3d[i][mask] = tau1_sum_3d[i][mask] / weight_sum_3d[i][mask]
        tau2_matrix_3d[i][mask] = tau2_sum_3d[i][mask] / weight_sum_3d[i][mask]
        taum_matrix_3d[i][mask] = taum_sum_3d[i][mask] / weight_sum_3d[i][mask]
    
    # Store no-tr versions before symmetrization
    tau_matrix_3d_notr = {i: tau_matrix_3d[i].copy() for i in range(n_ensembles)}
    tau1_matrix_3d_notr = {i: tau1_matrix_3d[i].copy() for i in range(n_ensembles)}
    tau2_matrix_3d_notr = {i: tau2_matrix_3d[i].copy() for i in range(n_ensembles)}
    taum_matrix_3d_notr = {i: taum_matrix_3d[i].copy() for i in range(n_ensembles)}
    weight_sum_3d_notr = {i: weight_sum_3d[i].copy() for i in range(n_ensembles)}
    
    # Apply time-reversal symmetry if requested
    if tr:
        _log("Applying time-reversal symmetry (tr=True)")
        for i in range(n_ensembles):
            # For tau matrices, we need to properly weight the symmetrization
            # tau_sym[j,k] = (w[j,k]*tau[j,k] + w[k,j]*tau[k,j]) / (w[j,k] + w[k,j])
            w_sym = weight_sum_3d[i] + weight_sum_3d[i].T
            mask = w_sym > 0
            
            tau_sum_sym = tau_sum_3d[i] + tau_sum_3d[i].T
            tau1_sum_sym = tau1_sum_3d[i] + tau1_sum_3d[i].T
            tau2_sum_sym = tau2_sum_3d[i] + tau2_sum_3d[i].T
            taum_sum_sym = taum_sum_3d[i] + taum_sum_3d[i].T
            
            tau_matrix_3d[i] = np.zeros((n_interfaces, n_interfaces))
            tau1_matrix_3d[i] = np.zeros((n_interfaces, n_interfaces))
            tau2_matrix_3d[i] = np.zeros((n_interfaces, n_interfaces))
            taum_matrix_3d[i] = np.zeros((n_interfaces, n_interfaces))
            
            tau_matrix_3d[i][mask] = tau_sum_sym[mask] / w_sym[mask]
            tau1_matrix_3d[i][mask] = tau1_sum_sym[mask] / w_sym[mask]
            tau2_matrix_3d[i][mask] = tau2_sum_sym[mask] / w_sym[mask]
            taum_matrix_3d[i][mask] = taum_sum_sym[mask] / w_sym[mask]
            
            # Also symmetrize weight sums
            weight_sum_3d[i] = (weight_sum_3d[i] + weight_sum_3d[i].T) / 2.0
            count_3d[i] = (count_3d[i] + count_3d[i].T) / 2.0
    
    # Compute global 2D matrices: (N+1) x N
    # Row 0 = start_intf = -1 (from ensemble 0), Rows 1-N = start_intf 0 to N-1
    n_rows = n_interfaces + 1
    n_cols = n_interfaces
    
    tau_matrix_2d = np.zeros((n_rows, n_cols))
    tau1_matrix_2d = np.zeros((n_rows, n_cols))
    tau2_matrix_2d = np.zeros((n_rows, n_cols))
    taum_matrix_2d = np.zeros((n_rows, n_cols))
    weight_sum_2d = np.zeros((n_rows, n_cols))
    count_2d = np.zeros((n_rows, n_cols))
    
    # Row 0: ensemble 0's [0,0] values (paths with start_intf = -1)
    tau_matrix_2d[0, 0] = tau_matrix_3d[0][0, 0]
    tau1_matrix_2d[0, 0] = tau1_matrix_3d[0][0, 0]
    tau2_matrix_2d[0, 0] = tau2_matrix_3d[0][0, 0]
    taum_matrix_2d[0, 0] = taum_matrix_3d[0][0, 0]
    weight_sum_2d[0, 0] = weight_sum_3d[0][0, 0]
    count_2d[0, 0] = count_3d[0][0, 0]
    
    # Rows 1 to N: weight-average across ensembles 1 to N-1
    for i in range(1, n_ensembles):
        weight_sum_2d[1:, :] += weight_sum_3d[i]
        count_2d[1:, :] += count_3d[i]
    
    # Accumulate weighted sums for rows 1 to N
    tau_sum_2d = np.zeros((n_interfaces, n_interfaces))
    tau1_sum_2d = np.zeros((n_interfaces, n_interfaces))
    tau2_sum_2d = np.zeros((n_interfaces, n_interfaces))
    taum_sum_2d = np.zeros((n_interfaces, n_interfaces))
    
    for i in range(1, n_ensembles):
        tau_sum_2d += tau_matrix_3d[i] * weight_sum_3d[i]
        tau1_sum_2d += tau1_matrix_3d[i] * weight_sum_3d[i]
        tau2_sum_2d += tau2_matrix_3d[i] * weight_sum_3d[i]
        taum_sum_2d += taum_matrix_3d[i] * weight_sum_3d[i]
    
    # Compute weight-normalized averages for rows 1 to N
    mask = weight_sum_2d[1:, :] > 0
    tau_matrix_2d[1:, :][mask] = tau_sum_2d[mask] / weight_sum_2d[1:, :][mask]
    tau1_matrix_2d[1:, :][mask] = tau1_sum_2d[mask] / weight_sum_2d[1:, :][mask]
    tau2_matrix_2d[1:, :][mask] = tau2_sum_2d[mask] / weight_sum_2d[1:, :][mask]
    taum_matrix_2d[1:, :][mask] = taum_sum_2d[mask] / weight_sum_2d[1:, :][mask]
    
    # Print results
    _log(f"\n=== TAU MATRICES RESULTS ===")
    _log(f"3D Matrix dimensions: {n_ensembles} x {n_interfaces} x {n_interfaces}")
    _log(f"2D Matrix dimensions: {n_rows} x {n_cols} (N+1 x N, row 0 = start_intf=-1)")
    _log(f"Time-reversal symmetry applied: {tr}")
    
    _log(f"\nGlobal 2D tau matrix (weight-normalized average across all ensembles):")
    _log("Row 0 = start_intf = -1 (from ensemble 0), Rows 1-N = start_intf 0 to N-1")
    header = "     |" + "".join([f"  {j:>6}" for j in range(n_cols)])
    _log(header)
    _log("-" * len(header))
    for j in range(n_rows):
        start_label = j - 1  # Row 0 -> -1, Row 1 -> 0, etc.
        row_str = f" {start_label:>3} |"
        for k in range(n_cols):
            if tau_matrix_2d[j, k] > 0:
                row_str += f"{tau_matrix_2d[j, k]:>8.1f}"
            else:
                row_str += f"{'---':>8}"
        _log(row_str)
    
    _log(f"\nGlobal 2D tau1 matrix:")
    _log(header)
    _log("-" * len(header))
    for j in range(n_rows):
        start_label = j - 1
        row_str = f" {start_label:>3} |"
        for k in range(n_cols):
            if tau1_matrix_2d[j, k] > 0:
                row_str += f"{tau1_matrix_2d[j, k]:>8.1f}"
            else:
                row_str += f"{'---':>8}"
        _log(row_str)
    
    _log(f"\nGlobal 2D tau2 matrix:")
    _log(header)
    _log("-" * len(header))
    for j in range(n_rows):
        start_label = j - 1
        row_str = f" {start_label:>3} |"
        for k in range(n_cols):
            if tau2_matrix_2d[j, k] > 0:
                row_str += f"{tau2_matrix_2d[j, k]:>8.1f}"
            else:
                row_str += f"{'---':>8}"
        _log(row_str)
    
    _log(f"\nGlobal 2D taum matrix:")
    _log(header)
    _log("-" * len(header))
    for j in range(n_rows):
        start_label = j - 1
        row_str = f" {start_label:>3} |"
        for k in range(n_cols):
            if taum_matrix_2d[j, k] > 0:
                row_str += f"{taum_matrix_2d[j, k]:>8.1f}"
            else:
                row_str += f"{'---':>8}"
        _log(row_str)
    
    # Return results
    results = {
        # Per-ensemble matrices (N x N)
        'tau_matrix_3d': tau_matrix_3d,
        'tau1_matrix_3d': tau1_matrix_3d,
        'tau2_matrix_3d': tau2_matrix_3d,
        'taum_matrix_3d': taum_matrix_3d,
        'weight_sum_3d': weight_sum_3d,
        'count_3d': count_3d,
        # No-tr versions (N x N)
        'tau_matrix_3d_notr': tau_matrix_3d_notr,
        'tau1_matrix_3d_notr': tau1_matrix_3d_notr,
        'tau2_matrix_3d_notr': tau2_matrix_3d_notr,
        'taum_matrix_3d_notr': taum_matrix_3d_notr,
        'weight_sum_3d_notr': weight_sum_3d_notr,
        # Global 2D matrices ((N+1) x N)
        'tau_matrix_2d': tau_matrix_2d,
        'tau1_matrix_2d': tau1_matrix_2d,
        'tau2_matrix_2d': tau2_matrix_2d,
        'taum_matrix_2d': taum_matrix_2d,
        'weight_sum_2d': weight_sum_2d,
        'count_2d': count_2d,
        # Metadata
        'tr_applied': tr,
        'interfaces': interfaces,
        'n_interfaces': n_interfaces,
        'n_ensembles': n_ensembles,
        'n_rows': n_rows,  # N+1 (includes -1 interface row)
        'n_cols': n_cols,  # N
        'lm1': weight_results.get('lm1'),
    }
    
    return results


def display_data_infretis(weight_matrices_result: Dict, threshold_w: float = 0.03, threshold_tr: float = 0.05) -> None:
    """
    Display detailed analysis of infretis weight matrices in a format similar to display_data.
    
    This function provides comprehensive inspection of transition data from infretis weights,
    including raw counts, weighted transitions, and time-reversal statistics. It's adapted
    from the original display_data function to work with infretis data structures.
    
    Parameters:
    -----------
    weight_matrices_result : Dict
        Results from compute_weight_matrices_weights function containing:
        - weight_matrix_3d: Dictionary of 2D weight matrices {ensemble_i: [j,k]}
        - count_matrix_3d: Dictionary of 2D count matrices {ensemble_i: [j,k]}
        - weight_matrix_2d: 2D total weight matrix [j,k]
        - ensemble_totals: Array of total weights per ensemble
        - transition_summary: Dictionary with transition statistics
        - interfaces: List of interface positions
        - tr_applied: Boolean indicating if time-reversal was applied
    threshold_w : float, optional
        Threshold for detecting significant differences between weighted and raw data.
        Default is 0.03 (3%).
    threshold_tr : float, optional
        Threshold for detecting time-reversal symmetry violations. Default is 0.05 (5%).
        
    Returns:
    --------
    None
        This function only displays information and does not return values.
        
    Notes:
    ------
    This function provides similar diagnostics to the original display_data but adapted
    for the infretis workflow data structures. It helps identify:
    - Statistical anomalies in path weighting
    - Time-reversal symmetry violations
    - Insufficient sampling at specific interfaces
    - Unusual transition patterns
    """
    
    # Extract data from results
    weight_matrix_3d = weight_matrices_result['weight_matrix_3d']
    count_matrix_3d = weight_matrices_result['count_matrix_3d']
    weight_matrix_2d = weight_matrices_result['weight_matrix_2d']
    count_matrix_3d_notr = weight_matrices_result['count_matrix_3d_notr']
    weight_matrix_3d_notr = weight_matrices_result['weight_matrix_3d_notr']
    ensemble_totals = weight_matrices_result['ensemble_totals']
    interfaces = weight_matrices_result['interfaces']
    n_interfaces = len(interfaces)
    n_ensembles = len(weight_matrix_3d)
    tr_applied = weight_matrices_result.get('tr_applied', False)
    
    print("="*60)
    print("INFRETIS WEIGHT MATRICES ANALYSIS")
    print("="*60)
    print(f"Structure: {n_ensembles} ensembles × {n_interfaces} interfaces × {n_interfaces} interfaces")
    print(f"Time-reversal symmetry applied: {tr_applied}")
    print(f"Warning thresholds: weight differences ≥ {threshold_w:.1%}, TR violations ≥ {threshold_tr:.1%}")
    
    # Process each ensemble
    for i in range(n_ensembles):
        print(f"\n{'-'*10}")
        print(f"ENSEMBLE [{i-1 if i>0 else 0}{'*' if i>0 else '-'}] | ID {i}")
        print(f"{'-'*10}")
        
        # Get matrices for this ensemble
        X_i = weight_matrix_3d_notr[i]  # Weighted matrix
        X_i_norm = X_i / np.sum(X_i) if np.sum(X_i) > 0 else X_i # Normalized weighted matrix
        C_i = count_matrix_3d_notr[i]   # Count matrix (raw paths)
        
        # Calculate fractions for anomaly detection
        total_X = np.sum(X_i)
        total_C = np.sum(C_i)
        
        if total_X > 0 and total_C > 0:
            frac_w = X_i / total_X
            frac_c = C_i / total_C
            diff_frac = np.abs(frac_w - frac_c)
            
            # Find significant differences between weighted and raw data
            idx_weird_w = np.argwhere(diff_frac >= threshold_w)
        else:
            idx_weird_w = []
            diff_frac = np.zeros_like(X_i)
        
        # Calculate time-reversal symmetry violations
        X_sym = (X_i + X_i.T) / 2.0
        tr_diff = np.zeros_like(X_i)
        
        # Only calculate TR differences for non-zero entries
        mask = (X_i + X_i.T) > 0
        tr_diff[mask] = np.abs(X_i[mask] - X_i.T[mask]) / X_sym[mask]
        
        idx_tr = np.argwhere(tr_diff >= threshold_tr)
        # Remove duplicates (only keep lower triangle)
        idx_tr = [(min(a, b), max(a, b)) for a, b in idx_tr]
        idx_tr = list(set(idx_tr))
        
        # 1. Raw unweighted path counts
        print(f"\n1a. Raw data: unweighted count matrix C[{i}] (notr)")
        print(np.array2string(C_i, precision=1, suppress_small=True))
        print(f"Total raw count ensemble {i}: {np.sum(C_i):.1f}")
        
        # 2. Weighted data
        print(f"\n1b. Weighted data: X[{i}] (notr)")
        print(np.array2string(X_i, precision=4, suppress_small=True))
        print(f"Total weight ensemble {i}: {np.sum(X_i):.4f}")
        
        # 3. Normalized weighted data
        print(f"\n1c. Normalized weighted data: X_norm[{i}] (notr)")
        print(np.array2string(X_i_norm, precision=4, suppress_small=True))
        
        
        # Warnings for significant differences between weighted and raw data
        if len(idx_weird_w) > 0:
            print(f"\n[WARNING] Significant differences between weighted and raw data (≥{threshold_w:.1%}):")
            for idx in idx_weird_w:
                j, k = idx[0], idx[1]
                print(f"  Path {j} → {k}: raw count={C_i[j, k]:.1f}, "
                      f"weighted={X_i[j, k]:.4f}, "
                      f"fraction diff={diff_frac[j, k]:.4f}")
        
        # 3. Time-reversal symmetry analysis (if applied)
        if tr_applied:
            print(f"\n2a. Time-reversal symmetrized count matrix C_tr[{i}]:")
            C_sym = (C_i + C_i.T) / 2.0
            print(np.array2string(C_sym, precision=1, suppress_small=True))
            
            print(f"\n2b. Time-reversal symmetrized weight matrix X_tr[{i}]:")
            print(np.array2string(X_sym, precision=4, suppress_small=True))
            
            # Warnings for time-reversal symmetry violations
            if len(idx_tr) > 0:
                print(f"\n[WARNING] Time-reversal symmetry violations (≥{threshold_tr:.1%}):")
                for idx in idx_tr:
                    j, k = idx[0], idx[1]
                    print(f"  Path {j} ↔ {k}: relative diff={tr_diff[j, k]:.4f}, "
                          f"forward weight={X_i[j, k]:.4f}, "
                          f"backward weight={X_i[k, j]:.4f}")
        else:
            print(f"\n2. Time-reversal symmetry not applied for this analysis")
        
        # Warning for insufficient sampling at interfaces
        total_weight = np.sum(X_i)
        if total_weight > 0:
            col_sums = np.sum(X_i, axis=0)
            row_sums = np.sum(X_i, axis=1)
            n_cols = X_i.shape[1]
            threshold_sampling = total_weight / (5 * n_cols)  # 20% of average
            
            low_cols = np.where(col_sums < threshold_sampling)[0]
            low_rows = np.where(row_sums < threshold_sampling)[0]
            
            if len(low_cols) > 0:
                print(f"\n[WARNING] Interfaces with insufficient sampling (incoming):")
                for col in low_cols:
                    print(f"  Interface {col}: incoming weight={col_sums[col]:.4f}, "
                          f"only {(col_sums[col]/total_weight)*100:.1f}% of total "
                          f"(threshold: {threshold_sampling:.4f})")
            
            if len(low_rows) > 0:
                print(f"\n[WARNING] Interfaces with insufficient sampling (outgoing):")
                for row in low_rows:
                    print(f"  Interface {row}: outgoing weight={row_sums[row]:.4f}, "
                          f"only {(row_sums[row]/total_weight)*100:.1f}% of total "
                          f"(threshold: {threshold_sampling:.4f})")
    
    # Combined statistics across all ensembles
    print(f"\n{'='*40}")
    print("ALL ENSEMBLES COMBINED")
    print(f"{'-'*20}")
    
    # Combined weight matrix (already calculated)
    print(f"\n3a. Combined weight matrix (sum over all ensembles, notr):")
    print("Rows = start interface, Columns = end interface")
    print(np.array2string(weight_matrix_2d, precision=4, suppress_small=True))
    
    # Combined count matrix
    combined_count_matrix = np.zeros_like(weight_matrix_2d)
    for i in range(n_ensembles):
        combined_count_matrix += count_matrix_3d[i]
    
    print(f"\n3b. Combined count matrix (sum over all ensembles, notr):")
    print("Rows = start interface, Columns = end interface")
    print(np.array2string(combined_count_matrix, precision=1, suppress_small=True))
    
    # Combined with time-reversal symmetry
    if tr_applied:
        weight_matrix_2d_tr = (weight_matrix_2d + weight_matrix_2d.T) / 2.0
        combined_count_matrix_tr = (combined_count_matrix + combined_count_matrix.T) / 2.0
        
        print(f"\n4a. Combined weight matrix with time-reversal symmetry:")
        print(np.array2string(weight_matrix_2d_tr, precision=4, suppress_small=True))
        
        print(f"\n4b. Combined count matrix with time-reversal symmetry:")
        print(np.array2string(combined_count_matrix_tr, precision=1, suppress_small=True))
    
    # Overall statistics
    transition_summary = weight_matrices_result.get('transition_summary', {})
    total_weight = transition_summary.get('total_weight', np.sum(weight_matrix_2d))
    
    print(f"\n=== OVERALL STATISTICS ===")
    print(f"Total weight across all ensembles: {total_weight:.4f}")
    print(f"Total transitions: {transition_summary.get('total_transitions', 0)}")
    print(f"Non-zero matrix elements: {np.count_nonzero(weight_matrix_2d)}/{n_interfaces*n_interfaces}")
    
    # Transition type breakdown
    if transition_summary:
        print(f"\nTransition breakdown:")
        print(f"• Forward (j<k):  {transition_summary.get('forward_weight', 0):.4f} "
              f"({transition_summary.get('forward_weight_fraction', 0):.1%})")
        print(f"• Backward (j>k): {transition_summary.get('backward_weight', 0):.4f} "
              f"({transition_summary.get('backward_weight_fraction', 0):.1%})")
        print(f"• Self (j=k):     {transition_summary.get('self_weight', 0):.4f} "
              f"({transition_summary.get('self_weight_fraction', 0):.1%})")
    
    # Interface activity analysis
    print(f"\nInterface activity analysis:")
    interface_activity = np.sum(weight_matrix_2d, axis=0) + np.sum(weight_matrix_2d, axis=1)
    for i, activity in enumerate(interface_activity):
        print(f"  Interface {i}: total activity = {activity:.4f} "
              f"({(activity/np.sum(interface_activity))*100:.1f}% of total)")
    
    print(f"\n{'='*60}")
    print("Analysis complete. Check warnings above for potential issues.")


def path_ensemble_weights(D: Dict):
    """
    Normalised weight of every path in every ensemble.

    ``weight_k[n, i] = path_f / min(path_w, 1)`` scaled per ensemble so the
    total equals the number of samples (the ``normalization_factor`` of
    :func:`compute_weight_matrices_weights`). ``is_ens0`` marks the paths
    that belong to the [0-] ensemble.
    """
    path_f = np.asarray(D["path_f"], dtype=float)
    path_w_c = np.minimum(np.asarray(D["path_w"], dtype=float), 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(path_w_c != 0, path_f / path_w_c, 0.0)
    denom = ratio.sum(axis=0)
    numer = path_f.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):   # empty ensembles (e.g. the mirrored [0-])
        norm = np.where(denom != 0, numer / denom, 0.0)
    weight_k = ratio * norm[np.newaxis, :]
    is_ens0 = ((path_w_c != 0) & (path_f != 0))[:, 0]
    return weight_k, is_ens0


def hop_cell_mask(n_int: int) -> np.ndarray:
    """
    used[ens, j, k]: cell (j, k) of ensemble ens enters the transition
    probabilities of tistools' ``get_transition_probs_weights`` (the numerator
    or denominator of some q[i][k]).

    The path-length averages of a hop j -> k must come from the same paths as
    its probability. In other ensembles a path can carry the same start and
    end turns while its own turn lies inside the ensemble's window: in an
    ensemble two interfaces up, an excursion A -> lambda_2 -> A has turns
    (0, 0), but for the MSM it is [0->] -> turn at 2 -> [0-]. Pooling it into
    the 0 -> 0 cell charges its whole length to the hop for excursions that
    stay below lambda_1. On Wolfe-Quapp (paths of a few frames) that made
    tau[0+] 0.5 frames (18%) too long and the flux 10% too low; brute-force MD
    agrees with the restricted averages.
    """
    used = np.zeros((n_int, n_int, n_int), dtype=bool)
    for i in range(n_int):
        for k in range(n_int):
            if i < k:                      # forward q[i][k]: ensembles i+1 .. k
                for pe in range(i + 1, min(k, n_int - 1) + 1):
                    used[pe, i, k - 1:] = True
            elif i > k:                    # backward q[i][k]: ensembles k+2 .. i+1
                for pe in range(k + 2, min(i + 1, n_int - 1) + 1):
                    used[pe, i, :k + 2] = True
    return used


class PathTable:
    """
    Per-path arrays for vectorized iSTAR weight and tau matrices.

    Build it once from ``weight_results``; then

    * ``weight_matrices(n_rows, n_int)`` gives the weight matrices of the
      first ``n_rows`` paths using only the first ``n_int`` interfaces
      (same cells as :func:`compute_weight_matrices_weights`);
    * ``tau_sums(n_rows)`` / ``tau_matrices(n_rows)`` give the weighted path
      lengths over the cells the transition probabilities use
      (:func:`hop_cell_mask`), for all interfaces. Only paths with a
      computed tau (``has_tau``) enter, so a missing ``order.txt`` does not
      drag the averages towards zero.

    Path lengths are picked up when ``path_data`` has 'tau', 'tau1', 'tau2',
    'taum' and 'has_tau' (see :func:`inftools.istar.reading.compute_path_taus`).
    """

    TAU_KEYS = ("tau", "tau1", "tau2", "taum")

    def __init__(self, weight_results: Dict):
        D = weight_results["path_data"]
        self.interfaces = np.asarray(weight_results["interfaces"], dtype=float)
        self.n_int = len(self.interfaces)
        self.j = np.asarray(D["start_intf"]).astype(np.intp)
        self.k = np.asarray(D["end_intf"]).astype(np.intp)
        self.n_paths = len(self.j)
        self.weight_k, self.is_ens0 = path_ensemble_weights(D)
        self.has_taus = all(key in D for key in self.TAU_KEYS + ("has_tau",))
        if self.has_taus:
            self.taus = np.stack([np.asarray(D[key], dtype=float) for key in self.TAU_KEYS], axis=1)
            self.has_tau = np.asarray(D["has_tau"], dtype=bool)

    def _cells(self, n_rows, n_int):
        """Yield (ens, rows, j, k, w): the paths of ensemble ens counted in cell (j, k)."""
        j_raw = self.j[:n_rows]
        k_raw = self.k[:n_rows]
        wk = self.weight_k[:n_rows]
        not_e0 = ~self.is_ens0[:n_rows]
        L = n_int - 1

        j_out = (j_raw < 0) | (j_raw >= n_int)
        k_out = (k_raw < 0) | (k_raw >= n_int)
        valid = ~((j_out & k_out) | ((j_raw >= L) & (k_raw >= L)))
        # paths turning beyond the last interface used are counted at it
        j_clip = np.clip(j_raw, 0, L)
        k_clip = np.clip(k_raw, 0, L)

        for ens in range(1, n_int):
            w = wk[:, ens]
            rows = np.flatnonzero(valid & not_e0 & (w != 0))
            if rows.size == 0:
                continue
            jm = j_clip[rows]
            km = k_clip[rows]
            # Self-transitions only count at 0 -> [0, 0] and L -> [L, L-1]
            self_m = jm == km
            keep = ~self_m | (jm == 0) | (jm == L)
            km = np.where(self_m & (jm == L), L - 1, km)
            rows, jm, km = rows[keep], jm[keep], km[keep]
            yield ens, rows, jm, km, w[rows]

    def weight_matrices(self, n_rows: Optional[int] = None, n_int: Optional[int] = None) -> Dict[int, np.ndarray]:
        """Weight matrices {ensemble: (n_int, n_int)} of the first n_rows paths."""
        n_rows = self.n_paths if n_rows is None else int(n_rows)
        n_int = self.n_int if n_int is None else int(n_int)
        wm3d = {ens: np.zeros((n_int, n_int)) for ens in range(n_int)}
        wm3d[0][0, 0] = self.weight_k[:n_rows][self.is_ens0[:n_rows], 0].sum()
        for ens, _, jm, km, w in self._cells(n_rows, n_int):
            np.add.at(wm3d[ens], (jm, km), w)
        return wm3d

    def tau_sums(self, n_rows: Optional[int] = None):
        """
        Weighted sums of [tau, tau1, tau2, taum] per ensemble and cell, and the weight behind them.

        Returns ``(tsum3d, tw3d)`` with ``tsum3d[ens]`` of shape (N, N, 4) and
        ``tw3d[ens]`` of shape (N, N), for all N interfaces.
        """
        if not self.has_taus:
            raise ValueError("path_data has no path lengths; run compute_path_taus first")
        n_rows = self.n_paths if n_rows is None else int(n_rows)
        N = self.n_int
        tsum3d = {ens: np.zeros((N, N, 4)) for ens in range(N)}
        tw3d = {ens: np.zeros((N, N)) for ens in range(N)}
        m_e0 = self.is_ens0[:n_rows] & self.has_tau[:n_rows]
        w_e0 = self.weight_k[:n_rows][m_e0, 0]
        tsum3d[0][0, 0] = w_e0 @ self.taus[:n_rows][m_e0]
        tw3d[0][0, 0] = w_e0.sum()
        used = hop_cell_mask(N)
        for ens, rows, jm, km, w in self._cells(n_rows, N):
            # only the cells the transition probabilities use (hop_cell_mask)
            h = self.has_tau[rows] & used[ens, jm, km]
            np.add.at(tw3d[ens], (jm[h], km[h]), w[h])
            np.add.at(tsum3d[ens], (jm[h], km[h]), w[h, None] * self.taus[rows[h]])
        return tsum3d, tw3d

    def tau_matrices(self, n_rows: Optional[int] = None) -> Dict[str, np.ndarray]:
        """
        Weighted average path lengths in interface space, as the MFPT functions of tistools want them.

        Returns a dict with (N+1, N) matrices 'tau', 'tau1', 'tau2', 'taum'
        (row 0 = [0-], rows 1..N = start interface 0..N-1, summed over
        ensembles 1..N-1) and 'weights', the MC weight behind each cell.
        """
        tsum3d, tw3d = self.tau_sums(n_rows)
        return tau_matrices_from_sums(tsum3d, tw3d)


def tau_matrices_from_sums(tsum3d, tw3d) -> Dict[str, np.ndarray]:
    """Assemble the (N+1, N) average tau matrices from :meth:`PathTable.tau_sums` output."""
    N = tw3d[0].shape[0]
    tw_2d = np.zeros((N + 1, N))
    ts_2d = np.zeros((N + 1, N, 4))
    tw_2d[0, 0] = tw3d[0][0, 0]
    ts_2d[0, 0] = tsum3d[0][0, 0]
    for ens in range(1, N):
        tw_2d[1:] += tw3d[ens]
        ts_2d[1:] += tsum3d[ens]
    avg = np.zeros_like(ts_2d)
    nz = tw_2d > 0
    avg[nz] = ts_2d[nz] / tw_2d[nz][:, None]
    out = {key: avg[..., i] for i, key in enumerate(PathTable.TAU_KEYS)}
    out['weights'] = tw_2d
    return out
