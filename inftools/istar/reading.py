"""Reading infretis simulations for iSTAR / StapleTIS analysis.

infretis writes one ``infretis_data.txt`` (one row per path: number, length,
max/min order parameter, ptype, then ``path_f`` and ``path_w`` per ensemble)
and an ``infretis.toml``. The functions here turn that into the
``weight_results`` dictionary the rest of :mod:`inftools.istar` works on, and
add per-path quantities that need the trajectories themselves (order
parameters, path lengths tau/tau1/tau2/taum, the lm1 correction xi).

Ported from ``examples/staple_test/infretis_istar_workflow.ipynb``.
"""

import re
from pathlib import Path
from typing import Dict

import numpy as np

try:
    import tomllib as tomli
except ImportError:  # Python < 3.11
    import tomli


def _silent(*args, **kwargs):
    pass


def parse_ptype_direction(ptype):
    """
    Parse ptype to extract direction based on interface indices.
    Uses the exact logic from conv_inf_py.py
    """
    # Handle simple ptype formats (ensemble 0)
    if ptype in ['RMR', 'RML', 'LMR', 'LML', 'L*L', 'R*R']:
        return 1

    # Handle complex ptype formats with interface indices
    # Pattern to match: digits + letters + digits
    match = re.match(r'^(\d+)([LR]M[LR])(\d+)$', ptype)
    if match:
        try:
            a = int(match.group(1))  # First interface index
            b = int(match.group(3))  # Last interface index

            if a <= b:
                return 1
            elif a > b:
                return -1
        except ValueError:
            # If parsing fails, default to 1
            return 1

    # Default case
    return 1


def extract_ptype_middle(ptype):
    """
    Extract the middle part (XMX) from ptype.
    Uses the exact logic from conv_inf_py.py
    """
    # Handle simple ptype formats (ensemble 0)
    if ptype in ['RMR', 'RML', 'LMR', 'LML', 'L*L', 'R*R']:
        return ptype

    # Handle complex ptype formats with interface indices
    match = re.match(r'^(\d+)([LR]M[LR])(\d+)$', ptype)
    if match:
        return match.group(2)  # Return the middle part (XMX)

    # Default case - return as is
    return ptype


def read_engine_settings(toml_file) -> Dict:
    """
    Read the time step and sub-cycles from the ``[engine]`` table of infretis.toml.

    The path lengths tau are counted in stored frames, which are ``subcycles``
    MD steps apart, so one frame lasts ``timestep * subcycles`` engine time
    units. Missing entries default to 1 and are reported in ``missing``.
    """
    with open(toml_file, "rb") as f:
        engine = tomli.load(f).get("engine", {})
    return {
        "timestep": float(engine.get("timestep", 1.0)),
        "subcycles": int(engine.get("subcycles", 1)),
        "missing": [k for k in ("timestep", "subcycles") if k not in engine],
    }


def calculate_infretis_weights(data_file, toml_file, nskip: int = 0, verbose: bool = True) -> Dict:
    """
    Calculate infretis weights for paths, based on the path_weights.py methodology.
    Updated to use data_reader from inftools.misc.data_helper.
    
    Parameters:
    -----------
    data_file : str
        Path to infretis_data.txt file
    toml_file : str  
        Path to infretis.toml configuration file
    nskip : int
        Number of initial entries to skip
        
    Returns:
    --------
    Dict containing path data and weights
    """
    _log = print if verbose else _silent
    

    
    # Load configuration
    with open(toml_file, "rb") as f:
        toml_config = tomli.load(f)
    interfaces = toml_config["simulation"]["interfaces"]
    # read lm1 (lambda_minus_one) if present in toml
    lm1 = toml_config.get("simulation", {}).get("tis_set", {}).get("lambda_minus_one", None)
    # infretis writes `lambda_minus_one = false` when it is disabled
    if isinstance(lm1, bool):
        lm1 = None
    if lm1 is not None:
        _log(f"read lm1 from toml: {lm1}")

    
    # infretis_data.txt has 2*n_interfaces + 5 columns (pnr, len, maxop, minop,
    # ptype, then path_f and path_w per interface). Some rows in practice have
    # extra trailing whitespace-separated junk, which makes a plain
    # np.loadtxt(..., dtype=str) (no usecols) see a ragged/inconsistent column
    # count and fail; pin usecols to the expected width to avoid that.
    n_cols = 2 * len(interfaces) + 5
    data = np.loadtxt(data_file, dtype=str, usecols=np.arange(n_cols))
    data = data[nskip:]  # Skip initial entries
    
    # Check if we have ptype information (look for correct patterns)
    has_ptype = False
    ptype_col = None
    
    # Look for ptype patterns in the data - use correct patterns
    for col in range(data.shape[1]):
        sample_values = data[:10, col]  # Check first 10 rows
        for val in sample_values:
            if isinstance(val, str) and (re.match(r'\d+[LR]M[LR]\d+', val) or val in ['RMR', 'RML', 'LMR', 'LML', 'L*L', 'R*R']):
                has_ptype = True
                ptype_col = col
                break
        if has_ptype:
            break
    
    if has_ptype:
        _log(f"Found ptype information in column {ptype_col}")
        # Extract direction information from ptype
        directions = []
        start_interfaces = []
        end_interfaces = []
        
        for i, row in enumerate(data):
            ptype = row[ptype_col]
            if isinstance(ptype, str):
                # Parse using the correct logic from conv_inf_py.py
                direction = parse_ptype_direction(ptype)
                directions.append(direction)
                
                # Extract start and end interface indices
                if ptype in ['RMR', 'RML', 'LMR', 'LML', 'L*L', 'R*R']:
                    # Simple format - ensemble 0
                    start_interfaces.append(-1)
                    end_interfaces.append(0)
                else:
                    # Complex format with interface indices
                    match = re.match(r'^(\d+)([LR]M[LR])(\d+)$', ptype)
                    if match:
                        a = int(match.group(1))  # start interface index
                        b = int(match.group(3))  # end interface index
                        start_interfaces.append(a)
                        end_interfaces.append(b)
                    else:
                        start_interfaces.append(0)
                        end_interfaces.append(0)
            else:
                directions.append(0)  # Default for non-ptype entries
                start_interfaces.append(0)
                end_interfaces.append(0)
    else:
        _log("No ptype information found, using standard format")
        directions = []
        start_interfaces = []
        end_interfaces = []
    
    # Identify non-zero paths (those with "----" in the zero-ensemble column)
    # Adjust column index based on whether ptype is present
    zero_col = 4 if not has_ptype else 5  # Assumes ptype is typically after maxop
    if zero_col < data.shape[1]:
        non_zero_paths = data[:, zero_col] == "----"
    else:
        # Fallback: look for "----" in any column after maxop
        non_zero_paths = data[:, 3] == "----"
    
    # Replace "----" with "0.0" for numerical processing
    data[data == "----"] = "0.0"
    non_zero_paths = np.full_like(non_zero_paths, True)
    
    # Extract path information
    D = {}
    D["pnr"] = data[non_zero_paths, 0:1].astype(int)  # Path numbers
    D["len"] = data[non_zero_paths, 1:2].astype(int)  # Path lengths
    D["maxop"] = data[non_zero_paths, 2:3].astype(float)  # Maximum order parameter
    D['minop'] = data[non_zero_paths, 3:4].astype(float)
    
    # Add ptype-derived information if available
    if has_ptype:
        D["ptype"] = data[non_zero_paths, ptype_col]  # Path types
        D["direction"] = np.array([directions[i] for i in range(len(directions)) if non_zero_paths[i]])
        D["start_intf"] = np.array([start_interfaces[i] for i in range(len(start_interfaces)) if non_zero_paths[i]])
        D["end_intf"] = np.array([end_interfaces[i] for i in range(len(end_interfaces)) if non_zero_paths[i]])
    
    # Determine data columns for path_f and path_w
    data_start_col = ptype_col + 1 if has_ptype else 4
    D["path_f"] = data[non_zero_paths, data_start_col : data_start_col + len(interfaces)].astype(float)  # Path occurrences
    D["path_w"] = data[non_zero_paths, data_start_col + len(interfaces) : data_start_col + 2 * len(interfaces)].astype(float)  # Path weights
    
    # Calculate weights w = path_f / path_w
    with np.errstate(divide="ignore", invalid="ignore"):
        w = D["path_f"] / D["path_w"]
        w[np.isnan(w)] = 0

        # Normalize weights to match total number of samples
        w = w / np.sum(w, axis=0) * np.sum(D["path_f"], axis=0)
    w[np.isnan(w)] = 0.0
    wsum = np.sum(w, axis=0)
    
    # # Calculate local crossing probabilities (ploc) using WHAM
    # ploc_wham = np.zeros(len(interfaces))
    # ploc_wham[0] = 1.0
    
    # for i, intf_p1 in enumerate(interfaces[1:]):
    #     h1 = D["maxop"] >= intf_p1
    #     nj = wsum[:i + 1]  # Number of paths crossing lambda_i for each ensemble up to i
    #     njl = np.sum(h1 * w[:, : i + 1], axis=0)  # Number of paths crossing lambda_i+1
    #     ploc_wham[i + 1] = np.sum(njl) / np.sum(nj / ploc_wham[: i + 1])
    
    # # Calculate unbiased path weights
    # A = np.zeros_like(D["maxop"])
    # Q = 1 / np.cumsum(wsum / ploc_wham[:-1])
    
    # for j, pathnr in enumerate(D["pnr"][:, 0]):
    #     # Find the highest interface crossed by this path
    #     K = min(
    #         np.where(D["maxop"][j] > interfaces)[0][-1] if np.any(D["maxop"][j] > interfaces) else 0, 
    #         len(interfaces) - 2
    #     )
    #     A[j] = Q[K] * np.sum(w[j])
    
    # Store results
    results = {
        'interfaces': interfaces,
        'path_data': D,
        'weights_matrix': w,
        # 'unbiased_weights': A,
        # 'ploc_wham': ploc_wham,
        # 'Q_factors': Q,
        'has_ptype': has_ptype,
        'lm1': lm1,
    }
    
    _log(f"Processed {len(D['pnr'])} paths")
    _log(f"Interfaces: {interfaces}")
    # _log(f"Local crossing probabilities (WHAM): {ploc_wham}")
    
    if has_ptype:
        _log(f"Path type information detected:")
        _log(f"  Forward paths (dir=1): {np.sum(D['direction'] == 1)}")
        _log(f"  Backward paths (dir=-1): {np.sum(D['direction'] == -1)}")
        _log(f"  Other paths (dir=0): {np.sum(D['direction'] == 0)}")
    
    return results

def _drop_time_column(data):
    """order.txt rows are [time, op, ...]; keep the order parameter columns as (n_frames, n_op)."""
    data = np.asarray(data, dtype=float)
    if data.ndim == 1:
        # A single line: [time, op, ...]
        data = data.reshape(1, -1)
    return data[:, 1:] if data.shape[1] > 1 else data


def load_order_from_path(path_dir):
    """Load the order parameters of one path from <path_dir>/order.txt (time column dropped)."""
    order_file = Path(path_dir) / "order.txt"
    if not order_file.exists():
        return None
    try:
        data = np.loadtxt(order_file, comments='#')
    except Exception:
        return None
    return _drop_time_column(data)


def load_order_from_h5(h5, pnr):
    """
    Order parameters of path ``pnr`` from an open h5 archive (time column dropped).

    The archive layout is that of ``inft store_txt -order``: one group per
    path number holding the full ``order.txt`` array as dataset
    ``<pnr>/order.txt``. Returns None when the path is not in the archive.
    """
    key = f"{int(pnr)}/order.txt"
    if key not in h5:
        return None
    return _drop_time_column(h5[key][()])


def load_orders_h5(h5_file, pnrs=None) -> Dict[int, np.ndarray]:
    """
    Order parameters from an ``inft store_txt`` archive as a dictionary {pnr: (n_frames, n_op)}.

    Reads every path in the archive, or only ``pnrs`` (paths missing from
    the archive are left out of the dictionary). Requires h5py.
    """
    import h5py

    with h5py.File(h5_file, "r") as h5:
        if pnrs is None:
            pnrs = [int(k) for k in h5.keys() if k.isdigit() and "order.txt" in h5[k]]
        orders = {}
        for pn in pnrs:
            order = load_order_from_h5(h5, pn)
            if order is not None:
                orders[int(pn)] = order
    return orders


class OrderSource:
    """
    Per-path order parameters from either an h5 archive or ``<load_dir>/<pnr>/order.txt``.

    The archive (``inft store_txt -order``) is used when ``h5_file`` is
    given, the load folder otherwise. Use as a context manager so the archive
    is closed again::

        with OrderSource(load_dir="load", h5_file="archive.h5") as src:
            orders = src.get(1234)
    """

    def __init__(self, load_dir=None, h5_file=None):
        if load_dir is None and h5_file is None:
            raise ValueError("give load_dir or h5_file")
        self.load_dir = None if load_dir is None else Path(load_dir)
        self.h5_file = None if h5_file is None else Path(h5_file)
        self._h5 = None
        if self.h5_file is not None:
            import h5py
            self._h5 = h5py.File(self.h5_file, "r")

    def get(self, pnr):
        """(n_frames, n_op) order parameters of path pnr, or None when unavailable."""
        if self._h5 is not None:
            return load_order_from_h5(self._h5, pnr)
        return load_order_from_path(self.load_dir / str(int(pnr)))

    def close(self):
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __str__(self):
        return f"{self.h5_file} (h5)" if self.h5_file is not None else f"{self.load_dir}/<pnr>/order.txt"


def load_path_order_data(weight_results: Dict, load_dir=None, verbose: bool = False, h5_file=None) -> Dict:
    """
    Load the order parameters of every path into weight_results['path_data'].

    From the ``inft store_txt`` archive ``h5_file`` when given, else from
    ``<load_dir>/<pnr>/order.txt``.

    Adds 'orders' (list of (n_frames, n_op) arrays, None when missing),
    'order_lengths' and 'has_order'. This keeps all trajectories in memory,
    which the extended-memory analysis and TICA need; for path lengths alone
    use :func:`compute_path_taus`, which streams and caches instead.
    """
    D = weight_results['path_data']
    pnrs = np.asarray(D['pnr']).ravel().astype(np.int64)
    n_paths = len(pnrs)
    orders = []
    order_lengths = np.zeros(n_paths, dtype=int)
    has_order = np.zeros(n_paths, dtype=bool)
    if h5_file is not None:
        by_pnr = load_orders_h5(h5_file, pnrs)
        get = by_pnr.get
    else:
        get = OrderSource(load_dir=load_dir).get
    for i, pn in enumerate(pnrs):
        order = get(int(pn))
        orders.append(order)
        if order is not None:
            order_lengths[i] = len(order)
            has_order[i] = True
    D['orders'] = orders
    D['order_lengths'] = order_lengths
    D['has_order'] = has_order
    if verbose:
        n_ok = int(has_order.sum())
        print(f"Loaded order parameters for {n_ok}/{n_paths} paths")
        if n_ok:
            L = order_lengths[has_order]
            print(f"  path length: mean {L.mean():.1f}, std {L.std():.1f}, min {L.min()}, max {L.max()}")
    return weight_results


def compute_path_taus(weight_results: Dict, load_dir=None, lm1=None, cache_file=None,
                      recompute: bool = False, progress_factory=None, h5_file=None) -> Dict:
    """
    Compute tau, tau1, tau2 and taum for every path and store them in
    weight_results['path_data'] (keys 'tau', 'tau1', 'tau2', 'taum', 'has_tau').

    Merges the notebook's `load_path_order_data` and `compute_path_taus` into
    a single pass, so the order parameters of all paths are never held in
    memory at once. Per-path results are cached by path number in
    `cache_file` (.npz); only paths missing from the cache are read, from the
    ``inft store_txt`` archive ``h5_file`` when given, else from
    <load_dir>/<pnr>/order.txt, so rerunning on a growing simulation only
    reads the new paths. The cache is discarded if the interfaces or lm1
    have changed.
    """
    from ._tistools import tistools
    from tistools import get_tau_staple, get_tau1_staple, get_tau2_staple

    D = weight_results['path_data']
    interfaces = weight_results['interfaces']
    pnrs = np.asarray(D['pnr']).ravel().astype(np.int64)
    n_paths = len(pnrs)
    start_intfs = np.asarray(D['start_intf']).astype(int)
    end_intfs = np.asarray(D['end_intf']).astype(int)

    # tau, tau1, tau2, has_tau per path number
    cache = {}
    if cache_file is not None and Path(cache_file).exists() and not recompute:
        try:
            c = np.load(cache_file)
            same_intf = np.allclose(c['interfaces'], interfaces)
            c_lm1 = float(c['lm1'])
            same_lm1 = (np.isnan(c_lm1) and lm1 is None) or (lm1 is not None and c_lm1 == lm1)
            if same_intf and same_lm1:
                cache = {int(p): (t, t1, t2, h) for p, t, t1, t2, h in
                         zip(c['pnr'], c['tau'], c['tau1'], c['tau2'], c['has_tau'])}
        except Exception:
            cache = {}

    tau = np.zeros(n_paths)
    tau1 = np.zeros(n_paths)
    tau2 = np.zeros(n_paths)
    has_tau = np.zeros(n_paths, dtype=bool)

    todo = []
    for i, pn in enumerate(pnrs):
        hit = cache.get(int(pn))
        if hit is None:
            todo.append(i)
        else:
            tau[i], tau1[i], tau2[i], has_tau[i] = hit

    n_missing = n_error = 0
    progress = progress_factory(pnrs[todo]) if (progress_factory and todo) else None
    source = OrderSource(load_dir=load_dir, h5_file=h5_file) if todo else None
    for step, i in enumerate(todo):
        orders = source.get(pnrs[i])
        if orders is None:
            n_missing += 1
        else:
            start, end = start_intfs[i], end_intfs[i]
            try:
                tau[i] = get_tau_staple(orders, start, end, interfaces, lm1=lm1)
                tau1[i] = get_tau1_staple(orders, start, end, interfaces, lm1=lm1)
                tau2[i] = get_tau2_staple(orders, start, end, interfaces, lm1=lm1)
                has_tau[i] = True
            except Exception:
                n_error += 1
        if progress is not None:
            progress(step)
    if source is not None:
        source.close()

    if cache_file is not None and todo:
        for i in todo:
            cache[int(pnrs[i])] = (tau[i], tau1[i], tau2[i], has_tau[i])
        keys = np.fromiter(cache.keys(), dtype=np.int64)
        vals = np.array(list(cache.values()), dtype=float).reshape(-1, 4)
        Path(cache_file).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_file, pnr=keys, tau=vals[:, 0], tau1=vals[:, 1], tau2=vals[:, 2],
                 has_tau=vals[:, 3].astype(bool), interfaces=np.asarray(interfaces, dtype=float),
                 lm1=np.nan if lm1 is None else float(lm1))

    D['tau'] = tau
    D['tau1'] = tau1
    D['tau2'] = tau2
    D['taum'] = tau - tau1 - tau2
    D['has_tau'] = has_tau

    return {
        'n_paths': n_paths,
        'n_cached': n_paths - len(todo),
        'n_read': len(todo) - n_missing,
        'n_missing': n_missing,
        'n_error': n_error,
        'n_with_tau': int(has_tau.sum()),
    }


def compute_xi_running(D: Dict) -> np.ndarray:
    """
    Running estimate of the lm1 correction factor xi for every prefix of the paths.

    Ptype branch of the notebook's `compute_xi_from_trajs`: of the [0-] paths
    (weighted by their ensemble-0 occurrence path_f[:, 0]), xi is the fraction
    that ends on the right (LMR, RMR) rather than the left (LML, RML).
    Returns xi[n] for the first n + 1 paths (NaN until a [0-] path ends).
    """
    ptype = np.asarray(D['ptype']).astype(str)
    fac = np.asarray(D['path_f'])[:, 0].astype(float)
    ptype = np.where(ptype == 'L*L', 'LML', np.where(ptype == 'R*R', 'RMR', ptype))
    r_end = np.where(np.isin(ptype, ['LMR', 'RMR']), fac, 0.0)
    l_end = np.where(np.isin(ptype, ['LML', 'RML']), fac, 0.0)
    r_cum = np.cumsum(r_end)
    tot_cum = r_cum + np.cumsum(l_end)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tot_cum > 0, r_cum / tot_cum, np.nan)

def compute_xi(D: Dict) -> float:
    """lm1 correction factor xi from all paths (last value of :func:`compute_xi_running`)."""
    xi = compute_xi_running(D)
    return float(xi[-1]) if len(xi) else float("nan")


def order_trajectories(weight_results: Dict, load_dir=None, h5_file=None):
    """
    Order-parameter trajectories and MC path weights, e.g. for TICA.

    The weight of a path is its normalised weight summed over all ensembles
    (``weights_matrix``). Loads the order parameters first if needed (from
    ``h5_file`` or ``load_dir``).
    """
    D = weight_results['path_data']
    if 'orders' not in D:
        if load_dir is None and h5_file is None:
            raise ValueError("order parameters not loaded; pass load_dir or h5_file")
        load_path_order_data(weight_results, load_dir, h5_file=h5_file)
    weights = np.sum(weight_results['weights_matrix'], axis=1)
    trajectories, path_weights = [], []
    for order, weight in zip(D['orders'], weights):
        if order is None:
            continue
        trajectories.append(np.asarray(order, dtype=np.float32))
        path_weights.append(float(weight))
    return trajectories, path_weights
