# Start-turn memory and hydration in q[i, k] — P2C6 staple RETIS

Overview of the analysis of start-interface dependence ("memory") in the conditional
crossing probabilities q[i, k] of the P2C6 coarse-grained permeation system, and of the
collective variables (CVs) that explain it. All scripts live in `examples/staple_test/`.

Data: `infstapletis` on 172.18.15.42 (`DEFAULT_DATA_DIR` in `q_cv_discrepancy.py`),
203 326 path rows (all used, nskip = 0), 16 interfaces (Sec. 1–8.1; update with 244 911 rows and the head-group defect on 2330 paths in Sec. 8.2)
λ = [−24, −23.15, −21.15, −18, −13, −10.5, −8.6, −3.5, 0, 3.5, 8.6, 10.5, 13, 18, 21.15, 24] Å.

---

## 1. Main result

* The start dependence of q[i, k] comes from the **staple start turn**: paths that start
  at the interface two below the conditioning one (i = k−2 forward, i = k+2 backward),
  whose start turn begins beyond λ_{k−1}, have a higher q in 25 of 26 steps. The difference is
  significant (Benjamini–Hochberg q < 0.01) in 10 of them.
* For all **other** start interfaces, q[i, k] is uniform within statistical error
  (Σz² = 148 for 137 start/step combinations, no outlier after BH correction).
* The effect is largest in the upper acyl-chain region, just below the glycerol backbone,
  on both leaflets (from conf.gro relative to the bilayer COM: NC3/PO4 at |λ| ≈ 20 Å,
  GL1/GL2 ≈ 16 Å, first tail bead C1A ≈ 13 Å, C2A ≈ 9 Å; only 1 of 1361 W beads lies at
  |λ| < 13 Å). Water at n_w > 0 there has been dragged into the hydrophobic region by the
  permeant:
  fw k = 12 (λ 10.5 → 13 Å), Δq = +0.125 ± 0.010 (block error), and its mirror
  bw k = 4 (−10.5 → −13 Å), Δq = +0.134.
* There, start-turn paths carry about **2× more water** around the permeant
  (n_w at the λ11 crossing 0.70 ± 0.03 vs 0.34 ± 0.02). The excess is present at every λ
  of the approach, is the same on the descending and ascending branches of the turn,
  and does not fade within the observable time (~1–25 ps).
* Hydration accounts for **about half** of Δq at k = 12 (52 %, 95 % CI 37–73 %). No other
  recorded CV (orientation θ, velocity v_z, dλ/dt, lateral position, box size, approach
  time) differs between the groups. The rest points to a slower, hydration-related
  degree of freedom that the recorded CVs do not capture.

---

## 2. Data preparation and corrections

### 2.1 Path weights
For path p and ensemble e, with f_{p,e} the time fraction spent in the ensemble (frac columns of `infretis_data.txt`)
and π_{p,e} the path weight:

    w_{p,e} = f_{p,e} / min(π_{p,e}, 1) · Σ_p f_{p,e} / Σ_p (f_{p,e} / π_{p,e})

(identical to `calculate_infretis_weights` / `compute_weight_matrices_weights` in the notebook).
Implemented in `q_cv_discrepancy.load_path_table`.

**Correction — zero path weights after the restart.** Five rows written right after the
restart (pnr 117453–117477) have frac > 0 but π = 0.0. Then f/π = ∞, which sets the
normalisation of ensembles 2 and 12 to 0 and gives a single path the full weight of
ensembles 4 and 13. These five (path, ensemble) entries are dropped, with a warning.
The notebook's weight function has the same issue for data beyond ~117k rows.

### 2.2 Velocity sign in order.txt
order.txt columns: time, λ = 10·(z_permeant − z_bilayer) [Å], θ [deg], n_w, ⟨v_z⟩ of the permeant [nm/ps],
x, y, box_x (from `OP.py`, `COM_Distance`). Frame spacing 0.2 ps (0.02 ps × 10 subcycles).

**Correction — v_z sign.** Frames integrated backward in time after a shooting move are
stored with v_z as integrated, i.e. with the wrong sign (traj.txt `vel` = −1, always the
pattern −1…−1, +1…+1). `read_order` multiplies v_z by `vel` from traj.txt. For pnr ≲ 25 000,
where traj.txt no longer exists, it infers the single change point from where
v_z·dλ/dt changes sign. Checked against traj.txt, this is 99.85 % correct per frame.
After the correction, corr(v_z, dλ/dt) = 0.78–0.85 at every λ (before: −0.8 for λ < 0).
Without it, every start-turn comparison showed a spurious "start-turn paths arrive slower" signal.

---

### 2.3 n_w counting misses periodic images (not correctable afterwards)
`OP.py` computes n_w = `len(u.select_atoms("resname W and around 0.55 resname ALA"))`: the
number of water (W) beads within 0.55 of either of the two permeant beads. The Universe is
built from conf.gro, so MDAnalysis stores its box in Å (56.6 × 56.6 × 92.0). `calculate` then
overwrites the positions with GROMACS coordinates in nm and never updates the box. The
cutoff therefore acts as 0.55 nm, but the periodic box is effectively 56.6 nm, so periodic
images are ignored: waters across an x/y box edge are not counted.

In the data, mean n_w at the λ11 crossing drops from ≈ 0.63 to ≈ 0.43 when the permeant
is within 0.2 nm of a lateral edge, and recovers beyond ≈ 0.55 nm. About 36 % of crossings are
within 0.55 nm of an edge. The two groups are affected equally (35 % vs 37 % near an edge),
and the start-turn excess holds at every edge distance. On the edge-free subset (≥ 0.55 nm)
Δn_w = +0.40 ± 0.04 (all paths: +0.36 ± 0.03). So the artefact adds noise and couples n_w
weakly to x and the box size, but does not create the effect (`fig_k12_nw_edge`).

**Fix for future runs:** set `u.dimensions = [*box, 90, 90, 90]` (box in nm, the same unit as
the positions) in `calculate` before the selection.

## 3. Definitions

### 3.1 Conditional crossing probability (memory_analysis formula)
Forward (i < k−1): P(reach λ_k | reached λ_{k−1}, started at i)

    q[i,k] = Σ_{pe=i+1}^{k} W_pe[i, k:] / Σ_{pe=i+1}^{k} W_pe[i, k−1:]

Backward (i > k+1): P(reach λ_k | reached λ_{k+1}, started at i)

    q[i,k] = Σ_{pe=k+2}^{i+1} W_pe[i, :k+1] / Σ_{pe=k+2}^{i+1} W_pe[i, :k+2]

Per path, the weight entering q[·, k] is W_p = Σ_{e} w_{p,e} over the ensembles of the
formula. The outcome is success = 1 if the path ends at/beyond λ_k. Then
q = Σ W_p·success / Σ W_p over the participating paths (`q_cv_discrepancy.participants`).
The trivial adjacent start (i = k−1 forward / k+1 backward, q = 1) is excluded. The ptype
"aXMXb" gives the start a and end b.

### 3.2 Groups
* **start turn / adjacent start**: i = k−2 (fw) or i = k+2 (bw). A staple path starting at
  λ_{k−2} begins with a turn from above λ_{k−1}, dips below λ_{k−2} and returns.
* **other starts**: i ≤ k−3 (fw) or i ≥ k+3 (bw), pooled.
* Δq = q[adjacent] − q[other starts].

### 3.3 CV features (`q_cv_discrepancy.path_features`)
Backward paths are mirrored (λ → −λ, v_z → −v_z) so that "forward along the path" is always positive.

* **conditioning crossing c**: first frame with λ ≥ λ_{k−1} *after* the path has first been
  below its start interface λ_i (otherwise the start turn of i = k−2 would be counted).
* `CV@cross`: value at frame c. `dop@cross` = (λ_c − λ_{c−1})/Δt.
* `CV_seg`: mean over the last approach λ_{k−2} → λ_{k−1} (from the last frame below λ_{k−2}
  to c). This is the same λ segment for every start, so groups are comparable.
* `CV_win`: mean over the last 25 frames (5 ps) before c, but never before the last frame
  below λ_i. **Biased for i = k−2** (see 5.4); reported but not used for conclusions.
* `t_since_prev_intf`: duration of the last approach λ_{k−2} → λ_{k−1};
  `t_from_start_intf`: time since the last frame below λ_i (a proxy for the start, never used as a CV).
* **n_w**: number of water (W) beads within 0.55 nm of any permeant bead.

---

## 4. Statistics

| quantity | formula / method |
|---|---|
| weighted mean, SD | W-weighted |
| effective sample size | n_eff = (Σ W)² / Σ W² (Kish) |
| shift of a CV | SMD = (μ_adj − μ_other) / σ_other; weighted KS distance |
| overlap | P(x_adj > x_other) = weighted AUC (ties ½); 0.5 = no difference |
| predictive power for success | weighted AUC of the CV for success; 5-fold cross-validated AUC of a logistic model |
| CV-explained part of Δq | **direct standardization** (model-free): Δq_pred = Σ_b [p_adj(b) − p_other(b)] q_other(b) over CV bins (n_w: fixed bins at k = 12, deciles of the other-start distribution elsewhere); explained fraction = Δq_pred / Δq. Several CVs at once: linear logistic model fitted on the other-start paths, Δq_pred = ⟨P⟩_adj − ⟨P⟩_other. Both agree within 1–2 points for single CVs |
| heterogeneity over starts | χ² = Σ_i n_eff,i (q_i − q̄)² / (q̄(1−q̄)), df = #starts − 1; permutation p (start labels shuffled over paths) |
| explained heterogeneity | χ²_res with q_i → q_i − q_pred,i; explained_excess = (χ² − χ²_res)/(χ² − df) |
| outlier per start | leave-one-out z = (q_i − q_−i)/√(se_i² + se_−i²), se = √(q(1−q)/n_eff); reference either all other starts or only the other non-adjacent starts |
| contiguous clusters | best split of the ordered starts into 2–3 segments by between-segment χ²; permutation p of the maximum (accounts for the search over splits) |
| multiple testing | Benjamini–Hochberg over all (dir, k) or (dir, k, i) |
| **uncertainties (all figures)** | **Markov-chain errors** (below): recursive block errors / 10-block jackknife |
| uncertainties (scan scripts `q_startturn_scan`, `q_memory_scan` only) | bootstrap over paths; superseded by `startturn_block.csv` |

### Block errors (`block_errors.py`)
The same procedure as `inftools.analysis.rec_error_staple` for the q matrix:
1. Order the paths by their row in `infretis_data.txt` (MC time).
2. Form the running weighted estimate θ(n) = Σ_{rows<n} W_p x_p / Σ_{rows<n} W_p every 50 rows,
   with W_p fixed at its final value.
3. Pass it to `compute_rel_errors_2d`: trim the first min(5, N/1000) snapshots, use block lengths
   1 … N/5, and take the error as the mean over block lengths > (N/5)/2 (plateau).

For differences, the running estimate of the difference itself is blocked. Per-start
q[i, k] errors are read directly from `qmat_block_errors_50.txt`. The method reproduces that
file exactly (q[10,12] = 0.639 ± 0.006 vs 0.640 ± 0.006). Block errors for q are about
equal to the independent-path errors. For n_w of the start-turn paths they are 2× larger
(statistical inefficiency ≈ 4), consistent with the hydration state being inherited
along the MC chain.

For **sparse groups** (few paths per snapshot, e.g. small start interfaces) the recursive
estimate is biased low: for fw 13, i = 7 it gave 0.019 vs 0.024–0.029 (jackknife) and 0.031
(independent paths). Means and differences therefore use **max(recursive block error,
delete-one-block jackknife over 10 contiguous MC blocks)**. For large groups the two agree
within ~10 % (Δq at k = 12: 0.0096 vs 0.0104). Statistics that are not running averages
(refitted logistic models) use the 10-block jackknife. Histogram fractions and
standardization use the recursive estimate. All figures (`fig_*`) and `q_start_clusters.py`
now use these errors. `fig_memory_lambda_map.py` writes the start-turn table with
Markov-chain errors to `q_startturn_scan/startturn_block.csv`; with them, start-turn memory is
significant (BH q < 0.01) for fw 3, 6, 7, 11, 12, 13 and bw 0, 4, 9.

---

## 5. Analysis steps

### 5.1 First look at fw k = 12 by start group (`q_cv_discrepancy.py`)
Groups {0,1}, {2}, {3–10}: the high q for i = 0, 1 (12 paths, n_eff ≈ 7) and the dip at
i = 2 are not significant (permutation p = 0.25, 0.50). The high q[1,12] comes from weight
noise: the weighted value is 0.99 against an unweighted 0.80. Low-i paths are by-products
of shooting in ensembles 6–10 and carry weight only in ensembles 8–10. This led to the
systematic scans below. (The output folders `q_cv_discrepancy_k12*` and
`q_cv_discrepancy_bw_k4` predate both corrections in Sec. 2 and are superseded.)

### 5.2 Heterogeneity scan over all q[i, k] (`q_memory_scan.py`)
χ² over start interfaces per (dir, k), with a permutation test. Done on 117k paths before
the corrections. It flagged fw 12 and bw 4 (and weakly fw 7) and showed that the adjacent
start is the high one in most steps. Superseded by 5.3.

### 5.3 Start-turn scan, all k (`q_startturn_scan.py`, output `q_startturn_scan/`)
Adjacent start vs pooled other starts, for 13 forward and 13 backward steps
(n_eff ≥ 20 in both groups). Columns: Δq with bootstrap 95 % CI, BH-adjusted permutation p,
n_w shift (SMD of ⟨n_w⟩_seg), fraction of Δq explained by ⟨n_w⟩_seg and by all clean CVs.

| step | λ range (Å) | q_adj | q_other | Δq [95 % CI] | BH q | SMD n_w | expl. n_w | expl. all |
|---|---|---|---|---|---|---|---|---|
| fw 3 | −21.15 → −18 | 0.509 | 0.443 | +0.066 [0.031, 0.099] | 0.003 | −0.24 | 16 % | 21 % |
| fw 7 | −8.6 → −3.5 | 0.063 | 0.038 | +0.025 [0.016, 0.036] | 0.002 | −0.17 | 12 % | 16 % |
| fw 10 | 3.5 → 8.6 | 0.258 | 0.225 | +0.033 [0.011, 0.055] | 0.005 | 0.00 | 0 % | 8 % |
| fw 11 | 8.6 → 10.5 | 0.772 | 0.702 | +0.071 [0.025, 0.111] | 0.003 | +0.15 | 11 % | 7 % |
| **fw 12** | **10.5 → 13** | **0.639** | **0.514** | **+0.125 [0.094, 0.153]** | **0.002** | **+0.75** | **52 %** | **55 %** |
| fw 13 | 13 → 18 | 0.607 | 0.569 | +0.038 [0.012, 0.064] | 0.009 | +0.14 | −6 % | −10 % |
| bw 0 | −23.15 → −24 | 0.609 | 0.554 | +0.055 [0.025, 0.086] | 0.003 | +0.25 | 34 % | 34 % |
| **bw 4** | **−10.5 → −13** | **0.660** | **0.526** | **+0.134 [0.106, 0.162]** | **0.002** | **+0.77** | **36 %** | **42 %** |
| bw 9 | 8.6 → 3.5 | 0.073 | 0.050 | +0.023 [0.011, 0.034] | 0.003 | −0.15 | 22 % | 29 % |
| bw 10 | 10.5 → 8.6 | 0.182 | 0.152 | +0.030 [0.012, 0.048] | 0.005 | +0.06 | 0 % | 8 % |

The other 16 steps show no significant start-turn memory. Δq > 0 in 25 of 26 steps.

### 5.4 Window artefact in dλ/dt and v_z (k = 12)
`dop_win` and `vz_win` seemed to explain 84 % and 70 % of Δq. The cause is the window: for
i = k−2 it is cut at λ_{k−2}, so 84 % of start-turn windows are shorter than 5 ps (mean
2.7 ps vs 5.0 ps), and dop_win ≈ (λ11 − λ10)/window length (corr 0.98). Recomputing
the window with the same cut-off for all paths gives equal lengths (2.69 vs 2.68 ps) and
no shift (SMD −0.03 / −0.06, explained −1 %). The full 5 ps window *reverses* the sign,
because it then includes the descending start turn. n_w is robust under all three
definitions (52–58 %). Velocities at the crossing are identical (SMD +0.07, +0.03).
(`q_startturn_scan/win_matched_fw_k12.csv`)

### 5.5 Other CVs at k = 12 (`fig_cv_ridge_k12.py`)
Distributions on a common standardized axis, z = (CV − μ_other)/σ_other. Only n_w shifts
(SMD +0.75 approach, +0.60 at crossing). Box size: +0.33 SMD, 7 % — most likely correlation
along the MC chain, not physics. θ: +0.10, and it predicts *against* the effect (−9 %).
All others |SMD| ≤ 0.08. All CVs combined: 55 % [41, 76].

### 5.6 Where along λ, and how long (`fig_memory_lambda_map.py`, `fig_memory_persistence.py`)
* Mapping all steps on physical λ: the two largest memory effects (fw 12, bw 4) sit at
  mirror positions ±(10.5–13) Å and coincide with the only large hydration shifts.
  Elsewhere the memory, if any, has no hydration signature.
* Binned by approach duration (= time since the turn for the start-turn paths), neither
  the excess n_w nor Δq fades: per-bin Δq = +0.10 … +0.17 (fw 12), +0.10 … +0.16 (bw 4);
  bin medians span 1–7 ps, the last bin covers 5–25 ps.

### 5.7 Start-interface outliers and clusters beyond the start turn (`q_start_clusters.py`)
* Against all other starts, the apparent low cluster i = 7–9 at fw 12 / bw 4 (and bw 0 i = 3,
  fw 3 i = 0) is just the complement of the high adjacent start, which dominates the reference.
* Against the other **non-adjacent** starts: Σz² = 148 for n = 137 (≈ n expected without
  memory), smallest BH q = 0.52. The best contiguous clusters (fw 13 i = 10 low, fw 15 i = 12
  low) have p ≈ 0.03, BH q ≈ 0.13. There is no start dependence beyond the start turn.
* Across all 165 start interfaces, the observed Δq_i correlates with the n_w-predicted Δq_i
  (r = 0.57; adjacent starts only r = 0.84), but its magnitude is ≈ 3.5× larger. n_w gets
  the sign right and underestimates the size, as expected for a noisy proxy of a slower
  hydration variable.

### 5.8 Final figures for fw k = 12 (`fig_k12_hydration.py`, block errors)
* **Fig. 1** — (a) q[i,12] per start (from the q-matrix block errors), (b) histogram of
  n_w at the λ11 crossing, (c) mean n_w per start interface. Only i = 10 differs, in q and in n_w.
* **Fig. 2** — path-averaged n_w vs λ before the λ11 crossing: other starts (approach from below)
  vs start turn split at its turning point (descending / ascending). Bins aligned on λ10, λ11
  (width 0.2375 Å), crossing frame excluded, n_eff ≥ 50 per bin (actual ≥ 770), block errors.

| quantity (fw k = 12) | value ± block error |
|---|---|
| q[10,12] | 0.639 ± 0.006 |
| q[≤9,12] | 0.514 ± 0.009 |
| Δq | +0.125 ± 0.010 |
| n_w at λ11 crossing, start turn / other | 0.699 ± 0.028 / 0.337 ± 0.016 |
| Δn_w | +0.362 ± 0.033 (ratio 2.1) |
| fraction dry (n_w = 0), start turn / other | 0.479 ± 0.019 / 0.726 ± 0.012 |
| P(n_w,turn > n_w,other) | 0.63 |
| n_w per start i = 2…9 | 0.24–0.41, all consistent with 0.34 |

### 5.9 Are the CV distribution differences significant? (`fig_k12_cv_checks.py`)
Histogram differences (start turn vs other starts, k = 12) were tested with block errors per
bin (χ² = Σ_b (f1_b − f2_b)² / s_b², df = n_bins − 1). Lateral position x, y is physically
irrelevant (the bilayer is laterally homogeneous) and serves as a **negative control** for
correlation along the MC chain.

| CV at λ11 crossing | SMD ± block SE | χ²/df block | χ²/df iid |
|---|---|---|---|
| n_w | +0.60 ± 0.05 | 98 | 197 |
| θ | +0.10 ± 0.03 | 6.6 | 5.4 |
| x/L (control) | −0.09 ± 0.05 | 3.5 | 5.2 |
| y/L (control) | −0.03 ± 0.04 | 1.5 | 2.0 |
| box L_x | +0.32 ± 0.04 | 7.2 | 7.5 |
| dλ/dt | +0.07 ± 0.03 | 1.0 | 0.9 |

The x control still reaches χ²/df 3.5 under block errors. The lineages of slowly varying,
inherited variables (lateral position, box size) are not fully decorrelated even at the largest
block length (~40k paths), so χ²/df of a few is the noise floor for such variables. Against
that floor, n_w (98) is unambiguous. θ (6.6, a small shift of +0.10 SD, predicting against Δq)
and box L_x (7.2, +0.32 SD, 7 % of Δq) are at most weak effects that cannot be cleanly
separated from chain correlation. dλ/dt shows no difference.

Per start interface (`fig_k12_nw_per_start`): P(n_w = 0) = 0.68–0.80 for every i = 2…9 and
0.48 for i = 10. ⟨n_w⟩ = 0.24–0.41 (i ≤ 9, all within errors of each other) vs 0.70 (i = 10).
The hydration step is confined to the start turn.

### 5.10 The dip at i = 3 for k = 12
q[3,12] = 0.374 ± 0.106 (q-matrix block error) vs 0.653, 0.625, 0.583, 0.519 for i = 2, 4, 5, 6.
Against i = 2, 4, 5, 6 pooled: Δq = −0.21 ± 0.08 (block, z = −2.6); permutation p = 0.036
(one-sided); after multiple-testing correction over the 137 non-adjacent cases, BH q = 0.52.
* i = 3 has only 40 paths (n_eff = 18.5). The unweighted q is 0.475 vs 0.552 for the
  neighbours; the weighted dip comes from two heavy failures (W = 49.4, 31.2 of ΣW = 357).
  Without those two paths, q[3,12] = 0.476.
* No CV distinguishes i = 3 (`q_cv_discrepancy.py --k 12 --groups "3;2,4,5,6"`): the all-CV
  model trained on i = 2, 4, 5, 6 predicts 0.557 for i = 3, and its CV AUC inside the
  neighbours is 0.55. ⟨n_w⟩ at i = 3 (0.25 ± 0.12) is within errors of the neighbours.
* Conclusion: weight noise from a small sample, not a physical effect.

---

## 6. Caveats

* "Explained fraction" is model-dependent. A model fitted on the other starts gives 52 %. A
  model fitted on all paths gives ~26 %, because start-turn paths depend less steeply on n_w.
  It shows that hydration accounts for part of the memory, not that it causes it.
* Explained fractions with block errors (fw k = 12): ⟨n_w⟩ approach 53 % ± 7 %, n_w at crossing 37 % ± 5 %, all CVs 55 % ± 8 % (±1 SE). The table in 5.3 still shows the earlier bootstrap CIs; `startturn_block.csv` has the block-error values.
* Beyond the start turn, with Markov-chain errors: Σz² = 144 for 137 non-adjacent start interfaces, smallest BH q = 0.12 (no start dependence).
* Only the CVs recorded in order.txt were available. Local lipid/head-group structure is not among them.
* Start interfaces with n_eff < 20 (scans) or < 10 (figures) are excluded. q for i = 0, 1 at k = 12 is weight noise.

---

## 7. Scripts and outputs

| script | purpose | output |
|---|---|---|
| `q_cv_discrepancy.py` | shared loaders/weights/features/statistics; per-k group comparison (`--direction fw\|bw --k --groups`) | `q_cv_discrepancy_[bw_]k{k}/` |
| `q_memory_scan.py` | heterogeneity of q over starts, all (dir, k) | `q_memory_scan/` |
| `q_startturn_scan.py` | adjacent vs other starts, all (dir, k); feature cache | `q_startturn_scan/` |
| `q_start_clusters.py` | leave-one-out outliers, contiguous clusters, n_w per start | `q_start_clusters/` |
| `block_errors.py` | block errors as in rec_error_staple; reader for `qmat_block_errors_*.txt` | — |
| `fig_k12_hydration.py` | **main figures** (q per start, n_w histogram, n_w per start, n_w(λ) profile) | `fig_k12_hydration_{main,profile}.{pdf,png}` |
| `fig_k12_cv_checks.py` | CV histograms with block errors and χ² tests, n_w per start (ridge + 2D), θ–x 2D histogram, n_w edge artefact | `fig_k12_{cv_hist_errors,nw_per_start,theta_x_2d,nw_edge}.*` |
| `fig_nwater_memory_k12.py` | SI: explained fraction with q-vs-n_w panels | `fig_nwater_memory_k12.*` |
| `fig_cv_ridge_k12.py` | SI: all CV distributions, explained share | `fig_cv_ridge_k12.*` |
| `fig_memory_lambda_map.py` | SI: Δq and hydration shift for all steps on the λ axis | `fig_memory_lambda_map.*` |
| `fig_memory_persistence.py` | SI: Δq and n_w vs approach duration | `fig_memory_persistence.*` |

Run from `examples/staple_test/` with the conda env (`~/anaconda3/envs/test/bin/python`):

    python q_startturn_scan.py            # ~40 min first time (reads ~161k order/traj files), then cached
    python q_start_clusters.py
    PYTHONPATH=../..:. python fig_k12_hydration.py   # needs inftools importable (block errors)

---

## 8. Head-group defect at the crossing (new trajectories, `crossing_defect_features.py`)

After the restart, xtc (all atoms, 2 ps) and, for part of the paths, trr (0.2 ps) are kept in
load/. For the 303 new fw k = 12 paths, the frame at the λ11 crossing was analysed with
periodic boundaries (exact trr frame for 197 paths, nearest xtc frame otherwise; mean offset
0.7 ps). Features: n_w (PBC), shell water linked to interfacial water (W-W < 6 Å up to
|z| ≥ 16 Å), finger size (connected W inside the hydrophobic region), and the **local PO4
shift**: mean height of the permeant-leaflet phosphates within 10 Å laterally minus the
leaflet mean (negative = pulled towards the centre).

| feature | start turn | other starts | SMD ± err | AUC(success) in other starts | explained (standardization) |
|---|---|---|---|---|---|
| **PO4 shift (Å)** | **−1.58** | **+0.16** | **−1.38 ± 0.20** | **0.31** | **+92 % ± 37 %** |
| n_w (PBC) | 0.46 | 0.14 | +0.80 ± 0.31 | 0.50 | 0 % |
| water finger size | 0.66 | 0.15 | +0.97 ± 0.38 | 0.48 | 0 % |
| linked to interface | 0.31 | 0.11 | +0.64 ± 0.27 | 0.52 | +9 % ± 15 % |

Δq in this sample = +0.255 ± 0.149 (n_eff 80 / 38). Logistic: PO4 shift alone 84 % ± 54 %,
with n_w 77 % ± 55 %. Unweighted and trr-only subsets give the same picture. Success per
quartile of PO4 shift (unweighted): start turn 0.78 / 0.84 / 0.73 / 0.50, other starts
0.50 (n = 4) / 0.77 / 0.69 / 0.36; at equal PO4 shift the start-turn excess largely
disappears. The PO4 shift correlates only weakly with n_w (r = −0.24) and is a slow
variable (r = 0.95 between the exact and the ~0.7 ps-offset xtc frame, vs 0.65 for n_w).

**Interpretation (tentative, small sample, newest part of the chain only):** the hidden
variable behind the start-turn memory at k = 12 is most likely a local head-group
depression (membrane defect) left by the start turn. n_w is a fast, noisy correlate of it,
which explains why n_w gets the sign right but only ~half the size. To test this on the full
statistics, the PO4 shift has to be recorded as a CV in order.txt (OP.py) for all paths.

### 8.1 Update with 592 paths (load/ up to pnr 213700)

`xtc_inventory.py` + `crossing_defect_features.py` (incremental cache; 201 exact trr frames,
391 nearest xtc frames, mean offset 0.66 ps). Discrete counts (n_w, finger, linked) are now
standardized on their exact values (0, 1, 2, ≥3); the earlier quantile bins merged n_w = 0
and 1 (0 % artefact). `quantile_bins` now gives a point mass its own bin (λ map: fw 12 51 %,
bw 4 39 %, previously 50 % / 36 %).

| feature | start turn | other starts | SMD ± err | AUC(success) other | explained (standardization) |
|---|---|---|---|---|---|
| **PO4 shift (Å)** | **−1.41** | **−0.06** | **−1.06 ± 0.21** | **0.33** | **+78 % ± 49 %** |
| n_w (PBC) | 0.42 | 0.27 | +0.30 ± 0.27 | 0.59 | +8 % ± 13 % |
| water finger size | 0.63 | 0.31 | +0.45 ± 0.28 | 0.56 | +10 % ± 20 % |
| linked to interface | 0.28 | 0.20 | +0.20 ± 0.23 | 0.54 | +5 % ± 13 % |

Δq = +0.180 ± 0.129 (n_eff 150 / 78). Logistic: PO4 85 % ± 56 %, n_w 14 % ± 10 %,
PO4 + n_w 82 % ± 52 %. The 288 paths added since the first analysis reproduce the pattern
independently (PO4 −1.39 vs +0.07 Å; success by PO4 quartile deep→flat: start turn
0.78/0.68/0.62/0.59, other 0.71/0.54/0.44/0.32).

Frame figures (`fig_po4_frames.py`): best pairs found by `po4_pair_candidates.csv` (all
i = 10 paths with trr; same n_w at the crossing; turn depth within 1.5 Å):
* `po4_frames_dry/`: 207910 (success) vs 205888 (failure), both dry (n_w = 0): PO4
  −3.5/−3.9/−3.3 Å vs +1.2/+0.6/+0.8 Å at tip/crossing/λ12-or-turn-back. Largest persistent
  contrast; shows the PO4 effect without water.
* `po4_frames_matched/`: 207772 (success) vs 204587 (failure), matched at the turn tip
  (λ 8.2 / 8.1 Å, PO4 −0.6 / −1.7 Å, n_w 1): the contrast develops on the approach
  (crossing −3.2 vs +0.3 Å).
* `po4_frames/`: 207772 vs 207324 (first pair).

### 8.2 Update with 244 911 paths (2026-11-03)

The run continued to pnr 244 937 (infretis_data.txt 244 911 rows, +41 585 since Sec. 1–7).
`q_startturn_scan.py` read the 32 778 new order.txt files (features of older paths come from
the cache, their order.txt files are no longer in load/); `inft error_analysis_staple -i 50`
regenerated `qmat_block_errors_50.txt` (old files kept as `*_1014.*` in the data dir).

**Scan over all steps** (`q_startturn_scan/startturn_summary.csv`): Δq > 0 in 26 of 26 steps
(was 25), BH q < 0.01 in 8 (was 10; fw 10 and fw 13 now at 0.020 and 0.015; fw 6, bw 2,
bw 5, bw 6 moved from ≈ 0.04 to 0.012–0.020). Non-adjacent starts stay uniform
(rest χ²/df mean 0.97, max 2.27).

| fw k = 12 (block errors, `fig_k12_hydration.py`) | 203 k paths | 245 k paths |
|---|---|---|
| q[10,12] / q[≤9,12] | 0.639 / 0.514 | 0.644 ± 0.008 / 0.516 ± 0.009 |
| Δq | +0.125 ± 0.010 | +0.128 ± 0.009 |
| n_w at λ11 crossing, start turn / other | 0.699 / 0.337 | 0.682 ± 0.027 / 0.345 ± 0.015 (ratio 1.98) |
| bw k = 4 Δq | +0.134 | +0.123 |
| explained by ⟨n_w⟩_seg (scan), fw 12 / bw 4 | 52 % / 36 % | 44 % / 39 % |

**Old vs new paths separately** (split at row 203 326 = pnr 203 338; iid bootstrap errors;
explained = direct standardization on n_w@cross ∈ {0, 1, 2, ≥3}):

| subset | fw 12 Δq | n_w turn / other | explained by n_w | bw 4 Δq |
|---|---|---|---|---|
| old (12 173 paths) | +0.125 ± 0.014 | 0.70 / 0.34 | 38 % ± 6 % | +0.134 ± 0.015 |
| new (2 311 paths) | +0.142 ± 0.030 | 0.59 / 0.39 | 9 % ± 7 % | +0.067 ± 0.033 |

The start-turn Δq at k = 12 reproduces in the new paths alone, but their hydration excess is
smaller and explains little of it. The new subset spans about one block length (~40 k paths,
Sec. 5.9), so with block errors the change in the n_w share is ~1.5σ: suggestive only.

**Head-group defect, 2330 paths** (`crossing_defect_features.py`, run on the workstation in
`~/defect_run/`; 202 exact trr frames, 2128 nearest xtc frames, mean offset 0.69 ps; previous
results kept as `q_startturn_scan/crossing_defect_fw_k12*_1028.csv`). Δq = +0.144 ± 0.032
(n_eff 645 / 369).

| feature | start turn | other starts | SMD ± err | AUC(success) other | explained (standardization) |
|---|---|---|---|---|---|
| **PO4 shift (Å)** | **−1.23** | **−0.12** | **−0.79 ± 0.09** | **0.39** | **+52 % ± 13 %** |
| PO4 deepest (Å) | 16.62 | 18.07 | −0.73 ± 0.10 | 0.40 | +50 % ± 20 % |
| n_w (PBC) | 0.45 | 0.32 | +0.24 ± 0.07 | 0.57 | +12 % ± 7 % |
| water finger size | 0.63 | 0.35 | +0.34 ± 0.07 | 0.55 | +16 % ± 6 % |
| linked to interface | 0.32 | 0.23 | +0.22 ± 0.08 | 0.55 | +10 % ± 4 % |

Logistic: PO4 48 % ± 15 %, n_w 12 % ± 3 %, PO4 + n_w 48 % ± 15 %, all four 47 % ± 15 %.
Exact vs nearest-xtc frame: r = 0.95 for the PO4 shift, 0.66 for n_w.

**Conclusion:** with 4× the paths of Sec. 8.1 the PO4 shift is a firm result (9σ group
difference, predictive of success within the other starts) and accounts for about half of
Δq at k = 12; water features add nothing beyond it. The remaining half is not explained by
any feature at a single frame. Next step: record the PO4 shift per frame in order.txt
(the rewritten OP.py of CG_P2P5_StapleTIS already does).

Caveat: `fig_k12_hydration_profile` needs order.txt of all paths; rerun from load/ only it
used the paths still there (kept as `fig_k12_hydration_profile_loadonly_1103.*`), the
original 203 k-path figure is unchanged. A full rerun needs an h5 fallback in `read_order`.
