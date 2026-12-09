# Reweighted path ensemble (RPE) for StapleTIS / iSTAR

This page explains how `inftools` turns the paths of an infretis StapleTIS (iSTAR) simulation into
weighted trajectory data, the StapleTIS counterpart of the RETIS path weights and of the RPE of
Rogal et al., JCP **133**, 174109 (2010). From these weights it computes:

* the continuous crossing probability $P_A(\lambda)$ between any two values of λ, not only at the interfaces;
* the density, free energy and committor of trajectories that last left A, along any column of `order.txt`;
* error bars on all of these, from block analysis of running estimates;
* the B side, made by mirroring the simulation:
  * $P_B(\lambda\,|\,\lambda_{N-2})$;
  * the equilibrium free energy and committor;
  * the mean transition path times;
  * a time-reversal check.

| what | where |
|---|---|
| implementation | [`inftools/istar/rpe.py`](../inftools/istar/rpe.py) (numpy only; h5py for archives) |
| one-off analysis | `inft staple_rpe [-side A\|B\|both]` ([`inftools/analysis/staple_rpe.py`](../inftools/analysis/staple_rpe.py)) |
| running estimates + error bars | `inft error_analysis_staple --wham` ([`inftools/analysis/rec_error_staple.py`](../inftools/analysis/rec_error_staple.py)) |
| tests | [`test/test_staple/test_rpe.py`](../test/test_staple/test_rpe.py) |
| figures on this page | [`docs/figures/make_rpe_figures.py`](figures/make_rpe_figures.py) |

---

## 1. Quick start

```bash
# archive the order parameters of the paths in load/ (run it before old paths are removed from load/)
inft store_txt -order -load load -name archive          # -> archive.h5

# weights, P_A(lambda), density / free energy / committor along order.txt column 1
inft staple_rpe -toml infretis.toml -data infretis_data.txt -h5 archive.h5 -plot rpe.png

# B side (-side B), or both sides plus the equilibrium F and committor in any column(s) (-side both)
inft staple_rpe -h5 archive.h5 -side both -col 1 -col2 3 -plot rpe_eq.png

# first-passage-time distribution (mean, std, CV) and hop durations
inft staple_rpe -h5 archive.h5 -side both -plotfpt rpe_fpt.png

# the same with error bars, including the B side and the equilibrium profiles
inft error_analysis_staple <simdir> --wham -i 50        # archive.h5 is used when it exists
```

```python
import numpy as np
from inftools.istar.reading import calculate_infretis_weights, OrderSource
from inftools.istar.rpe import staple_rpe, equilibrium_profile, equilibrium_histogram

wr = calculate_infretis_weights("infretis_data.txt", "infretis.toml")
edges = np.linspace(wr["interfaces"][0], wr["interfaces"][-1], 51)
rpe_A = staple_rpe(wr, h5_file="archive.h5", edges=edges)              # A-conditional
rpe_B = staple_rpe(wr, h5_file="archive.h5", edges=edges, side="B")    # B-conditional

rpe_A.pcross, rpe_A.mfpt_frames, rpe_A.tp_frames     # P(lambda_B|lambda_A), MFPT_AB and mean TPT in frames
rpe_A.pcross_curve(lams)                             # continuous P_A(lambda)
rpe_A.profile()                                      # rho, F, committor on `edges` (no re-reading)
with OrderSource(h5_file="archive.h5") as src:       # any CV of the order.txt columns, 1D or 2D
    h = rpe_A.histogram(src, bins=60, cols=(0, 1))
eq = equilibrium_profile(rpe_A, rpe_B)               # rho_eq, F, committor, rho_AB, rho_BA on `edges`
with OrderSource(h5_file="archive.h5") as src:       # the same in any CV(s), frames with lambda <= lambda_{N-2}
    eqh = equilibrium_histogram(rpe_A, rpe_B, src, bins=60, cols=(0, 2))
rpe_A.save_weights("rpe_weights.txt")                # pnr a b s e W F committor per hop
```

---

## 2. Which data is used

| source | used for |
|---|---|
| `infretis.toml` | interfaces $\lambda_0=\lambda_A < \dots < \lambda_{N-1}=\lambda_B$, `lambda_minus_one`, timestep × subcycles (for times) |
| `infretis_data.txt` | per path: number `pnr`, start and end turn labels (`start_intf`, `end_intf`), `ptype`, and per ensemble the counts `path_f` and weights `path_w` |
| `archive.h5` (`inft store_txt -order`) or `load/<pnr>/order.txt` | the order-parameter trajectory of each path: column 1 to find the turns and hops, any columns for histograms |

`calculate_infretis_weights` reads the first two. With `nskip`, the first lines of the data
file are dropped.

**MC weight of a path in an ensemble.** Ensemble `pe` = 0 is [0−]; ensemble `pe = e + 1`
is the window with middle interface $\lambda_e$. A path's weight in each ensemble is
(`weights.path_ensemble_weights`):

$$w_k[n, pe] = \frac{f_{n,pe}}{\min(w_{n,pe}, 1)} \cdot \frac{\sum_n f_{n,pe}}{\sum_n f_{n,pe}/\min(w_{n,pe},1)},$$

so that each ensemble's total is its number of samples. Paths with zero weight in every
ensemble are skipped without reading their trajectory.

---

## 3. From stored paths to hops

**Turns.** A *max-turn* at interface $j$ has its maximum in $[\lambda_j, \lambda_{j+1})$ and is
complete once the trajectory falls back to $\lambda_{j-1}$. A *min-turn* at $j$ has its minimum in
$(\lambda_{j-1}, \lambda_j]$ and is complete once the trajectory returns to $\lambda_{j+1}$.
State A counts as turn 0 and B as turn $N-1$. The first turn of a stored path is found exactly as
infretis' `_turn_from_end` does (`turn_scan`); the following ones by the same rule run forward
(`hop_sequence`).

**Hops.** Cut a long trajectory at its turn extrema. The piece between two consecutive extrema
is a *hop* $a \to b$, from the turn at $a$ to the turn at $b$, covering frames
$[s_\text{ext}, e_\text{ext})$. A stored staple path is exactly one hop plus the overhangs that
complete its two turns, so the hop pieces **tile the trajectory without overlap**. That is what
lets the weights add up to a time density.

The extremum of a turn in A is the last frame of the A visit, and that of a turn in B is the
first frame in B. A hop into A or B ends at its first frame there. The *reach* of a hop is its
maximum (right-going) or minimum (left-going). Only column 1 of `order.txt` is used for this.

![hops](figures/rpe_hops.png)

*Three stored paths of the two-bump test system: the hop (coloured) and the overhangs (grey).
Dots mark the turn extrema where each hop starts.*

**Which hop a path stands for** (`path_hops`):

* Normally, the one hop that matches its label $(a, b)$. If the label is not found in the
  trajectory, the path is counted under "label not in the trajectory" and skipped.
* **[0−] paths** (in A, `start_intf = -1`) contribute their interior frames: $[1, L-2)$ if the
  path ends outside A, else $[1, L-1)$.
* **The excursion A → max in $[\lambda_1,\lambda_2)$ → A** is two hops, $0\to1$ then
  $1\to0$. infretis stores it labelled $0\to1$ in about 92% of cases and $1\to0$ in about 8%;
  the $1\to0$ copies appear in [0+] and [1±] at different rates. Counting the $1\to0$-labelled
  copies as well biases $P(\lambda_1)$ upwards by 4% (2.4σ against the exact value on the
  two-bump system). So on the A side:
  * a path labelled $0\to1$ gives the hop $0\to1$ plus a *companion* hop $1\to0$ (orange above);
  * paths labelled $1\to0$ are skipped and counted under "labelled 1 -> 0".
* **Hops that cannot occur in the A-conditional ensemble get no weight.** These are hops
  starting in B, and right-going hops from a min-turn at $N-2$, which completes only by
  returning to B.

---

## 4. Reweighting: WHAM per hop class

**Classes.** A hop starts in a state $s$ of the iSTAR Markov model:

* [0→] (leaving A, $a=0$);
* a min-turn at $a$, heading right;
* a max-turn at $a$, heading left.

All hops with the same start state form a *class*. The direction is "right" if $b>a$, or
$a=b=0$.

**Windows.** Window $e$ (ensemble $e+1$, middle interface $\lambda_e$) contains a hop if and
only if

$$\min(a,b) \le e \le \max(a,b).$$

This was checked on every stored path of the test runs. Within a right-going class, window $e$ therefore holds
exactly the hops that reach $\lambda_e$ or beyond. Each class is a small TIS problem with nested
"interfaces" $\lambda_a, \lambda_{a+1}, \dots$, and WHAM over its windows (`wham_class`) gives
the **class-conditional hop distribution** $W_s(X)$ (summing to 1 over the class). Let
$c_e(X) = w_k[\text{path}(X), e+1]$ be the MC weight of hop $X$ in window $e$, and
$n_e = \sum_X c_e(X)$. WHAM iterates

$$W_s(X) \propto \frac{\sum_e c_e(X)}{\sum_{e \ni X} n_e / P_s(\lambda_e)}, \qquad P_s(\lambda_e) = \sum_{X \in e} W_s(X),$$

to self-consistency, in log space with tolerance $10^{-12}$. The class crossing function
$P_s(\lambda) = \sum_{r(X) \ge \lambda} W_s(X)$ is binless: it is defined at every λ, not only at
the interfaces.

![wham](figures/rpe_wham.png)

*Class [0→] of the two-bump run. Left: each window only sees hops that reach its own middle
interface. Right: scaled by the WHAM $P_s(\lambda_e)$, all windows fall onto one curve.*

The companion $1\to0$ hops get $W = W_\text{parent} / \sum W_\text{parents}$ over the $0\to1$
hops. The [0−] paths get $W_0 = w_k[\cdot,0] / \sum w_k[\cdot,0]$.

---

## 5. Markov model, visits and the RPE weight

**Transition probabilities.** $p[a][b] = \sum_{X \in s,\, b(X)=b} W_s(X)$. The Markov model has
$2N-1$ states, the same layout as tistools' `construct_M_istar`:

| state | index |
|---|---|
| [0−] | 0 |
| [0→] | 1 |
| min-turn $i$ heading right | $1+i$ |
| max-turn $i$ heading left | $N-1+i$ |
| B | $2N-2$ |

[0−] always goes to [0→]. A turn state with no samples is sent on as in tistools: to B if it is
heading right, to A if heading left.

**Visits per A→B event.** Make B absorbing and start in [0−]. The fundamental matrix gives
$\nu_s$, the expected number of visits to state $s$ per A→B event (`visits_per_cycle`). Note
that $\nu_{[0\to]} = 1/P_{AB}$.

**RPE weight.**

$$F(X) = \nu_{s(X)}\, W_{s(X)}(X), \qquad F([0^-]\ \text{path}) = \nu_{[0^-]}\, W_0 / \xi,$$

with $\xi$ the `lambda_minus_one` correction (1 without λ₋₁). $F$ is "how many times per A→B
event a hop like $X$ occurs". Every frame of the hop gets that weight. Hence:

* $\sum_X F(X)\,|X| = \text{MFPT}_{AB}$ in frames, including the time in A. This equals
  tistools' MFPT_AB to within 0.1–0.7%; the residual is a one-frame-per-A-visit counting
  convention.
* $\rho_A(x) = \sum_X F(X) \sum_{t \in X} \delta(x - x_t)$ is the time density of trajectories
  that last visited A, in frames per A→B event per unit $x$. $-\ln\rho_A$ is the
  **conditional free energy**.
* $h(X)$, the Markov-model committor of the state the hop ends in, is an unbiased one-sample
  estimate of the committor at each of its frames. The **conditional committor** is
  $\sum F h / \sum F$ per bin. $\sum F h$ per bin is the density on A→B transition paths, and
  $\sum_X F h |X|$ is the mean transition path time.

**Path lengths** (`hop_times`). The RPE is a semi-Markov MSM whose step durations are the hop
lengths:

$$\text{MFPT}_{AB} = \sum_s \nu_s \tau_s, \qquad \tau_s = \sum_{X \in s} W_s(X)\,|X|.$$

Nothing is cut away. Each stored path is read in full, and its overhangs are used to find where
its turns complete, i.e. to label the hop $a\to b$. The overhang *frames* are not counted for
this path because they belong to the neighbouring hops, which are sampled as other paths and get
their own weights. tistools instead counts whole paths (`tau1`, `taum`, `tau2`) and has to
balance `tau1`/`tau2` because neighbouring overhangs overlap; hops overlap nowhere.

Within one transition cell $(a,b)$, every window holds the same hops: membership depends on
$(a,b)$ only, and so does the WHAM denominator. The per-cell mean hop length is therefore the
plain MC-weighted mean, identical to machine precision on the two-bump run. WHAM changes the
weights *between* cells ($p$, $\nu$), not within them. Beyond the means, the hop lengths
(`hop_times()["lengths"]`, weights `F`) give the whole distribution, e.g. of first-passage
times.

**First-passage-time distribution** (`fpt`). Walking the turn model hop by hop, with each step
drawing a whole hop of the current state with weight $W_s$ (its duration and destination
together), gives the distribution of A→B first-passage times. The first two moments are exact
from

$$m_1(s) = \sum_X W_s(X)\,[\,|X| + m_1(n_X)\,], \qquad m_2(s) = \sum_X W_s(X)\,[\,|X|^2 + 2|X|\,m_1(n_X) + m_2(n_X)\,],$$

with $n_X$ the state the hop ends in; $m_1([0^-]) = $ MFPT$_{AB}$. `fpt(n_samples=...)` also
returns samples of the full distribution. Only the memory loss at turns is assumed. The
coefficient of variation (std/mean) tests whether the kinetics are single-exponential
(CV = 1). Against 20 000 brute-force MD first passages of the same dynamics:

![first-passage times](figures/rpe_fpt.png)

| | MFPT RPE (runs) | MFPT MD | CV RPE | CV MD |
|---|---|---|---|---|
| two bumps | 6690 ± 148 (6) | 6494 ± 44 | 0.950 ± 0.002 | 0.948 |
| flat | 3185 ± 50 (12) | 3154 ± 19 | 0.849 ± 0.002 | 0.850 |
| Langevin flat | 7339 ± 160 (6) | 7095 ± 42 | 0.837 ± 0.002 | 0.836 |

The shape of the distribution is reproduced to the third digit of the CV, including the
missing short-time tail that makes it non-exponential: an A→B passage needs at least the
transit time. The MFPTs agree to within 0.6–1.5σ; on two bumps the +3% is the same low
$P_{AB}$ seen in the tistools MSM. The right-hand panels show the WHAM-weighted hop durations
of three classes against the hops cut from free MD.

**Very small crossing probabilities.** All solves on the chain (committor, visits, truncated
chains, first-passage moments) use `absorbing_solve`. This is Gaussian elimination in the
Grassmann–Taksar–Heyman form: every pivot $1-Q_{kk}$ is formed as the sum of the outflows of
state $k$, so nothing is ever subtracted and the result keeps full *relative* accuracy at any
magnitude. A plain `solve` has a condition number of about $1/P_{AB}$. Once $P_{AB}$ drops
below ~1e−13 it returns round-off: values floating around 1e−16, exact zeros from tistools'
`global_pcross_msm_star`, and negative MFPTs. RETIS never meets this, because its
$P_A(\lambda)$ is a product of positive local crossing probabilities. For an MSM with turns
that product becomes a linear system, and the GTH elimination is its subtraction-free
equivalent. For a nearest-neighbour chain it reduces to the product formula. `inftools.istar.msm`
uses the same solver for P_cross, and reports MFPT_AB = 1/Rate, which holds exactly in the
model. It used to come from a second solve with the same conditioning problem.

**Continuous crossing probability** (`pcross_curve`). For each λ, build the Markov model
truncated at λ: a right-going hop with reach ≥ λ goes to an absorbing "λ reached" state, and all
other hops move on as before. $P_A(\lambda)$ is the absorption probability from [0→]. At the
interfaces it agrees with the tistools MSM to within 0.4%, and at $\lambda_B$ it is $P_{AB}$
exactly.

**Assumptions.** These are those of the iSTAR MSM (memory loss at turns), plus: each window
samples each class in proportion to the equilibrium path measure.

---

## 6. B side and equilibrium properties

### 6.1 Mirroring

The B-conditional RPE (trajectories that last left B) is the same construction run on the
mirrored simulation (`mirror_weight_results`, `side="B"`):

* $\lambda \to -\lambda$ and interface $i \to N-1-i$;
* the order parameter is negated when the hops are found;
* frames, bin edges and profiles stay in the original λ;
* committors are reported as the committor *to B* everywhere.

The interior turn classes are the same in both directions, because of the memory loss at turns.
The B side adds the class "leaving B" and absorbs at A.

The window bookkeeping changes. The mirrored windows have middle interfaces $1,\dots,N-1$, not
$0,\dots,N-2$: ensemble `pe` has middle interface $N-$`pe` after mirroring. A regression test
checks that no MC weight falls outside a hop's windows.

### 6.2 What has no mirror image

| A side has | B side lacks | consequence |
|---|---|---|
| [0−]: inside A | nothing samples inside B | no time in B: no $k_{BA}$, no equilibrium constant $K$, no B population, no profile inside B |
| [0+]: every exit from A, including those that return before $\lambda_1$ | the last window only holds B paths that cross $\lambda_{N-2}$ | the B side is **conditional on reaching $\lambda_{N-2}$**: it gives $P_B(\lambda\,\vert\,\lambda_{N-2})$, and the B-conditional density is incomplete above $\lambda_{N-2}$ |

A [B−] ensemble in infretis would remove the first restriction, and the analysis side would be a
few lines.

### 6.3 The excursion labels differ on the B side

infretis stores the excursion B → min in $(\lambda_{N-3},\lambda_{N-2}]$ → B labelled
$(N-1)\to(N-2)$ or $(N-2)\to(N-1)$ about **50/50**: it is the same excursion stored in either
time direction, only in the last ensemble. So on the B side both labels are used
(`excursions="both"`, the default for `side="B"`). The A-side rule, which drops the reversed
label, makes $P_B$ 20–40% too high (4–22σ) on all three test systems.

### 6.4 Equilibrium from the two sides

In a long equilibrium trajectory, A→B and B→A events **alternate one to one**, and both RPEs
are normalised per event. So the equilibrium time density is simply their sum, with no flux or
dwell time needed (`equilibrium_profile`):

$$\rho_\text{eq}(x) \propto \rho_A(x) + \rho_B(x), \qquad q_\text{eq}(x) = \frac{\sum_{A} F q + \sum_{B} F q}{\sum_A F + \sum_B F}.$$

This holds wherever both sides are complete, i.e. below $\lambda_{N-2}$; bins reaching above
$\lambda_{N-2}$ are NaN. In other CVs (`equilibrium_histogram`, `inft staple_rpe -side both`), the
missing short B excursions can lie anywhere, so only frames with $\lambda \le \lambda_{N-2}$ are
used: the result is the equilibrium distribution of that region.

### 6.4b `inft staple_rpe -side`

| `-side` | weights file | `-outP` | `-outH` columns |
|---|---|---|---|
| `A` (default) | `rpe_weights.txt` | λ, $P_A$ | x, $\rho_A$, $F_A$, committor, $\rho_{AB}$ |
| `B` | `rpe_weights.txt` | λ, $P_B(\lambda\vert\lambda_{N-2})$ | x, $\rho_B$, $F_B$, committor, $\rho_{BA}$ |
| `both` | `rpe_weights_A.txt`, `rpe_weights_B.txt` | λ, $P_A$, $P_B$ | x, $\rho_\text{eq}$, $F_\text{eq}$, $q_\text{eq}$, $\rho_A$, $\rho_B$, $\rho_{AB}$, $\rho_{BA}$ ($\lambda \le \lambda_{N-2}$) |

The weights files always use the original interface numbering (`a`, `b`: 0 = A, N−1 = B), with
`F` per transition event of that side. The committor is NaN for hops that cannot occur on that
side, e.g. hops leaving A on the B side.

**Time-reversal check.** For time-reversible dynamics, the A→B transition-path density
$\rho_{AB} = \sum_A F h$ must equal the B→A one, $\rho_{BA} = \sum_B F h$, bin by bin. The mean
transition path times must agree too. Both are complete everywhere, because every B→A
transition path passes $\lambda_{N-2}$. A mismatch flags non-convergence or memory at turns;
RETIS has no such check within one simulation.

### 6.5 Validation

All three 1D test systems are mirror-symmetric (x → A+B−x, including the walls), so the
references are:

* exact $P_A(\lambda)$, giving $P_B(\lambda|\lambda_{N-2}) = P_A(A+B-\lambda)/P_A(A+B-\lambda_{N-2})$;
* $\rho_\text{eq} \propto e^{-\beta V}$, for the Langevin system too;
* the exact committors from `optimalrcs`.

![validation](figures/rpe_validation.png)

| | two bumps (6 runs) | flat (12) | Langevin flat (6) |
|---|---|---|---|
| $P_B(\lambda_i\vert\lambda_{N-2})$ vs exact | −1 to −5% (\|z\| ≤ 1.7) | +0.5 to +3.4% (\|z\| ≤ 1.4) | +1 to +4% (\|z\| ≤ 2.1)¹ |
| $F_\text{eq}$ vs $\beta V$ | max 0.044 kT, rms z 1.08 | 0.036 kT, 1.24 | 0.039 kT, 1.04 |
| $\ln(\rho_{AB}/\rho_{BA})$ | rms z 0.99 | 1.16 | 0.75 |
| TPT$_{AB}$ − TPT$_{BA}$ | −0.7σ | −0.7σ | −1.4σ |
| $q_\text{eq}$ vs exact | max \|Δq\| 0.008 | 0.008 | – |

¹ No exact P for Langevin: the reference is built from the A-side estimate by symmetry.

On the A side (earlier validation), $P_A$ at the interfaces matches exact on flat to within 1σ.
On two bumps it is 4–6% low beyond $\lambda_2$ (−1.3 to −2.7σ over 6 runs); the tistools MSM
gives the same numbers, so that offset is not from the reweighting. The conditional density
$\rho_A$ matches $e^{-\beta V}(1-q)$ to within about 4% (max z 1.9 on two bumps, 2.8 on flat).

The equilibrium committor is **not** more precise than the A-conditional one: the per-run
scatter is 0.020 vs 0.019 on two bumps and 0.015 vs 0.014 on flat. Its value is as a consistency
check, and near B.

---

## 7. Error bars: `inft error_analysis_staple --wham`

The trajectories are read once (`extract_hops`), and the hops and their per-bin frame counts are
cached in `<outdir>/rpe_hops.npz` and `rpe_hops_B.npz`. On a rerun only new paths are read;
`--recompute-taus` clears the caches. Every `--interval` paths, `solve_rpe` then redoes the
WHAM, the Markov model and the profiles on the first $n$ paths. That step is cheap (~0.05 s for
24k paths) and warm-started from the previous estimate. The MC weights are renormalised over
each prefix, and recursive block analysis of the running estimates gives the relative errors
(plateau of the error against block length).

| option | default | |
|---|---|---|
| `--wham` | off | RPE running estimates + block errors |
| `--wham-b / --no-wham-b` | on | B side, equilibrium profiles, time-reversal check |
| `--wham-npts` | 50 | λ points for the continuous $P_A(\lambda)$, $P_B(\lambda)$ |
| `--wham-bins` | 50 | bins between $\lambda_A$ and $\lambda_B$ for the profiles |
| `--h5` / `--load-dir` | `archive.h5` if present | where the order parameters come from |

**Report.** A table of $P_A$ (WHAM ± error, against the MSM) and $P_B(\cdot|\lambda_{N-2})$ at
every interface, followed by:

* $P_{AB}$, MFPT$_{AB}$, rate and flux;
* $P(\lambda_A|\lambda_{N-2}$, from B$)$, TPT$_{AB}$, TPT$_{BA}$ and their difference in σ;
* the largest errors of the A-conditional and equilibrium free energy and committor;
* the time-reversal $\chi^2$ per bin.

**Files** (in `--outdir`):

| file | content |
|---|---|
| `wham_pcurve_<i>.txt` | λ, $P_A$, rel. and abs. error, $P_B$, rel. and abs. error |
| `wham_profile_<i>.txt` | λ, $F_A$, $\sigma_F$, committor, $\sigma_q$ (A-conditional) |
| `wham_equilibrium_<i>.txt` | λ, $F_\text{eq}$, $\sigma_F$, $q_\text{eq}$, $\sigma_q$, $\rho_{AB}/\rho_{BA}$, its error, z |
| `wham_profiles_<i>.png` | the figure below |
| `wham_*_runav.txt`, `wham_*_block_errors_<i>.*` | running estimates and error against block length |

The error of a free energy is the relative error of the density, in kT. The figure is one 24k-path
run of the two-bump system:

![error analysis](figures/rpe_error_analysis_example.png)

**Checking the error bars.** The block errors were compared with the scatter between independent
runs (ratio 1 = right):

| | $P_A$ (interfaces) | $P_A(\lambda)$ | $\sigma_F$ | $\sigma_q$ |
|---|---|---|---|---|
| flat (12 runs) | 1.09 | 1.08 | 1.00 | 1.17 |
| two bumps (6 runs) | 1.03 | 1.05 | 1.06 | 0.84 |

**Reading the time-reversal χ².** On a single run the χ² per bin scatters widely, because
neighbouring bins are strongly correlated: 0.65–2.4 over six two-bump runs, mean 1.25. Only an
excess that persists across runs, or over a whole region, is a signal.

---

## 8. Caveats

* The **A-side 1→0 rule** and the **B-side "both" rule** come from how infretis stores the
  excursions next to A and B. If infretis' labelling changes, re-check $P(\lambda_1)$ and
  $P_B(\lambda_{N-3}|\lambda_{N-2})$ against an exact reference.
* `lambda_minus_one` ($\xi$) is implemented but none of the test runs use it.
* The hops are found on column 1 of `order.txt`. Histograms can use any columns (`cols`,
  `cv=`), but the weights are those of the λ-hops.
* `load/` often holds only the paths still in use. Archive the order parameters with
  `inft store_txt -order` while the paths are still there; the error analysis warns if more than
  1% of the paths have no order parameters.
* The B side needs paths that start in B. Early in a run, while no path has reached the far
  state, a side has no cycle: its weights are NaN, and those snapshots are dropped from the
  error analysis.

## 9. Regenerating the figures

```bash
python docs/figures/make_rpe_figures.py <dir with bumps_x8/ flat_x8/ lgv_x8/> --cache /tmp/rpe_cache
```

The runs come from `infretis/examples/staple_interface_optimum` (set `INFRETIS_EXAMPLE`). The
exact committors come from `optimalrcs/examples/figures_by_potential` (set `OPTIMALRCS_EXACT`).
