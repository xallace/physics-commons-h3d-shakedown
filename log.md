# Work Log — 3D Circular Hertzian Rolling–Sliding Shakedown (`H3D-SD`)

## 1. Literature Audit & Problem Provenance

Checked `OpenRSI-Foundation/physics-commons` (`data/commons_founding.json`: 1,953 problems; `data/commons.json`: 105 problems; GitHub issues #1–#605 as of 2026-12-11). Only two fatigue/durability entries exist: `PC-506` (fatigue crack initiation under variable-amplitude loading) and `PC-90017` (`FCG-OLUL-3`, variable-amplitude fatigue crack growth). No 3D contact shakedown problem is listed or proposed.

Primary sources verified directly (full-text OA copies or local library books inspected):

- **Huber, M. T. (1904).** *Zur Theorie der Berührung fester elastischer Körper*, Ann. Phys. 319(6), 153–163. DOI: `10.1002/andp.19043190611`. (Verified against Popov, Heß & Willert 2019, Ch. 2.5.3, noting Popov normalizes by mean pressure $p_m = \frac{2}{3} p_0$.)
- **Melan, E. (1938).** *Zur Plastizität des räumlichen Kontinuums*, Ingenieur-Archiv 9(2), 116–126. (Static lower-bound shakedown theorem.)
- **Koiter, W. T. (1960).** *General theorems for elastic-plastic solids*, in *Progress in Solid Mechanics*, Vol. 1, pp. 167–221. (Kinematic upper-bound shakedown theorem.)
- **Johnson, K. L. (1962).** *A shakedown limit in rolling contact*, Proc. 4th U.S. Nat. Congr. Appl. Mech., Berkeley, pp. 971–975. (Exact 2D line-contact pure-rolling limit $p_0^{\mathrm{SD}}/k = 4.00$.)
- **Hamilton, G. M. & Goodman, L. E. (1966).** *The stress field created by a circular sliding contact*, J. Appl. Mech. 33(2), 371–376. DOI: `10.1115/1.3625051`.
- **Hamilton, G. M. (1983).** *Explicit equations for the stresses beneath a sliding spherical contact*, Proc. IMechE Part C 197(1), 53–59. DOI: `10.1243/pime_proc_1983_197_076_02`.
- **Hills, D. A. & Sackfield, A. (1984).** *Yield and shakedown states in the contact of generally curved bodies*, J. Strain Analysis 19(1), 9–14. DOI: `10.1243/03093247v191009`.
- **Ponter, A. R. S., Hearle, A. D. & Johnson, K. L. (1985).** *Application of the kinematical shakedown theorem to rolling and sliding point contacts*, J. Mech. Phys. Solids 33(4), 339–362. DOI: `10.1016/0022-5096(85)90033-x`.
- **Johnson, K. L. (1985).** *Contact Mechanics*, Cambridge University Press, ISBN 0-521-34796-3.
- **Ponter, A. R. S., Chen, H. F., Ciavarella, M. & Specchia, G. (2006).** *Shakedown analyses for rolling and sliding contact problems*, Int. J. Solids Struct. 43(14–15), 4201–4219. DOI: `10.1016/j.ijsolstr.2005.05.046`.
- **Krabbenhøft, K., Lyamin, A. V. & Sloan, S. W. (2007).** *Shakedown of a cohesive-frictional half-space subjected to rolling and sliding contact*, Int. J. Solids Struct. 44(11–12), 3998–4008. DOI: `10.1016/j.ijsolstr.2006.11.001`.
- **Yu, H. S. & Wang, J. (2012).** *Three-dimensional shakedown solutions for cohesive-frictional materials under moving surface loads*, Int. J. Solids Struct. 49(26), 3797–3807. DOI: `10.1016/j.ijsolstr.2012.08.011`.
- **Liu, S. (2016).** *Application of shakedown theory in the structural design of bituminous pavements*, PhD Thesis, University of Nottingham (Nottingham ePrints OA).
- **Liu, S., Wang, J., Yu, H. S. & Wanatowski, D. (2017).** *Numerical shakedown and non-shakedown responses of a Tresca half-space to a three-dimensional moving load*, Proc. 19th ICSMGE, Seoul, pp. 1385–1388 (White Rose OA).
- **Zhuang, Y. & Wang, K. (2017).** *Shakedown solutions for pavement structures with von Mises criterion subjected to Hertz loads*, Road Materials and Pavement Design 19(4), 941–958. DOI: `10.1080/14680629.2017.1301265`.
- **Popov, V. L., Heß, M. & Willert, E. (2019).** *Handbook of Contact Mechanics*, Springer (Ch. 2.5.3, Ch. 4.6).
- **Forsbach, F. (2020).** *Stress tensor and gradient of hydrostatic pressure in the half-space beneath axisymmetric bodies in normal and tangential contact*, Front. Mech. Eng. 6:39. DOI: `10.3389/fmech.2020.00039`.

## 2. Pole-Free Closed-Form Elastic Stress Verification

Derived the exact three harmonic Cerruti potentials $\phi_k = \operatorname{Im}(P_k)$ ($k = 0, 1, 2$) in inward half-space coordinates ($z \ge 0$, $z_1 = z + i$, $R = M + i N = \sqrt{z_1^2 + r^2}$, $D = R + z_1$, $|D| \ge 1$ everywhere in $z \ge 0$, zero branch cuts):

- Verified $\phi_0, \phi_1, \phi_2$ against direct 2D Gauss–Legendre disk integrals to `< 1.2e-16`.
- Discovered that naive differentiation with respect to $s = r^2$ produces removable $1/R^3$ and $1/R^5$ poles that suffer catastrophic cancellation right on the contact rim $(r = 1, z \to 0^+)$.
- Eliminated all removable poles identically via exact Gaussian-rational polynomial division (substituting $s = R^2 - z_1^2$ and $\partial_s = \frac{1}{2R}\partial_R$):
  - $P_{0,s}, P_{1,ss}, P_{2,ss}, P_{2,sss}$ have **zero** $1/R$ factor anywhere in $z \ge 0$.
  - The only two $1/R$ factors ($P_{0,ss}$ and $P_{1,sss}$) appear strictly multiplied by $z$, where $|z/R| = MN/\sqrt{M^2 + N^2} \le \min(M, N) \to 0$ continuously at the contact rim $(r = 1, z = 0)$.
- For Huber (1904) normal stress, eliminated $1/r^2$ cancellation via the exact identity $(1 - N^2)/r^2 \equiv 1/(M^2 + 1)$ and cancellation-free branching on $\operatorname{sgn}(A)$ for $(M, N)$.
- Independent verification in `tests/test_check.py`:
  - Matches 2D Gauss–Legendre Boussinesq & Cerruti quadrature at 5 interior points (`r = 0`, `y = 0`, `x = 0`, off-axis, exterior) to `< 1e-13` (typically `8.6e-16` to `2.1e-15`).
  - Matches exact Hamilton (1983) surface stresses at $z = 0$ including the trailing edge $(-1, 0, 0)$ and rim $(0.6, 0.8, 0.0)$ to `2.8e-17`.
  - Satisfies 3D equilibrium $\nabla \cdot \boldsymbol{\sigma}^{\mathrm{el}} = \mathbf{0}$ to `< 1.3e-10` via central finite differences ($h = 10^{-6}$).

## 3. Regime Survey Across Friction Coefficient $\mu$

Initial exploration across $\mu \in [0.00, 0.50]$ ($\nu = 0.3$, von Mises) revealed three distinct regimes for the single-point alternating-plasticity upper bounds and smooth finite-mode Melan baselines:

1. **Low friction ($\mu \in [0.00, 0.10]$):** At $\mu = 0.00$, a smooth 2-potential Melan field reaches `lambda_pinned = 4.675258`, within `0.002%` of the rigorous subsurface alternating-plasticity upper bound `4.675355`, serving as a zero-bias control for the elastic engine and checker.
2. **High friction ($\mu \ge 0.25$):** Surface alternating plasticity under exact traction-free boundary conditions ($\rho_{zz} = \rho_{xz} = \rho_{yz} = 0$ on $z = 0$) dominates and lies strictly below the classic $1/\mu$ line for $\mu \in [0.25, 0.45]$ (e.g., `3.87922` vs `4.00000` at $\mu = 0.25$; `3.28270` vs `3.33333` at $\mu = 0.30$; converging to `2.00000 = 1/\mu` at $\mu = 0.50$).
3. **3D rolling–sliding transition regime ($\mu \in [0.18, 0.22]$):** The sharpest single-point alternating-plasticity upper bound transitions from subsurface ($z = 0.32$ at $\mu = 0.20$) to surface ($z = 0$ at $\mu = 0.22$). In the baseline ablations, adding the third shear-stream potential $\Psi$ ($\rho_{xy} = \partial_z\Psi$, $\rho_{xz} = -\partial_y\Psi$) yields a large jump in pinned benchmark score (`3.683055 -> 4.282098` at $\mu = 0.20$; `3.603878 -> 4.149060` at $\mu = 0.22$), leaving a benchmark difference of `6.61%` at $\mu = 0.20$ and `4.45%` at $\mu = 0.22$ below the rigorous single-point alternating-plasticity upper bounds. Whether the continuum static supremum $\lambda_{\mathrm{SD}}(\mu)$ over $\mathcal{A}$ approaches these upper bounds or lies strictly below them remains open.

## 4. Checker Hardening & Failed Approaches Logged

- **Bug caught in exploratory Koiter grid solver:** A preliminary cell-centered 2×2 finite-difference Koiter forward-ratcheting test gave `4.56314` at $\mu = 0.20$, but on grid refinement (`ny = 57, nz = 39`) jumped to `8.12`, revealing susceptibility to bilinear checkerboard modes and L-BFGS scaling sensitivity. That uncertified FD number was **discarded** and replaced by **100% rigorous single-point Jensen-dual alternating-plasticity upper bounds** (`search/upper_bounds.py`) certified by sparse explicit contact positions $(x_j, w_j)$ with zero spatial discretization error.
- **Overfitting caught in shifted-Gaussian tests:** Narrow shifted Gaussians ($\beta_2 = 18$) placed between sparse collocation nodes produced `opt = 4.18` vs `chk = 1.90` on a finer grid. This directly motivated `check.py`'s 4-stage architecture (dense grid + staggered midpoints + 361-angle rim scan + deterministic Nelder–Mead local continuous maximization + far-field tail), verified by `test_06_adversarial_between_grid_spike_caught`.

## 5. Final Verified Benchmark Results

All certificates verified end-to-end by `python3 -I check.py`, `compare.py`, `search/verify_upper_bounds_exact.py`, and `python3 -I tests/test_check.py` (`9/9 PASS`; `check.py --selftest`: `PASS`):

- **Control (`H3D-SD-mu000`, $\mu = 0.00$):**
  - Elastic limit: `2.793445` (matches Huber 1904 to 6 digits).
  - 2-potential Melan (`baseline/control_mu000.json`, 162 modes): **`4.675258`** (`s1 = 4.675323`, `s3 = 4.675259`, worst `refined_3d@(-0.845794, 0.0, 0.350843)`).
  - Rigorous orthogonal-shear upper bound: **`4.675355`** (benchmark difference `0.0021%` below UB, confirming zero systematic bias).
- **Instance 1 (`H3D-SD-mu020`, $\mu = 0.20, \nu = 0.30$):**
  - Elastic ($\boldsymbol{\rho} = \mathbf{0}$): `2.716243` (`refined_3d@(0.219226, 0.0, 0.457126)`).
  - 1D ($\rho_{xx}$ only, 81 modes): `2.952827` (`refined_3d@(0.490883, 0.0, 0.419197)`).
  - 2-potential ($\rho_{xx} + \Phi$, $\rho_{xz} = 0$, 162 modes): `3.683055` (`refined_3d@(0.84387, 0.0, 0.298031)`).
  - 3-potential Record (`record/record_mu020.json`, 243 modes, SHA-256 `d121b81fff0d4593c75b91cb1e8f3662e75f22fc2baafa5679f5e7464b31bb39`): **`4.282098`** (`s1 = 4.284830`, `s2 = 4.285472`, `s3 = 4.282099`, `stage4_farfield_sqrt_J2 = 0.004047`, `surface_bc_residual = 0.0`, worst `refined_3d@(0.806884, 0.597838, 0.062771)`).
  - Record cutoff (`+0.1%`, `ROUND_CEILING`): **`4.286381`**.
  - Rigorous Jensen-dual upper bound: **`4.585109`** (7-point subsurface witness at $y = 0, z = 0.32$; surface witness `4.709389` at $y = 0, z = 0$; classical $1/\mu = 5.000000$). Benchmark difference (`lambda_pinned` vs. UB): **`6.61%`** below UB.
- **Instance 2 (`H3D-SD-mu022`, $\mu = 0.22, \nu = 0.30$):**
  - Elastic ($\boldsymbol{\rho} = \mathbf{0}$): `2.700552` (`refined_3d@(0.239916, 0.0, 0.452223)`).
  - 1D ($\rho_{xx}$ only, 81 modes): `2.914041` (`refined_3d@(0.506839, 0.0, 0.411717)`).
  - 2-potential ($\rho_{xx} + \Phi$, $\rho_{xz} = 0$, 162 modes): `3.603878` (`refined_3d@(0.843027, 0.0, 0.293847)`).
  - 3-potential Record (`record/record_mu022.json`, 243 modes, SHA-256 `4ab0e4d46b5853a062fe58a596685edfe8c3f7c771c9696d6c19e75aaf072a84`): **`4.149060`** (`s1 = 4.149494`, `s2 = 4.150627`, `s3 = 4.149060`, `stage4_farfield_sqrt_J2 = 0.004075`, `surface_bc_residual = 0.0`, worst `refined_3d@(-0.422781, 0.614628, 0.071467)`).
  - Record cutoff (`+0.1%`, `ROUND_CEILING`): **`4.153210`**.
  - Rigorous Jensen-dual upper bound: **`4.342457`** (4-point surface witness at $y = 0, z = 0$ with exact traction-free BCs; subsurface witness `4.563501` at $y = 0, z = 0.31$; classical $1/\mu = 4.545455$). Benchmark difference (`lambda_pinned` vs. UB): **`4.45%`** below UB.
- **Stage-3 vectorization & witness-precision fix:** Vectorizing `_eval_residual_scalar6` over mode arrays reduced single-submission runtime to `~2–4 s` under idle load while preserving bit-identical `lambda_pinned`. Storing full `float64` coordinates in `record/upper_bounds_summary.json` eliminated a `1.1e-3` rim-rounding shift at $\mu = 0.10$, verified by `search/verify_upper_bounds_exact.py` across all 10 friction coefficients.

## 6. Revision 1 Documentation & Mathematical Precision Updates

Following Physics Commons intake review (`#609`, `revision-1`), updated the problem statement, `README.md`, `log.md`, and module docstrings (`check.py`, `search/upper_bounds.py`) without altering any executable verification logic, certificates, or pinned scores:

1. **Exact admissible residual-stress class $\mathcal{A}$:** Formally defined $\mathcal{A} = \{\boldsymbol{\rho} \in L^2(\Sigma; \mathbb{R}^{3\times 3}_{\mathrm{sym}}) : \iint_\Sigma (\rho_{iy}\partial_y v_i + \rho_{iz}\partial_z v_i)\,dy\,dz = 0\;\forall \mathbf{v} \in C_c^\infty(\overline{\Sigma}; \mathbb{R}^3)\}$ on $\Sigma = \mathbb{R}_y \times (0, \infty)_z$, specifying regularity ($\boldsymbol{\rho} \in H(\operatorname{div}_{y,z}; \Sigma)$ with weak traction-free trace on $z=0$), finite elastic strain energy per unit track length ($\mathcal{E}_\perp(\boldsymbol{\rho}) < \infty \iff \boldsymbol{\rho} \in L^2(\Sigma)$), and mean-square transverse decay. Clarified the bounded-body / periodic-track motivation from Melan (1938) and removed any unproven equivalence claim for evolutionary physical shakedown on the unbounded half-space, defining $\lambda_{\mathrm{SD}}(\mu)$ directly as the static continuum supremum over $\mathcal{A}$. Documented the thin-strip averaging proof showing that the surface Jensen-dual upper bounds hold rigorously over all of $\mathcal{A}$.
2. **Benchmark comparisons vs. continuum gap:** Removed the unsubstantiated continuum-gap and rim-mechanism claims, presenting `6.61%`, `4.45%`, and `0.002%` strictly as benchmark comparisons $(1 - \lambda_{\mathrm{pinned}}/\lambda_{\mathrm{UB}})\times 100\%$ between the finite-mode pinned numerical scores and the rigorous single-point alternating-plasticity upper bounds.
