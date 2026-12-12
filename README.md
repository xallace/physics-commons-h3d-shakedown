# 3D Circular Hertzian Rolling–Sliding Shakedown (`H3D-SD`)

Companion benchmark, deterministic Melan verifier (`check.py`), rigorous Jensen-dual upper bounds, and reference certificates for the OpenRSI Physics Commons open problem:

> **Exact elastic shakedown limit $p_0^{\mathrm{SD}}(\mu)/k$ of a three-dimensional elastic–perfectly plastic von Mises half-space under repeated rolling–sliding circular Hertzian contact**

## 1. Physical Motivation (Rolling Contact Fatigue / Betriebsfestigkeit)

Repeated rolling–sliding contact between steel bodies — rolling-element bearings, gear teeth, and wheel–rail interfaces — routinely operates above the elastic first-yield limit $p_0^e$. For bounded elastic–perfectly plastic bodies, Melan's static shakedown theorem (1938) and Koiter's kinematic theorem (1960) characterize the elastic shakedown load factor $p_0^{\mathrm{SD}}/k$ below which plastic dissipation remains finite and above which alternating plasticity or progressive ratcheting persists, driving rolling contact fatigue (RCF) spalling, head-checking, and rail corrugation.

While the two-dimensional plane-strain line-contact static shakedown limit is known analytically (Johnson 1962: $p_0^{\mathrm{SD}}/k = 4.00$ at $\mu = 0$), the **three-dimensional circular Hertzian point contact** couples all six stress components across the unbounded transverse half-plane $\Sigma = \mathbb{R}_y \times (0, \infty)_z$ through internal equilibrium and traction-free surface boundary conditions. As shown by Ponter, Hearle & Johnson (1985), Ponter, Chen, Ciavarella & Specchia (2006), Krabbenhøft, Lyamin & Sloan (2007), Yu & Wang (2012), and Zhuang & Wang (2017), no exact closed-form or rigorously certified tight continuum solution is known in the **3D rolling–sliding transition regime** ($\mu \in [0.18, 0.23]$), where single-point alternating-plasticity upper bounds switch from subsurface-dominated to surface-dominated.

## 2. Exact Continuum Formulation (Dimensionless)

Set contact radius $a = 1$, peak Hertzian pressure $p_0 = 1$, shear yield strength $k = \sigma_Y / \sqrt{3} = 1$, and Poisson's ratio $\nu = 0.3$ on the elastic–perfectly plastic isotropic von Mises half-space $\Omega = \{(x, y, z) \in \mathbb{R}^3 : z \ge 0\}$ ($z$ pointing inward).

### 2.1 Applied Moving Elastic Stress Field
On the surface $z = 0$ inside the unit contact disk $r = \sqrt{x^2 + y^2} \le 1$, the applied normal pressure and Coulomb sliding traction are
$$p(r) = \sqrt{1 - r^2}, \qquad q_x(r) = \mu\,\sqrt{1 - r^2}, \qquad (r \le 1),$$
with zero traction for $r > 1$ (giving $\sigma_{zz}(x,y,0) = -p(r)$, $\sigma_{xz}(x,y,0) = -q_x(r)$, $\sigma_{yz}(x,y,0) = 0$). The total elastic stress field
$$\boldsymbol{\sigma}^{\mathrm{el}}(x, y, z; \mu, \nu) = \boldsymbol{\sigma}^{N}(x, y, z; \nu) + \mu\,\boldsymbol{\sigma}^{T}(x, y, z; \nu)$$
combines Huber's (1904) normal Hertzian solution and Hamilton & Goodman's (1966) / Hamilton's (1983) sliding tangential solution. In `check.py`, both fields are evaluated in **exact, pole-free closed form** (with all removable $1/r^2$, $1/R^3$, and $1/R^5$ poles cancelled algebraically, verified against direct 2D Boussinesq–Cerruti Gauss quadrature to `< 1e-13` in the interior and to `2.8e-17` on the contact rim $r = 1, z = 0$).

### 2.2 Admissible Residual-Stress Class and Static Continuum Supremum

Let $\Sigma := \mathbb{R}_y \times (0, \infty)_z$ be the transverse half-plane (closure $\overline{\Sigma} = \mathbb{R}_y \times [0, \infty)_z$, free surface $\partial\Sigma = \{z = 0\}$). Define the admissible class of $x$-independent residual stress fields by
$$\mathcal{A} := \left\{\boldsymbol{\rho} \in L^2(\Sigma; \mathbb{R}^{3\times 3}_{\mathrm{sym}}) \;:\; \iint_\Sigma \big(\rho_{iy}\,\partial_y v_i + \rho_{iz}\,\partial_z v_i\big)\,dy\,dz = 0 \;\;\forall\,\mathbf{v} \in C_c^\infty(\overline{\Sigma}; \mathbb{R}^3)\right\}$$
(summed over $i \in \{x, y, z\}$). This single definition specifies:

1. **Regularity, equilibrium, and traction-free surface:** $\boldsymbol{\rho} \in L^2(\Sigma; \mathbb{R}^{3\times 3}_{\mathrm{sym}})$ with weak internal equilibrium $\operatorname{div}_{y,z}\boldsymbol{\rho} = \mathbf{0}$ in $\mathcal{D}'(\Sigma)$ ($\partial_y\rho_{xy}+\partial_z\rho_{xz}=0$, $\partial_y\rho_{yy}+\partial_z\rho_{yz}=0$, $\partial_y\rho_{yz}+\partial_z\rho_{zz}=0$), so $\boldsymbol{\rho} \in H(\operatorname{div}_{y,z}; \Sigma)$. Because test functions $\mathbf{v} \in C_c^\infty(\overline{\Sigma}; \mathbb{R}^3)$ need not vanish on $z = 0$, the identity simultaneously enforces the weak traction-free surface condition $\boldsymbol{\rho}\mathbf{e}_z|_{z=0} = (\rho_{xz}, \rho_{yz}, \rho_{zz})|_{z=0} = \mathbf{0}$ in $H^{-1/2}(\mathbb{R}_y)$.
2. **Finite elastic strain energy per unit track length:** Since the isotropic linear-elastic compliance tensor $\mathbb{C}^{-1}$ ($\nu = 0.3$) is uniformly positive definite, $\boldsymbol{\rho} \in L^2(\Sigma; \mathbb{R}^{3\times 3}_{\mathrm{sym}})$ is equivalent to finite residual elastic strain energy per unit track length:
   $$\mathcal{E}_\perp(\boldsymbol{\rho}) := \frac{1}{2}\iint_\Sigma \boldsymbol{\rho}(y, z) : \mathbb{C}^{-1} : \boldsymbol{\rho}(y, z)\,dy\,dz < \infty.$$
3. **Transverse decay:** Membership in $L^2(\Sigma)$ enforces mean-square transverse decay $\iint_{y^2+z^2 > R^2} |\boldsymbol{\rho}(y, z)|^2\,dy\,dz \to 0$ as $R \to \infty$, excluding nonzero spatially uniform residual stress fields (which carry infinite energy per unit track length).

The exact continuum target of this benchmark is defined directly as the **static continuum Melan supremum**:
$$\lambda_{\mathrm{SD}}(\mu, \nu) := \sup_{\boldsymbol{\rho} \in \mathcal{A}} \left[\operatorname*{ess\,sup}_{(y, z) \in \Sigma} \sup_{x \in \mathbb{R}\cup\{\infty\}} \sqrt{J_2\big(\boldsymbol{\sigma}^{\mathrm{el}}(x, y, z; \mu, \nu) + \boldsymbol{\rho}(y, z)\big)}\right]^{-1},$$
where $J_2(\mathbf{S}) = \frac{1}{6}\big[(S_{xx}-S_{yy})^2 + (S_{yy}-S_{zz})^2 + (S_{zz}-S_{xx})^2\big] + S_{xy}^2 + S_{xz}^2 + S_{yz}^2$, and $x = \infty$ (where $\boldsymbol{\sigma}^{\mathrm{el}} = \mathbf{0}$) matches the $|x| \to \infty$ limit and enforces $\operatorname*{ess\,sup}_{\Sigma} \sqrt{J_2(\boldsymbol{\rho})} \le 1/\lambda$. By $y$-reflection symmetry of $\boldsymbol{\sigma}^{\mathrm{el}}$ and convexity of $\sqrt{J_2}$, restricting $\mathcal{A}$ to $y$-symmetric fields does not change $\lambda_{\mathrm{SD}}(\mu, \nu)$.

**Relation to physical shakedown on the infinite half-space.** Classical Melan (1938) and Koiter (1960) shakedown theorems apply to bounded elastic–perfectly plastic bodies with finite total elastic energy (ensuring finite total plastic dissipation for strict safety factor $m\lambda < \lambda_{\mathrm{SD}}$, $m > 1$, and failure above $\lambda_{\mathrm{SD}}$). On the unbounded half-space under a load translating along $x \in (-\infty, +\infty)$, any nonzero $x$-independent residual field has infinite total 3D energy, so energy and dissipation are measured per unit track length over $\Sigma$. On an $x$-periodic track of period $L > 0$, convexity of $\sqrt{J_2}$ ensures that averaging any $L$-periodic admissible residual field over $x \in [0, L]$ preserves equilibrium, traction-free surface boundary conditions, and the yield criterion without increasing $\mathcal{E}_\perp$; this motivates the $x$-independent static supremum $\lambda_{\mathrm{SD}}(\mu, \nu)$ as the standard continuum formulation in rolling-contact shakedown (Johnson 1962, 1985; Ponter, Hearle & Johnson 1985). No unproven equivalence theorem is claimed between $\lambda_{\mathrm{SD}}(\mu, \nu)$ and evolutionary physical shakedown of the unbounded half-space without bounded-domain or periodic truncation (nor at the exact threshold $\lambda = \lambda_{\mathrm{SD}}$).

**Smooth potential subspace and rigorous upper bounds over $\mathcal{A}$.** Every smooth rapidly decaying $y$-symmetric field in $\mathcal{A}_{\mathrm{smooth}} := \mathcal{A} \cap C^\infty(\overline{\Sigma}; \mathbb{R}^{3\times 3}_{\mathrm{sym}})$ — including every valid JSON certificate accepted by `check.py` — is generated by three scalar potentials:
1. Longitudinal normal stress $\rho_{xx}(y, z)$ (even in $y$, unconstrained by equilibrium);
2. Airy stress function $\Phi(y, z)$ (even in $y$, $\Phi(y,0) = \partial_z \Phi(y,0) = 0$):
   $$\rho_{yy} = \partial_{zz}\Phi, \qquad \rho_{zz} = \partial_{yy}\Phi, \qquad \rho_{yz} = -\partial_{yz}\Phi;$$
3. Shear stream function $\Psi(y, z)$ (odd in $y$, $\Psi(y,0) = 0$):
   $$\rho_{xy} = \partial_z \Psi, \qquad \rho_{xz} = -\partial_y \Psi.$$
Conversely, the single-point Jensen-dual upper bounds in `record/upper_bounds_summary.json` hold rigorously over the **entire** weak class $\mathcal{A}$: for interior witnesses ($z^* > 0$) by local ball averaging and continuity of $\boldsymbol{\sigma}^{\mathrm{el}}$, and for surface witnesses ($z^* = 0$) by averaging against a thin-strip mollifier $\eta_\varepsilon(y-y^*)\chi_\delta(z)$ with $\delta = \varepsilon^4 \to 0$ and testing the weak equilibrium/BC identity with $v(y,z) = \eta_\varepsilon(y-y^*)\int_z^\infty \chi_\delta(s)\,ds \in C_c^\infty(\overline{\Sigma})$, which yields $|(\bar{\boldsymbol{\rho}}_\varepsilon)_{iz}| \le \|\rho_{iy}\|_{L^2(\Sigma)}\|\eta'_\varepsilon\|_{L^2}\delta^{1/2} = O(\varepsilon^{1/2}) \to 0$ for $i \in \{x, y, z\}$.

## 3. Benchmark Instances and Comparisons

Both open instances use $\nu = 0.3$ (steel) and lie in the **3D rolling–sliding transition regime** ($\mu = 0.20, 0.22$) where the sharpest single-point alternating-plasticity upper bound switches from subsurface ($z = 0.32$ at $\mu = 0.20$) to surface ($z = 0$ at $\mu = 0.22$). The table below compares the pinned numerical benchmark scores `lambda_pinned` of our finite-mode Melan certificates against the rigorous single-point Jensen-dual upper bounds:

| Instance | $\mu$ | $\nu$ | Elastic limit $\lambda_e$ | 1D $\rho_{xx}$ baseline | 2-pot $(\rho_{xx},\Phi)$ baseline | 3-pot Record $\lambda_{\mathrm{pinned}}$ | Record cutoff (`+0.1%`) | Rigorous Upper Bound (Jensen dual) | Pinned vs. UB (`%` below UB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`H3D-SD-mu020`** | `0.20` | `0.30` | `2.716243` | `2.952827` | `3.683055` | **`4.282098`** | `4.286381` | `4.585109` *(subsurface $z=0.32$, 7-pt witness)* | `6.61%` |
| **`H3D-SD-mu022`** | `0.22` | `0.30` | `2.700552` | `2.914041` | `3.603878` | **`4.149060`** | `4.153210` | `4.342457` *(surface $z=0$, 4-pt witness)* | `4.45%` |
| `H3D-SD-mu000` *(control)* | `0.00` | `0.30` | `2.793445` | — | **`4.675258`** | — | — | `4.675355` *(ortho shear, $z=0.35$)* | `0.002%` |

> **Benchmark comparison note:** The last column reports $(1 - \lambda_{\mathrm{pinned}} / \lambda_{\mathrm{UB}}) \times 100\%$ as a benchmark comparison between the 243-mode pinned scores (`162` modes for control) and the rigorous single-point alternating-plasticity upper bounds. Because `lambda_pinned` is a pinned numerical score for a restricted smooth ansatz rather than a proved continuum lower bound exhausting $\mathcal{A}$, these percentages do not prove a nonzero continuum gap between $\lambda_{\mathrm{SD}}(\mu)$ and $\lambda_{\mathrm{UB}}$. Determining how much of this benchmark difference can be closed from below (by richer residual stress fields in $\mathcal{A}$), lowered from above (by compatible multi-point / 3D kinematic upper bounds), or both is the open question.

## 4. Certificate Format and Verification (`check.py`)

A submission is a standalone UTF-8 JSON file (`schema_version: "h3d-sd-v1"`) specifying at most 500 analytic modes:
```json
{
  "schema_version": "h3d-sd-v1",
  "instance": "H3D-SD-mu020",
  "modes": [
    {"kind": "rxx", "p": 0, "q": 0, "y0": 0.0, "z0": 0.0, "alpha": 1.0, "beta1": 2.0, "beta2": 0.0, "coeff": -0.25}
  ]
}
```
Each mode evaluates $f_y(y; n, y_0, \alpha) = y^n \cdot \tfrac{1}{2}\big(e^{-\alpha(y-y_0)^2} + e^{-\alpha(y+y_0)^2}\big)$ and $g_z(z; m, z_0, \beta_1, \beta_2) = z^m \exp(-\beta_1 z - \beta_2(z-z_0)^2)$, with $(n, m) = (2p, q)$ for `rxx`, $(2p, q+2)$ for `phi`, and $(2p+1, q+1)$ for `psi`. Equilibrium, traction-free surface boundary conditions, $y$-parity, and exponential far-field decay hold identically for every valid JSON file.

`check.py` (Python 3 stdlib + NumPy only; no external solver required) computes `lambda_pinned` across four deterministic stages:
1. **Stage 1:** Dense pinned 3D grid (including exact surface $z = 0$, exact rim points $x = \pm\sqrt{1 - y^2}$, and unloaded $x = \infty$).
2. **Stage 2:** Staggered midpoint grid in the active zone + 361-angle contact-rim scan ($r = 1, z = 0$).
3. **Stage 3:** Deterministic pure-NumPy Nelder–Mead local continuous maximization seeded from the top 3D, surface, and unloaded peaks.
4. **Stage 4:** Far-field tail verification out to $y, z = 25$.

`lambda_pinned` is the conservative 6-decimal floor (`ROUND_FLOOR`) of $1 / \sqrt{\max J_2}$.

> **Important scope note:** `lambda_pinned` is a deterministic pinned numerical benchmark score, not a formal continuous-domain proof over all of $\mathbb{R}^2 \times [0, \infty)$. Any unobserved local maximum between checked points could lower the true continuous Melan lower bound. Formal continuous bounds (Contribution b/c) require an independently checkable mathematical or interval-arithmetic proof.

## 5. Reproduction Commands

```bash
# Built-in self-test (< 2 s)
python3 -I check.py --selftest

# Full unit, quadrature, equilibrium, anti-gaming, and verdict-replay test suite
python3 -I tests/test_check.py

# Verify a single certificate (prints single-line JSON verdict last)
python3 -I check.py record/record_mu020.json

# Reproduce full comparison table across all baselines and records
python3 compare.py

# Regenerate rigorous Jensen-dual upper bounds (record/upper_bounds_summary.json)
python3 search/upper_bounds.py

# Regenerate all baseline and record certificates (requires scipy)
python3 search/optimize_melan.py
```

## 6. References

- Huber, M. T. (1904). *Zur Theorie der Berührung fester elastischer Körper*. Ann. Phys. 319(6), 153–163. `https://doi.org/10.1002/andp.19043190611`
- Melan, E. (1938). *Zur Plastizität des räumlichen Kontinuums*. Ingenieur-Archiv 9(2), 116–126.
- Koiter, W. T. (1960). *General theorems for elastic-plastic solids*. In *Progress in Solid Mechanics*, Vol. 1, pp. 167–221.
- Johnson, K. L. (1962). *A shakedown limit in rolling contact*. Proc. 4th U.S. Nat. Congr. Appl. Mech., pp. 971–975.
- Hamilton, G. M. & Goodman, L. E. (1966). *The stress field created by a circular sliding contact*. J. Appl. Mech. 33(2), 371–376. `https://doi.org/10.1115/1.3625051`
- Hamilton, G. M. (1983). *Explicit equations for the stresses beneath a sliding spherical contact*. Proc. IMechE Part C 197(1), 53–59. `https://doi.org/10.1243/pime_proc_1983_197_076_02`
- Hills, D. A. & Sackfield, A. (1984). *Yield and shakedown states in the contact of generally curved bodies*. J. Strain Analysis 19(1), 9–14. `https://doi.org/10.1243/03093247v191009`
- Ponter, A. R. S., Hearle, A. D. & Johnson, K. L. (1985). *Application of the kinematical shakedown theorem to rolling and sliding point contacts*. J. Mech. Phys. Solids 33(4), 339–362. `https://doi.org/10.1016/0022-5096(85)90033-x`
- Johnson, K. L. (1985). *Contact Mechanics*. Cambridge University Press. ISBN 0-521-34796-3.
- Ponter, A. R. S., Chen, H. F., Ciavarella, M. & Specchia, G. (2006). *Shakedown analyses for rolling and sliding contact problems*. Int. J. Solids Struct. 43(14–15), 4201–4219. `https://doi.org/10.1016/j.ijsolstr.2005.05.046`
- Krabbenhøft, K., Lyamin, A. V. & Sloan, S. W. (2007). *Shakedown of a cohesive-frictional half-space subjected to rolling and sliding contact*. Int. J. Solids Struct. 44(11–12), 3998–4008. `https://doi.org/10.1016/j.ijsolstr.2006.11.001`
- Yu, H. S. & Wang, J. (2012). *Three-dimensional shakedown solutions for cohesive-frictional materials under moving surface loads*. Int. J. Solids Struct. 49(26), 3797–3807. `https://doi.org/10.1016/j.ijsolstr.2012.08.011`
- Liu, S., Wang, J., Yu, H. S. & Wanatowski, D. (2017). *Numerical shakedown and non-shakedown responses of a Tresca half-space to a three-dimensional moving load*. Proc. 19th ICSMGE, pp. 1385–1388. `https://eprints.whiterose.ac.uk/id/eprint/131016/`
- Zhuang, Y. & Wang, K. (2017). *Shakedown solutions for pavement structures with von Mises criterion subjected to Hertz loads*. Road Materials and Pavement Design 19(4), 941–958. `https://doi.org/10.1080/14680629.2017.1301265`
- Popov, V. L., Heß, M. & Willert, E. (2019). *Handbook of Contact Mechanics*. Springer.
- Forsbach, F. (2020). *Stress tensor and gradient of hydrostatic pressure in the half-space beneath axisymmetric bodies in normal and tangential contact*. Front. Mech. Eng. 6:39. `https://doi.org/10.3389/fmech.2020.00039`
