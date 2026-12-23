# PC-003152: Exact Nonlinear Bounds, Linear Dispersion, Flux-Partition Analysis, and 16-Shard Audit of Flux-Driven vs. Fixed-Gradient Drift-Wave–Interchange Turbulence

**Status:** **Partial result** toward [`PC-003152`](https://openrsi.foundation/openrsi-physics/#commons/p/PC-003152) (*Validity of gradient-driven scale-separated gyrokinetics near nonlinear marginal stability*, *research_frontier*, `plasma` / `kinetic-and-dense-plasmas`). **The open problem itself remains open.**

---

## 1. Scope and Honest Framing

`PC-003152` asks: *with kinetic (non-adiabatic) electrons and matched geometry and physical parameters, how do heat and particle fluxes and their dependence on the mean gradients change in global flux-driven gyrokinetic calculations compared with local fixed-gradient runs at the corresponding mean profiles, and in which regimes is the scale-separation approximation accurate?*

A full answer requires 5D electromagnetic full-$f$ gyrokinetic simulations with kinetic electrons across $\rho_* = \rho_s / L_{\mathrm{prof}}$ scans spanning the nonlinear marginal-stability threshold and the steep-gradient tokamak edge (cf. Yoshida et al. 2025; Di Siena et al. 2026; Donnel et al. 2026). The bundled numerical solver [`solve.cpp`](solve.cpp) is a **2D reduced fluid surrogate** — a 3-field $(n, T, \Omega)$ modified Hasegawa–Wakatani (Numata, Ball, and Dewar 2007) plus curvature-interchange system — not 5D kinetic-electron gyrokinetics.

Rather than claiming `solve.cpp` resolves `PC-003152`, this contribution provides:

1. **Theorem 1** — Exact nonlinear thermal-flux positivity, total energy–resistive-dissipation balance, global thermal-variance radial-spreading decomposition, generalized-vorticity cancellation, and a non-perturbative Cauchy–Schwarz upper bound on the kinetic-electron particle flux $\Gamma$ (verified symbolically with `sympy`, spectrally on trigonometric test fields, and directly on all `192` bundled runs).
2. **Theorem 2** — Exact $3 \times 3$ linear dispersion relation, closed-form adiabatic-limit ($\alpha \to \infty$) quadratic and instability cutoff $k_{\mathrm{cut}}^\infty = \sqrt{2 + 2\sqrt{2}} \in [2.1973682269, 2.1973682270]$, 80-digit outward-rounded `python-flint` `arb` finite-box threshold certificates $\kappa_{d,c}(\alpha, \kappa_n=\kappa_T=0)$, rigorous proof that `solve.cpp`'s curvature drive $\kappa_d \in \{0.20, 0.25\}$ places every single task **50.3–63.1×** above the zero-gradient linear threshold (not near marginal stability), exact quasilinear $(\Gamma/Q)_{\mathrm{QL}}$ predictions matching the nonlinear shards across a `6.8×` (QL) / `4.7–7.9×` (global/local) range in $\Gamma/Q$, and the exact $O(\alpha^{-1})$ scaling law.
3. **Theorem 3** — Exact global flux-balance ceiling, 80-digit `arb` Gaussian source integral and ideal Dirichlet two-sponge partition $f_R^{\mathrm{ideal}} \in [0.2125000000, 0.2125000001]$, exact discrete 1D diffusion–sponge steady-state partition $f_R$ and fundamental relaxation timescale $\tau_1 = \lambda_1^{-1}$ explaining incomplete profile equilibration at $t_{\mathrm{end}} = 400$ for high-source tasks, and the exact second-order nonlocal convolution bias plus strict Jensen inequality governing flux enhancement near convex marginal thresholds.
4. **Theorem 4 & Complete 16-Shard Audit** — Exact discrete inner-product audit of `solve.cpp`'s `arakawa`, `lap`, `biharm`, and `solve_poisson` operators (confirming machine-precision conservation in local mode **and** in half-cell Neumann-reflected global mode, while exposing an exact Dirichlet-vs-Neumann boundary vorticity mismatch at `i = 0, nx - 1`), together with a transparent audit of all `16` shards (`192` runs, `127,495` B raw / `30,209` B deterministic `gzip -9 -n`) documenting **eight concrete bugs, artifacts, and limitations**.

---

## 2. Governing 3-Field PDE System

On a 2D slab $(x, y)$ with periodic poloidal direction $y \in [0, L_y)$ and zonal average $\bar{f}(x,t) = L_y^{-1}\int_0^{L_y} f(x,y,t)\,dy$, fluctuation $\tilde{f} = f - \bar{f}$, electrostatic potential $\phi$ with vorticity $\Omega = \nabla^2\phi$, $E \times B$ velocity $\mathbf{v} = (-\partial_y\phi, \partial_x\phi)$, and Poisson bracket $\{\phi, f\} = \partial_x\phi\,\partial_y f - \partial_y\phi\,\partial_x f = \mathbf{v}\cdot\nabla f$, the PDE integrated by `solve.cpp` (lines 382–403) is:

$$\begin{aligned}
\partial_t n + \{\phi, n\} &= -\kappa_n \partial_y \phi + \alpha(\tilde{\phi} - \tilde{n}) - \kappa_d(\partial_y\phi - \partial_y n) + D_n \nabla^2 n - \nu_4 \nabla^4 n + S_n(x) - \sigma(x) n, \\
\partial_t T + \{\phi, T\} &= -\kappa_T \partial_y \phi - \kappa_d(\partial_y\phi - \partial_y T) + D_T \nabla^2 T - \nu_4 \nabla^4 T + S_T(x) - \sigma(x) T, \\
\partial_t \Omega + \{\phi, \Omega\} &= \alpha(\tilde{\phi} - \tilde{n}) - \kappa_d(\partial_y n + \partial_y T) + \mu \nabla^2 \Omega - \nu_4 \nabla^4 \Omega - \sigma(x) \Omega.
\end{aligned}$$

Here $\alpha > 0$ is the parallel kinetic-electron adiabaticity coupling (acting only on $k_y \neq 0$ to preserve zonal flows, per Numata, Ball, and Dewar 2007), $\kappa_d \ge 0$ is the curvature/interchange drive, $D_n, D_T, \mu > 0$ are collisional diffusivities/viscosity, and $\nu_4 \ge 0$ is biharmonic hyperdiffusion. In **local fixed-gradient mode**, $S_n = S_T = \sigma = 0$ on periodic $[0, L_x) \times [0, L_y)$ with fixed $(\kappa_n, \kappa_T)$. In **global flux-driven mode**, $\kappa_n = \kappa_T = 0$ with localized source $S_T(x) = 2 S_n(x) = S_T^0 \exp\!\bigl(-(x - x_s)^2/(2 w_s^2)\bigr)$ ($x_s = 0.25 L_x$, $w_s = 0.04 L_x$), quadratic edge sponges $\sigma(x)$ on $x < 0.08 L_x$ (peak $1.5$) and $x > 0.88 L_x$ (peak $2.0$), and Dirichlet $\phi = 0$ at $i = 0, n_x - 1$.

The radial turbulent heat and particle fluxes and $E \times B$ kinetic energy are:
$$Q = \langle \tilde{T} v_x \rangle = -\langle \tilde{T}\,\partial_y\phi \rangle, \qquad \Gamma = \langle \tilde{n} v_x \rangle = -\langle \tilde{n}\,\partial_y\phi \rangle, \qquad E_{\mathrm{turb}} = \tfrac{1}{2}\langle |\nabla\tilde{\phi}|^2 \rangle \ge \tfrac{1}{2}\langle v_x^2 \rangle.$$

---

## 3. Theorem 1 — Exact Nonlinear Energy Balance, Thermal Positivity, and Adiabatic-Electron Particle-Flux Bound

**Theorem 1 (Nonlinear Conservation, Positivity, and Kinetic-Electron Flux Constraint).**
Let $(n, T, \phi)$ be any sufficiently smooth statistically steady solution (with $\langle \dot{E} \rangle_t = \langle \dot{E}_T \rangle_t = 0$) of the 3-field PDE above with $\alpha > 0$, $D_n, D_T, \mu > 0$, $\nu_4 \ge 0$. Denote $\langle \cdot \rangle$ for the space-time average and $\|\cdot\|_2 = \langle (\cdot)^2 \rangle^{1/2}$.

**(1A) Exact local balances and thermal-flux positivity.** On the doubly periodic local domain ($S_n = S_T = \sigma = 0$):
1. **Thermal variance balance:**
   $$(\kappa_T + \kappa_d) Q = \mathcal{D}_T \equiv D_T \|\nabla T\|_2^2 + \nu_4 \|\nabla^2 T\|_2^2 \ge 0.$$
   Hence whenever $\kappa_T + \kappa_d > 0$ and $\nabla T \not\equiv 0$, the turbulent heat flux is strictly outward: $Q > 0$.
2. **Total energy and resistive-dissipation balance:** Defining $E = \frac{1}{2}\langle n^2 + T^2 + |\nabla\phi|^2 \rangle$,
   $$P_{\mathrm{drive}} \equiv (\kappa_n + 2\kappa_d)\Gamma + (\kappa_T + 2\kappa_d)Q = \alpha \|\tilde{\phi} - \tilde{n}\|_2^2 + \mathcal{D}_{\mathrm{diss}},$$
   where $\mathcal{D}_{\mathrm{diss}} = D_n \|\nabla n\|_2^2 + D_T \|\nabla T\|_2^2 + \mu \|\nabla^2\phi\|_2^2 + \nu_4(\|\nabla^2 n\|_2^2 + \|\nabla^2 T\|_2^2 + \|\nabla^3\phi\|_2^2) \ge 0$.
3. **Generalized vorticity cancellation:** Defining $\zeta = \Omega - n$, the parallel electron coupling cancels identically:
   $$\partial_t \zeta + \{\phi, \zeta\} = \kappa_n \partial_y\phi - \kappa_d(2\partial_y n + \partial_y T - \partial_y\phi) + \mu\nabla^2\Omega - D_n\nabla^2 n - \nu_4\nabla^4\zeta - S_n - \sigma\zeta.$$

**(1B) Non-perturbative adiabatic-electron particle-flux bound.** For every statistically steady local state:
$$|\Gamma| \le \|\tilde{n} - \tilde{\phi}\|_2 \|v_x\|_2 \le \sqrt{\frac{2 E_{\mathrm{turb}}\, P_{\mathrm{drive}}}{\alpha}}.$$
Whenever $c_n = \kappa_n + 2\kappa_d > 0$ and $c_T = \kappa_T + 2\kappa_d > 0$, solving the resulting quadratic inequality in $\Gamma$ yields the explicit upper bound (free of $\Gamma$ on the right-hand side):
$$\Gamma \le \frac{B + \sqrt{B^2 + 4 A}}{2}, \qquad B = \frac{2 E_{\mathrm{turb}}\, c_n}{\alpha}, \qquad A = \frac{2 E_{\mathrm{turb}}\, c_T Q}{\alpha}.$$
In particular, at fixed $(E_{\mathrm{turb}}, Q, c_n, c_T)$, the particle flux is strictly forced to vanish as $\alpha \to \infty$ at rate at most $O(\alpha^{-1/2})$ (and faster, $O(\alpha^{-1})$, in the cross-phase regime of Theorem 2).

**(1C) Exact global thermal-variance spreading decomposition.** In the global flux-driven system ($\kappa_n = \kappa_T = 0$), writing $T = \bar{T}(x,t) + \tilde{T}(x,y,t)$ with local effective gradient $\kappa_T^{\mathrm{loc}}(x,t) = -\partial_x\bar{T}$, multiplying the $\tilde{T}$ equation by $\tilde{T}$, and integrating over periodic $y$ and any source-free, sponge-free core interval $[x_1, x_2]$ gives, in statistical steady state:
$$\int_{x_1}^{x_2} \bigl\langle (\kappa_T^{\mathrm{loc}}(x,t) + \kappa_d) Q(x,t) \bigr\rangle_t\,dx = \int_{x_1}^{x_2} \tilde{\mathcal{D}}_T(x)\,dx + \Bigl[\mathcal{F}_{\mathrm{spread},T}(x) - \tfrac{D_T}{2}\partial_x\langle\tilde{T}^2\rangle_{y,t} + \mathcal{F}_{\nu_4,T}(x)\Bigr]_{x_1}^{x_2},$$
where $Q(x,t) = \overline{\tilde{T} v_x}$ is the instantaneous poloidally averaged heat flux, $\tilde{\mathcal{D}}_T(x) = D_T\langle|\nabla\tilde{T}|^2\rangle_{y,t} + \nu_4\langle(\nabla^2\tilde{T})^2\rangle_{y,t}$ uses the fluctuation $\tilde{T}$, and $\mathcal{F}_{\mathrm{spread},T}(x) = \frac{1}{2}\langle v_x \tilde{T}^2 \rangle_{y,t}$ is the radial turbulence-spreading flux of thermal variance. In a periodic local box the boundary bracket vanishes identically, isolating the exact nonlocal contribution of turbulence spreading to the global-vs-local entropy budget.

### Proof

For (1A), multiply the $n$, $T$, and $\Omega$ equations by $n$, $T$, and $-\phi$ respectively and average over the periodic domain. By incompressibility ($\nabla\cdot\mathbf{v}=0$), $\langle f\{\phi, f\}\rangle = \frac{1}{2}\langle\nabla\cdot(\mathbf{v} f^2)\rangle = 0$ and $\langle (-\phi)\{\phi, \Omega\}\rangle = -\langle \Omega\{\phi, \phi\}\rangle = 0$. The self-advection terms $\kappa_d n\partial_y n$ and $\kappa_d T\partial_y T$ are exact $y$-derivatives and integrate to zero. Integration by parts gives $\langle (-\phi)(-\kappa_d \partial_y(n+T))\rangle = -\kappa_d\langle(n+T)\partial_y\phi\rangle = \kappa_d(\Gamma + Q)$, while $\langle n(-\kappa_n\partial_y\phi - \kappa_d\partial_y\phi)\rangle = (\kappa_n + \kappa_d)\Gamma$ and $\langle T(-\kappa_T\partial_y\phi - \kappa_d\partial_y\phi)\rangle = (\kappa_T + \kappa_d)Q$. Since the zonal average is an orthogonal $L^2$ projection, $\langle n \alpha(\tilde{\phi}-\tilde{n})\rangle + \langle (-\phi)\alpha(\tilde{\phi}-\tilde{n})\rangle = -\alpha\langle(\tilde{\phi}-\tilde{n})^2\rangle$. Integrating the Laplacian and biharmonic terms by parts yields $-\mathcal{D}_T$ and $-\mathcal{D}_{\mathrm{diss}}$. Subtracting the $n$ equation from the $\Omega$ equation gives (1A.3) immediately.

For (1B), note that $\overline{\tilde{\phi} v_x} = -\overline{\tilde{\phi}\partial_y\tilde{\phi}} = -\frac{1}{2}\overline{\partial_y(\tilde{\phi}^2)} = 0$ pointwise in $(x,t)$. Thus $\Gamma = \langle(\tilde{n}-\tilde{\phi})v_x\rangle$. Cauchy–Schwarz gives $|\Gamma| \le \|\tilde{n}-\tilde{\phi}\|_2 \|v_x\|_2$. From (1A.2), since $\mathcal{D}_{\mathrm{diss}} \ge 0$, $\|\tilde{n}-\tilde{\phi}\|_2 \le \sqrt{P_{\mathrm{drive}}/\alpha}$. From $E_{\mathrm{turb}} = \frac{1}{2}\langle v_x^2 + \tilde{v}_y^2\rangle \ge \frac{1}{2}\langle v_x^2\rangle$, $\|v_x\|_2 \le \sqrt{2 E_{\mathrm{turb}}}$. Squaring $\Gamma \le \sqrt{B\Gamma + A}$ yields $\Gamma^2 - B\Gamma - A \le 0$, whose positive root gives the closed-form cap.

For (1C), subtracting the $y$-average of the $T$ equation from itself yields $\partial_t\tilde{T} + \mathbf{v}\cdot\nabla\tilde{T} - \overline{\mathbf{v}\cdot\nabla\tilde{T}} = -v_x\partial_x\bar{T} + \kappa_d(v_x + \partial_y\tilde{T}) + D_T\nabla^2\tilde{T} - \nu_4\nabla^4\tilde{T}$ on any region with $S_T = \sigma = 0$. Multiplying by $\tilde{T}$ and averaging in $y$ eliminates $\overline{\mathbf{v}\cdot\nabla\tilde{T}}$ (orthogonal to $\tilde{T}$) and $\kappa_d\tilde{T}\partial_y\tilde{T}$, while $\overline{\tilde{T}\mathbf{v}\cdot\nabla\tilde{T}} = \frac{1}{2}\partial_x\overline{v_x\tilde{T}^2}$. Integrating over $x \in [x_1, x_2]$ and averaging in $t$ yields (1C) (with $\mathcal{F}_{\nu_4,T}$ denoting the standard third-order integration-by-parts boundary term from $-\nu_4\tilde{T}\nabla^4\tilde{T}$). $\square$

### Verification of Theorem 1

- **Symbolic & spectral:** Verified in `verify.py` (`sympy` exact identities plus random low-$k$ periodic trigonometric test fields, residuals `< 1e-13`).
- **All 192 bundled runs (1A):** `Q_mean > 0` holds on **`192/192`** runs (`min local Q_mean = 0.006620`).
- **All 160 local runs (1B):** Both $\Gamma \le \sqrt{2 E_{\mathrm{turb}} P_{\mathrm{drive}} / \alpha}$ and the closed-form quadratic cap hold on **`160/160`** local runs, with global maximum $\Gamma/\mathrm{RHS} = 0.195226$ (task 5, `local_m3_s1`). Mean $\Gamma/\mathrm{RHS}$ by $\alpha$: `0.1632` ($\alpha=0.2$), `0.1635` ($\alpha=0.5$), `0.1219` ($\alpha=1.0$), `0.0824` ($\alpha=2.0$). *(Note: `solve.cpp`'s `diag.G_mean` and `diag.turb_energy` are time-averaged over `t in [100, 280]` where $\langle\dot{E}\rangle_t$ is finite but small relative to $P_{\mathrm{drive}}$; strict compliance across all 160 runs confirms near-balance.)*
- **Important remark on $\kappa_d$:** Because $+2\kappa_d$ enters $P_{\mathrm{drive}}$ alongside $(\kappa_n, \kappa_T)$, setting $\kappa_n = \kappa_T = 0$ in global mode leaves a nonzero drive $2\kappa_d(\Gamma + Q)$ throughout the domain.

---

## 4. Theorem 2 — Exact 3×3 Linear Dispersion, Adiabatic Limit, and Proof of Supercriticality at Zero Gradient

Linearizing the local PDE (with $D_n = D_T = \mu = D$ and $d(k) = D k^2 + \nu_4 k^4$, matching `solve.cpp`'s `0.025` and `5e-5`) around $(n, T, \phi) \propto e^{i(k_x x + k_y y) + \lambda t}$ with $k^2 = k_x^2 + k_y^2$ and $k_y \neq 0$ yields $\lambda \mathbf{v} = L(k_x, k_y)\mathbf{v}$ for $\mathbf{v} = (n, T, \phi)^\top$:

$$L(k_x, k_y) = \begin{pmatrix}
-\alpha + i k_y \kappa_d - d & 0 & \alpha - i k_y(\kappa_n + \kappa_d) \\
0 & i k_y \kappa_d - d & -i k_y(\kappa_T + \kappa_d) \\
(\alpha + i k_y \kappa_d)/k^2 & i k_y \kappa_d / k^2 & -\alpha/k^2 - d
\end{pmatrix}.$$

**Theorem 2 (Exact Adiabatic Limit, Finite-Box Threshold, and Quasilinear Flux Ratio).**
1. **Exact adiabatic-limit ($\alpha \to \infty$) dispersion relation.** The $O(\alpha)$ coefficient of $k^2 \det(\lambda I - L)$ in the shifted variable $s = \lambda + d$ is the exact quadratic:
   $$(1 + k^2) s^2 + i k_y\bigl(\kappa_n - (2 + k^2)\kappa_d\bigr) s + k_y^2 \kappa_d(\kappa_n - \kappa_T - 2\kappa_d) = 0,$$
   yielding the exact adiabatic growth rate:
   $$\gamma_\infty(k_x, k_y) = \frac{|k_y|}{2(1 + k^2)}\sqrt{\max\!\bigl(0,\;\Delta(\kappa_n, \kappa_T, \kappa_d, k)\bigr)} - (D k^2 + \nu_4 k^4),$$
   with discriminant
   $$\Delta = 4(1 + k^2)\kappa_d\kappa_T - \kappa_n^2 - 2k^2\kappa_d\kappa_n + (4 + 4k^2 - k^4)\kappa_d^2.$$
   In particular, $\kappa_T$ is always destabilizing while a moderate density gradient $\kappa_n$ stabilizes the interchange mode via the diamagnetic frequency shift.
2. **Exact zero-gradient instability band and threshold.** At $\kappa_n = \kappa_T = 0$, $\Delta = (4 + 4k^2 - k^4)\kappa_d^2 > 0$ iff $k < k_{\mathrm{cut}}^\infty = \sqrt{2 + 2\sqrt{2}}$ (certified 80-dps `arb` bracket: $[2.1973682269, 2.1973682270]$). The exact adiabatic threshold for mode $(0, k_y)$ is:
   $$\kappa_{d,c}^\infty(k_y) = \frac{2(1 + k_y^2)(D k_y + \nu_4 k_y^3)}{\sqrt{4 + 4k_y^2 - k_y^4}}.$$
   On $\mathbb{R}^2$, $\kappa_{d,c}^\infty(0^+) = 0$ (unstable for every $\kappa_d > 0$). On `solve.cpp`'s periodic box $L_y = 40$ ($k_{y,\min} = \pi/20$), with $D = 0.025$ and $\nu_4 = 5\times 10^{-5}$:
   $$\kappa_{d,c}^\infty(\pi/20) \in [0.0039756343,\; 0.0039756344].$$
   Hence `solve.cpp`'s curvature drives exceed the zero-gradient adiabatic threshold by:
   $$0.20 / \kappa_{d,c}^\infty \in [50.3064,\; 50.3065], \qquad 0.25 / \kappa_{d,c}^\infty \in [62.8830,\; 62.8831].$$
3. **Finite-$\alpha$ certified finite-box thresholds and supercriticality.** Using 80-dps `flint.acb_mat.eig` rigorous ball enclosures across all integer modes $m_y = 1, \dots, 20$ ($k_x = 0$, $L_y = 40$) at $\kappa_n = \kappa_T = 0$:

   | $\alpha$ | Certified $\kappa_{d,c}(\alpha, L_y=40)$ bracket | $\gamma_{\max}^{\mathrm{disc}}(\kappa_d = 0.20)$ ($m_y$) | $\gamma_{\max}^{\mathrm{disc}}(\kappa_d = 0.25)$ ($m_y$) |
   |---:|:---:|:---:|:---:|
   | `0.2` | `[0.003963, 0.003964]` | `0.15822` (`6`) | `0.21421` (`6`) |
   | `0.5` | `[0.003970, 0.003971]` | `0.13055` (`6`) | `0.17537` (`6`) |
   | `1.0` | `[0.003973, 0.003974]` | `0.11923` (`6`) | `0.15823` (`6`) |
   | `2.0` | `[0.003974, 0.003975]` | `0.11329` (`6`) | `0.14904` (`6`) |

   **Consequence:** Every single run in the 16-task `solve.cpp` production sweep lies deeply in the **supercritical** curvature-interchange regime, **50.3–63.1×** above the zero-gradient linear threshold — not near linear or nonlinear marginal stability.
4. **Exact quasilinear flux ratio and $O(\alpha^{-1})$ scaling.** For any eigenmode $\lambda = \gamma + i\omega$, row 1 and row 2 of $L\mathbf{v} = \lambda\mathbf{v}$ give:
   $$\frac{\hat{n}}{\hat{\phi}} = \frac{\alpha - i k_y(\kappa_n + \kappa_d)}{\alpha + \lambda + d - i k_y\kappa_d} = 1 - \frac{\gamma + d + i(\omega + k_y\kappa_n)}{\alpha} + O(\alpha^{-2}), \qquad \frac{\hat{T}}{\hat{\phi}} = \frac{-i k_y(\kappa_T + \kappa_d)}{\gamma + d + i(\omega - k_y\kappa_d)},$$
   so $(\Gamma/Q)_{\mathrm{QL}} = \mathrm{Im}(\hat{n}/\hat{\phi}) / \mathrm{Im}(\hat{T}/\hat{\phi}) = O(\alpha^{-1})$ as $\alpha \to \infty$, with numerically verified limits $\alpha(\Gamma/Q)_{\mathrm{QL}} \to 0.11105$ ($\kappa_d = 0.20$) and $0.14112$ ($\kappa_d = 0.25$) at $\alpha = 100$.

### Comparison with the 6 Unclamped Matched Shards

The exact $3\times 3$ quasilinear $(\Gamma/Q)_{\mathrm{QL}}$ at the fastest-growing continuous mode $(0, k_{y,\max})$ tracks the full 2D nonlinear turbulent $\Gamma/Q$ across a `6.8×` (QL) / `4.7–7.9×` (global/local) span — and global and local $\Gamma/Q$ closely match even where $Q_{\mathrm{glob}}/Q_{\mathrm{loc}}$ varies by $14.6\times$ (task 3), showing that parallel electron adiabaticity enforces the $n$–$\phi$ cross-phase locally in $y$:

| Task | $\alpha$ | $\kappa_d$ | $\kappa_n^{\mathrm{eff}}$ | $\kappa_T^{\mathrm{eff}}$ | $(\Gamma/Q)_{\mathrm{QL}}$ | $(\Gamma/Q)_{\mathrm{global}}$ | $(\Gamma/Q)_{\mathrm{local}}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `2` | `0.2` | `0.20` | `0.0651` | `0.1401` | `0.4005` | `0.4530` | `0.5017` |
| `3` | `0.2` | `0.25` | `0.1848` | `0.3690` | `0.4517` | `0.4585` | `0.5392` |
| `6` | `0.5` | `0.20` | `0.0550` | `0.1436` | `0.1980` | `0.2429` | `0.2467` |
| `7` | `0.5` | `0.25` | `0.1300` | `0.2977` | `0.2546` | `0.3123` | `0.3148` |
| `11` | `1.0` | `0.25` | `0.1248` | `0.3056` | `0.1407` | `0.1987` | `0.1692` |
| `15` | `2.0` | `0.25` | `0.0814` | `0.2621` | `0.0662` | `0.0984` | `0.0684` |

*(Across all 16 tasks, mean $\Gamma/Q$ for `(global, all 160 local runs)` is: $\alpha=0.2$: `(0.4775, 0.5367)`; $\alpha=0.5$: `(0.2795, 0.2867)`; $\alpha=1.0$: `(0.1438, 0.1369)`; $\alpha=2.0$: `(0.0618, 0.0618)`. Restricted to the $m=1.0$ matched local pairs only, the local means are `0.5214, 0.2819, 0.1330, 0.0611`.)*

---

## 5. Theorem 3 — Global Source Partition, Relaxation Timescale, and Nonlocal Bias

**Theorem 3 (Global Flux-Partition, Equilibration Time, and Scale-Separation Bias).**
1. **Exact steady-state heat-flux conservation:** Averaging the global $T$ equation over periodic $y$ eliminates $-\kappa_d(\partial_y\phi - \partial_y T)$ identically:
   $$\partial_t \bar{T} + \partial_x Q_{\mathrm{tot}}(x,t) = S_T(x) - \sigma(x)\bar{T}, \qquad Q_{\mathrm{tot}} = \overline{\tilde{T} v_x} - D_T\partial_x\bar{T} + \nu_4\partial_x^3\bar{T}.$$
   In statistical steady state with zero-flux boundaries, $\int_0^{L_x}\sigma(x)\bar{T}(x)\,dx = \mathcal{S}_T^{\mathrm{tot}} \equiv \int_0^{L_x} S_T(x)\,dx$. For `solve.cpp`'s 512-cell grid ($L_x = 80$, $x_s = 20$, $w_s = 3.2$), 80-dps `arb` gives:
   $$\int_0^{L_x} g_s(x)\,dx \in [8.0212104771,\; 8.0212104772] \quad (\text{analytic } \sqrt{2\pi}\,w_s \in [8.0212104788,\; 8.0212104789]).$$
2. **Ideal Dirichlet and exact 1D diffusion–sponge two-sponge partition:** With ideal Dirichlet sinks at $x_L = 0.08 L_x = 6.4$ and $x_R = 0.88 L_x = 70.4$, constant effective diffusivity $\chi > 0$ routes a fraction
   $$f_R^{\mathrm{ideal}} = \frac{\int_0^{L_x} (x - x_L) g_s(x)\,dx}{(x_R - x_L)\int_0^{L_x} g_s(x)\,dx} \in [0.2125000000,\; 0.2125000001]$$
   (exact point-source value $(20 - 6.4)/(70.4 - 6.4) = 17/80 = 0.2125$; the `+6.55e-11` shift is the $6.25\sigma$ Gaussian truncation at $x = 0$) rightward through the core, and $1 - f_R^{\mathrm{ideal}} = 0.7875$ leftward into the left sponge. Solving the exact discrete 512-cell finite-sponge operator $(-\chi \partial_x^2 + \sigma(x))\bar{T} = g_s$ with Neumann end conditions gives both the steady-state partition $f_R(\chi)$ and fundamental relaxation time $\tau_1(\chi) = \lambda_1^{-1}$:

   | $\chi$ | `0.025` (collisional) | `0.20` | `0.40` | `0.50` | `1.00` | `1.50` | `2.00` |
   |---:|---:|---:|---:|---:|---:|---:|---:|
   | $f_R(\chi) = Q_{\mathrm{core}}/\mathcal{S}_T^{\mathrm{tot}}$ | `0.22328` | `0.23023` | `0.23334` | `0.23444` | `0.23822` | `0.24076` | `0.24278` |
   | $\tau_1(\chi)$ | `18127.89` | `2400.90` | `1232.62` | `995.47` | `514.27` | `350.41` | `267.31` |

   *(Here $f_R = Q_{\mathrm{core}}/\mathcal{S}_T^{\mathrm{tot}}$ averages the core window `[0.35 nx, 0.75 nx)` and lies `1.91e-4` below the integrated right-sponge sink fraction `sink_R / S_T^tot = 0.23463` at $\chi = 0.5$ due to the discrete half-cell finite-difference stencil.)*

   **Comparison with shards:** In all 16 tasks, $Q_{\mathrm{global}} < \mathcal{S}_T^{\mathrm{tot}}$ (consistency verified). At high drive (`src_T = 0.18`, tasks `3, 7, 11, 15`, $\chi_T = Q_g/\kappa_T^{\mathrm{eff}} \in [0.381, 0.549]$), $\tau_1 \approx 900\text{–}1300 \gg t_{\mathrm{end}} = 400$ and the measured $Q_g/\mathcal{S}_T^{\mathrm{tot}} \in [0.069, 0.140]$ lies **far below** the steady-state partition $f_R \approx 0.234$ — directly consistent with **incomplete radial profile equilibration** over the `t in [160, 400]` window. Conversely, at low drive (`src_T = 0.015`, tasks `0, 4, 8, 12`, $\chi_T \in [1.26, 2.04]$), $Q_g/\mathcal{S}_T^{\mathrm{tot}} \in [0.285, 0.341]$ exceeds the uniform-$\chi$ steady-state value $f_R \approx 0.243$, indicating either radially non-uniform $\chi_{\mathrm{eff}}(x)$, curvature-driven ($\kappa_d$) flux asymmetry, or finite-window transience (left open here without full time-trace profiles, which `solve.cpp` discards).
3. **Second-order nonlocal convolution bias and marginal Jensen enhancement:** For any smooth symmetric, unit-mass radial spreading kernel $K_{\ell_s}$ with variance $\ell_s^2 = \int \xi^2 K_{\ell_s}(\xi)\,d\xi$, Taylor expansion of $Q_{\mathrm{glob}}(x) = \int K_{\ell_s}(x - x') Q_{\mathrm{loc}}(\kappa(x'))\,dx'$ yields:
   $$Q_{\mathrm{glob}}(x) - Q_{\mathrm{loc}}(\kappa(x)) = \frac{\ell_s^2}{2}\Bigl[Q_{\mathrm{loc}}'(\kappa)\,\kappa''(x) + Q_{\mathrm{loc}}''(\kappa)\,(\kappa'(x))^2\Bigr] + O(\ell_s^4).$$
   Thus local fixed-gradient transport is accurate only when $\ell_s / L_\kappa \ll 1$ **and** the profile avoids marginal-threshold kinks where $Q_{\mathrm{loc}}''$ diverges. Near marginal stability, where $Q_{\mathrm{loc}}(\kappa) = c(\kappa - \kappa_c)_+^\beta$ with $\beta > 1$ is strictly convex, Jensen's inequality forces $\mathbb{E}[Q_{\mathrm{loc}}(\kappa)] > Q_{\mathrm{loc}}(\mathbb{E}[\kappa])$ (strictly enhancing flux under profile corrugation or spreading, and producing $Q_{\mathrm{glob}}/Q_{\mathrm{loc}} = \infty$ when $\mathbb{E}[\kappa] \le \kappa_c$ receives subcritical penetration). Conversely, concave saturation ($\beta < 1$) or coherent $E \times B$ staircase barriers reverse or arrest this bias.

*(Note: `verify.py` verifies the Taylor expansion and strict Jensen convexity at $\beta = 3/2$ via `sympy`; testing the bias quantitatively in 5D kinetic-electron gyrokinetics requires full-$f$ simulations across $\rho_*$, which remain open.)*

---

## 6. Theorem 4 — Discrete Operator Audit & Full 16-Shard Findings

All 16 raw shards (`results_0.json`–`results_15.json`, `127,495` B raw, `30,209` B deterministic `gzip -9 -n`, `192` runs = `32` global + `160` local, `4.985` node-hours total, `0` blow-ups, `1201` global and `901` local time samples per run) were audited against `solve.cpp` (SHA-256 `b41c0a5f9805a226...`):

- **Summary arithmetic:** Every stored summary field matches the run records to machine/JSON precision (`max_mean_err = 5.00e-09`, `max_ratio_err = 4.79e-07`).
- **Discrete operator audit (`32 x 32` grid):**
  - Periodic local mode: `arakawa` mean/skew/energy/enstrophy conservation and `lap`/`biharm` self-adjointness all pass to `< 1e-13`; 2D FFT Poisson residual `= 4.77e-15`.
  - Global mode: contrary to casual inspection, `map_x` clamping (`i < 0 -> 0`, `i >= nx -> nx - 1`) **is** the exact ghost-cell reflection of homogeneous half-cell Neumann BCs, so `lap` and `biharm` retain self-adjointness (`< 1e-13`) from `map_x` reflection alone, while global `arakawa` conservation (`< 1e-13`) holds specifically from combining `map_x` reflection with Dirichlet $\phi = 0$ on `i = 0, nx - 1` (arbitrary nonzero boundary $\phi$ breaks skew-symmetry by $O(10^{-2})$). **However**, `solve_poisson` enforces Dirichlet $\phi = 0$ at `i = 0, nx - 1` (which lie at $x = 0.5\Delta x$ and $L_x - 0.5\Delta x$), matching `lap(phi) = om` in the interior (`1.10e-14`) while producing an **$O(1)$ boundary vorticity mismatch (`max_err = 3.7804` on unit-normal random $\Omega$)**.

### Eight Concrete Bugs, Artifacts, and Limitations in `solve.cpp`

1. **Silent gradient clamping on 10 of 16 tasks (`[0, 1, 4, 5, 8, 9, 10, 12, 13, 14]`):** Lines 738–739 enforce `kn_base = max(0.05, |kn_eff|)` and `kT_base = max(0.10, |kT_eff|)`. Only **6 tasks (`[2, 3, 6, 7, 11, 15]`)** ran matched local simulations at the actual emergent global mean gradient. In **3 global runs** (`t=1 s0, s1`; `t=4 s0`), $\kappa_n^{\mathrm{eff}} < 0$ (inverted density profile), yet the "matched" local run flipped its sign and clamped it to `+0.05` (with $\kappa_T$ inflated up to `5.76x` at `t=12`).
2. **Not near marginal stability (Theorem 2):** Because $\kappa_d \in \{0.20, 0.25\}$ is **50.3–63.1×** above $\kappa_{d,c}(\alpha, L_y = 40, \kappa_n=\kappa_T=0)$, zero runs lie near linear or nonlinear marginal stability.
3. **Aliased curvature drive:** Line 677 sets `kappa_d = 0.20 + 0.05 * (task_id % 2)`, completely confounding $\kappa_d$ with `src_T` (`0.20` for `src_T in {0.015, 0.09}`, `0.25` for `src_T in {0.04, 0.18}`).
4. **Incomplete global equilibration & un-stored radial profiles (Theorem 3):** For `src_T = 0.18`, $\tau_1 \approx 900\text{–}1300 \gg t_{\mathrm{end}} = 400$, and `solve.cpp` discards `prof_n, prof_T, prof_Q, prof_G, prof_I` instead of writing them to JSON.
5. **Meaningless `local` `staircase_index` and `spreading_ratio` diagnostics:** In periodic local mode, `mean(dT/dx) ≈ 0`, so dividing by `|mean(dT/dx)| + 1e-4` inflates `staircase_index` to **`[51.21, 979.51]`** (noise amplification, not $E \times B$ staircases). Similarly, `spreading_ratio` compares `[0.78 Lx, 0.88 Lx]` against `[0, Lx]` on a homogeneous periodic box with no sponge buffer, yielding **`[0.060, 3.299]`**.
6. **Severe finite-time burstiness and 2-seed variance:** With only `n_seeds = 2` and `t_stat = 180` (local) / `240` (global), seed-to-seed relative differences exceed `100%` in tasks `9, 12, 14` (`93%` in `t=15`), and local stiffness log-log fits yield noisy/negative slopes (`R^2 < 0.05` on tasks `3, 7, 11, 12`). In task `3` (`a=0.2, sT=0.18, kd=0.25`), `local_m2` collapsed into a high zonal-flow state (`zonal_frac = 0.994`, `Q_kurt = 13.15`, `Q_local = 0.0138` vs `Q_local(m=1.25) = 0.1260`), producing the outlier `flux_ratio_Q = 14.633`.
7. **Dirichlet-vs-Neumann boundary mismatch (Theorem 4) plus dead code / single-point stability check:** `(void)gl; (void)gr;` (line 184) and `fft_buf_y` (line 119) are unused; line 473 checks `isfinite` only at the single center cell `(nx/2, ny/2)`.
8. **Reduced 2D fluid surrogate:** Missing kinetic trapped-electron bounce/resonance dynamics, FLR/gyroaveraging, magnetic shear, electromagnetic $\beta$, parallel ion dynamics, and realistic tokamak edge/SOL geometry required by `PC-003152`.

### Complete 16-Task Audit Table

| Task | Match | $\alpha$ | $S_T$ | $\kappa_d$ | $\kappa_n^{\mathrm{eff}}$ | $\kappa_T^{\mathrm{eff}}$ | $Q_g$ | $Q_l$ | $Q_g/Q_l$ | $\Gamma_g/\Gamma_l$ | $Q_g/\mathcal{S}_T^{\mathrm{tot}}$ | $f_{Z,g}$ | $f_{Z,l}$ |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | CLAMP | `0.2` | `0.015` | `0.20` | `+0.0157` | `+0.0325` | `0.0410` | `0.0253` | `1.621` | `1.606` | `0.341` | `0.880` | `0.958` |
| `1` | CLAMP | `0.2` | `0.040` | `0.25` | `-0.0024` | `+0.0214` | `0.0341` | `0.0257` | `1.325` | `1.250` | `0.106` | `0.952` | `0.964` |
| `2` | **MATCH** | `0.2` | `0.090` | `0.20` | `+0.0651` | `+0.1401` | `0.0934` | `0.0206` | **`4.540`** | `4.100` | `0.129` | `0.889` | `0.959` |
| `3` | **MATCH** | `0.2` | `0.180` | `0.25` | `+0.1848` | `+0.3690` | `0.2025` | `0.0138` | **`14.633`** | `12.442` | `0.140` | `0.948` | `0.994` |
| `4` | CLAMP | `0.5` | `0.015` | `0.20` | `+0.0055` | `+0.0187` | `0.0343` | `0.0294` | `1.165` | `1.091` | `0.285` | `0.877` | `0.935` |
| `5` | CLAMP | `0.5` | `0.040` | `0.25` | `+0.0306` | `+0.0707` | `0.0860` | `0.0332` | `2.591` | `2.691` | `0.268` | `0.849` | `0.940` |
| `6` | **MATCH** | `0.5` | `0.090` | `0.20` | `+0.0550` | `+0.1436` | `0.0703` | `0.0304` | **`2.315`** | `2.278` | `0.097` | `0.894` | `0.939` |
| `7` | **MATCH** | `0.5` | `0.180` | `0.25` | `+0.1300` | `+0.2977` | `0.1489` | `0.0549` | **`2.711`** | `2.690` | `0.103` | `0.929` | `0.951` |
| `8` | CLAMP | `1.0` | `0.015` | `0.20` | `+0.0067` | `+0.0252` | `0.0405` | `0.0427` | `0.948` | `0.859` | `0.336` | `0.860` | `0.881` |
| `9` | CLAMP | `1.0` | `0.040` | `0.25` | `+0.0225` | `+0.0588` | `0.0640` | `0.0403` | `1.590` | `1.623` | `0.199` | `0.878` | `0.917` |
| `10` | CLAMP | `1.0` | `0.090` | `0.20` | `+0.0444` | `+0.1429` | `0.0767` | `0.0390` | `1.965` | `2.510` | `0.106` | `0.871` | `0.919` |
| `11` | **MATCH** | `1.0` | `0.180` | `0.25` | `+0.1248` | `+0.3056` | `0.1262` | `0.1224` | **`1.031`** | `1.210` | `0.087` | `0.895` | `0.866` |
| `12` | CLAMP | `2.0` | `0.015` | `0.20` | `+0.0037` | `+0.0174` | `0.0355` | `0.0331` | `1.071` | `0.674` | `0.295` | `0.844` | `0.913` |
| `13` | CLAMP | `2.0` | `0.040` | `0.25` | `+0.0085` | `+0.0336` | `0.0622` | `0.0317` | `1.963` | `1.718` | `0.194` | `0.871` | `0.934` |
| `14` | CLAMP | `2.0` | `0.090` | `0.20` | `+0.0283` | `+0.1190` | `0.0609` | `0.0239` | `2.552` | `3.041` | `0.084` | `0.883` | `0.935` |
| `15` | **MATCH** | `2.0` | `0.180` | `0.25` | `+0.0814` | `+0.2621` | `0.0998` | `0.0476` | **`2.099`** | `3.021` | `0.069` | `0.913` | `0.947` |

Across the 6 genuinely matched tasks, $Q_{\mathrm{global}} > Q_{\mathrm{local}}$ in `6/6` cases (median `2.513`, range `[1.031, 14.633]`; $\Gamma_{\mathrm{global}}/\Gamma_{\mathrm{local}}$ median `2.856`, range `[1.210, 12.442]`), and local zonal-flow energy fraction exceeds global in **`5/6` unclamped tasks** (`15/16` overall; the sole unclamped exception is task `11`, where `zf_g = 0.895 > zf_l = 0.866` and `Q_g/Q_l = 1.031`). This is qualitatively consistent with stronger zonal-flow trapping in periodic local boxes, though the 2-seed short time window and incomplete global equilibration preclude treating those ratios as converged physical predictions.

---

## 7. Context in the Literature & Remaining Open Problem

| Study | Model / Scope | Key Verified Relationship to `PC-003152` |
|---|---|---|
| Yoshida et al. (2025) | ITPA TC review (*Nuclear Fusion* **65**, 033001) | Posing review framing transport, confinement, and global vs. local challenges on the path to burning plasmas. |
| Di Siena et al. (2026) | Global $\delta f$ GENE-Tango, ITER 15 MA (`rho_tor <= 0.6`, `Q = 12.2`) | Compares global kinetic-electron electromagnetic profile predictions against local flux-tube runs, finding much higher local stiffness, while remaining $\delta f$ scale-separated. |
| Donnel et al. (2026) | Full-$F$ flux-driven tokamak gyrokinetics | Adaptive quasi-neutrality solver handling time-varying, poloidally asymmetric edge backgrounds when $\delta F$ breaks down. |
| McMillan et al. (2010); Görler et al. (2011) | Global vs. local ITG gyrokinetics (ORB5, GENE) | Shows global-to-local convergence depends on finite strong-gradient width in $\rho_s$ units and consistent geometry/sources. |
| Idomura et al. (2009); Sarazin et al. (2010); Dif-Pradalier et al. (2010, 2015) | Full-$f$ flux-driven ITG (GT5D, GYSELA) | Self-organized profile stiffness, $1/f$-spectrum avalanches, non-Gaussian flux PDFs, and $E \times B$ staircases. |
| Hahm et al. (2004); Lin & Hahm (2004); Gürcan et al. (2005); Waltz & Candy (2005) | Turbulence spreading & broken gyro-Bohm | Nonlocal drainage/spreading into linearly stable zones breaking local diffusive scaling (Theorem 3 gives the second-order bias). |
| Hasegawa & Wakatani (1983); Numata, Ball & Dewar (2007) | 2D resistive drift-wave / mHW fluid model | Exact foundation of the kinetic-electron coupling $\alpha(\tilde{\phi}-\tilde{n})$ used in `solve.cpp` (Theorems 1–2). |
| Dimits et al. (2000) | Cyclone base case ITG benchmark | Established the nonlinear upshift (Dimits shift) between linear and nonlinear transport onset, absent in `solve.cpp`'s supercritical $\kappa_d$ regime. |

**What remains open:** Quantifying global flux-driven versus matched local fixed-gradient heat and particle fluxes — and their exact gradient-stiffness curves and scale-separation validity boundary — in **5D full-$f$ gyrokinetic simulations with kinetic electrons** across marginal stability, the Dimits shift, and the steep-gradient tokamak edge (plus, even inside the reduced 3-field fluid model, running an un-clamped, un-aliased, $\kappa_d \to 0$ long-time multi-seed study storing full radial profiles).

---

## 8. Verified References

1. M. Yoshida, R.M. McDermott, C. Angioni, Y. Camenen, J. Citrin, M. Jakubowski et al. (32 authors), *Transport and confinement physics: Chapter 2 of the special issue: on the path to tokamak burning plasma operation*, *Nuclear Fusion* **65**, 033001 (2025), [`doi:10.1088/1741-4326/ad8ced`](https://doi.org/10.1088/1741-4326/ad8ced).
2. A. Di Siena, C. Bourdelle, A. Bañón Navarro, G. Merlo, T. Görler, E. Fransson, A. Polevoi, S.H. Kim, F. Koechl, A. Loarte, E. Fable, C. Angioni, P. Mantica, and F. Jenko, *First global gyrokinetic profile predictions of ITER burning plasma*, *Nuclear Fusion* **66**, 046001 (2026), [`doi:10.1088/1741-4326/ae46af`](https://doi.org/10.1088/1741-4326/ae46af), [`arXiv:2511.03336`](https://arxiv.org/abs/2511.03336).
3. P. Donnel, K. Obrejan, Y. Sarazin, R. Bigué, E. Bourne, G. Brochard, L. de Gianni, G. Dif-Pradalier, X. Garbet, V. Grandgirard, P. Krah, Y. Munschy, and Matthieu Protais, *An adaptive quasi-neutrality solver for full-F flux-driven gyrokinetic simulations of tokamak plasmas in presence of poloidal asymmetries*, *Open Plasma Science* **1**, 15867 (2026), [`doi:10.46298/ops.15867`](https://doi.org/10.46298/ops.15867).
4. A. Hasegawa and M. Wakatani, *Plasma Edge Turbulence*, *Phys. Rev. Lett.* **50**, 682–686 (1983), [`doi:10.1103/PhysRevLett.50.682`](https://doi.org/10.1103/PhysRevLett.50.682).
5. R. Numata, R. Ball, and R. L. Dewar, *Bifurcation in electrostatic resistive drift wave turbulence*, *Phys. Plasmas* **14**, 102312 (2007), [`doi:10.1063/1.2796106`](https://doi.org/10.1063/1.2796106).
6. A. Arakawa, *Computational design for long-term numerical integration of the equations of fluid motion: Two-dimensional incompressible flow. Part I*, *J. Comput. Phys.* **1**, 119–143 (1966), [`doi:10.1016/0021-9991(66)90015-5`](https://doi.org/10.1016/0021-9991(66)90015-5).
7. A. M. Dimits, G. Bateman, M. A. Beer, B. I. Cohen, W. Dorland, G. W. Hammett, C. Kim, J. E. Kinsey et al. (18 authors), *Comparisons and physics basis of tokamak transport models and turbulence simulations*, *Phys. Plasmas* **7**, 969–983 (2000), [`doi:10.1063/1.873896`](https://doi.org/10.1063/1.873896).
8. J. Candy and R. E. Waltz, *Anomalous Transport Scaling in the DIII-D Tokamak Matched by Supercomputer Simulation*, *Phys. Rev. Lett.* **91**, 045001 (2003), [`doi:10.1103/PhysRevLett.91.045001`](https://doi.org/10.1103/PhysRevLett.91.045001).
9. Z. Lin and T. S. Hahm, *Turbulence spreading and transport scaling in global gyrokinetic particle simulations*, *Phys. Plasmas* **11**, 1099–1108 (2004), [`doi:10.1063/1.1647136`](https://doi.org/10.1063/1.1647136).
10. T. S. Hahm, P. H. Diamond, Z. Lin, K. Itoh, and S.-I. Itoh, *Turbulence spreading into the linearly stable zone and transport scaling*, *Plasma Phys. Control. Fusion* **46**, A323–A333 (2004), [`doi:10.1088/0741-3335/46/5A/036`](https://doi.org/10.1088/0741-3335/46/5A/036).
11. X. Garbet, P. Mantica, F. Ryter, G. Cordey, F. Imbeaux, C. Sozzi, A. Manini, E. Asp et al. (11 authors), *Profile stiffness and global confinement*, *Plasma Phys. Control. Fusion* **46**, 1351–1373 (2004), [`doi:10.1088/0741-3335/46/9/002`](https://doi.org/10.1088/0741-3335/46/9/002).
12. Ö. D. Gürcan, P. H. Diamond, T. S. Hahm, and Z. Lin, *Dynamics of turbulence spreading in magnetically confined plasmas*, *Phys. Plasmas* **12**, 032303 (2005), [`doi:10.1063/1.1853385`](https://doi.org/10.1063/1.1853385).
13. R. E. Waltz and J. Candy, *Heuristic theory of nonlocally broken gyro-Bohm scaling*, *Phys. Plasmas* **12**, 072303 (2005), [`doi:10.1063/1.1947467`](https://doi.org/10.1063/1.1947467).
14. Y. Idomura, H. Urano, N. Aiba, and S. Tokuda, *Study of ion turbulent transport and profile formations using global gyrokinetic full-f Vlasov simulation*, *Nuclear Fusion* **49**, 065029 (2009), [`doi:10.1088/0029-5515/49/6/065029`](https://doi.org/10.1088/0029-5515/49/6/065029).
15. Y. Sarazin, V. Grandgirard, J. Abiteboul, S. Allfrey, X. Garbet, Ph. Ghendrih, G. Latu, A. Strugarek et al. (9 authors), *Large scale dynamics in flux driven gyrokinetic turbulence*, *Nuclear Fusion* **50**, 054004 (2010), [`doi:10.1088/0029-5515/50/5/054004`](https://doi.org/10.1088/0029-5515/50/5/054004).
16. G. Dif-Pradalier, P. H. Diamond, V. Grandgirard, Y. Sarazin, J. Abiteboul, X. Garbet, Ph. Ghendrih, A. Strugarek, S. Ku, and C. S. Chang, *On the validity of the local diffusive paradigm in turbulent plasma transport*, *Phys. Rev. E* **82**, 025401 (2010), [`doi:10.1103/PhysRevE.82.025401`](https://doi.org/10.1103/PhysRevE.82.025401).
17. B. F. McMillan, X. Lapillonne, S. Brunner, L. Villard, S. Jolliet, A. Bottino, T. Görler, and F. Jenko, *System Size Effects on Gyrokinetic Turbulence*, *Phys. Rev. Lett.* **105**, 155001 (2010), [`doi:10.1103/PhysRevLett.105.155001`](https://doi.org/10.1103/PhysRevLett.105.155001).
18. T. Görler, X. Lapillonne, S. Brunner, T. Dannert, F. Jenko, F. Merz, and D. Told, *The global version of the gyrokinetic turbulence code GENE*, *J. Comput. Phys.* **230**, 7053–7071 (2011), [`doi:10.1016/j.jcp.2011.05.034`](https://doi.org/10.1016/j.jcp.2011.05.034).
19. G. Dif-Pradalier, G. Hornung, Ph. Ghendrih, Y. Sarazin, F. Clairet, L. Vermare, P. H. Diamond, J. Abiteboul et al. (22 authors), *Finding the Elusive $\mathbf{E} \times \mathbf{B}$ Staircase in Magnetized Plasmas*, *Phys. Rev. Lett.* **114**, 085004 (2015), [`doi:10.1103/PhysRevLett.114.085004`](https://doi.org/10.1103/PhysRevLett.114.085004).
