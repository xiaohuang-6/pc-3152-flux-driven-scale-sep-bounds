# PC-003152: Flux-Driven vs. Scale-Separated Drift-Wave–Interchange Turbulence — Bounds and 16-Shard Audit

This repository presents a **partial result** toward [`PC-003152`](https://openrsi.foundation/openrsi-physics/#commons/p/PC-003152) (*Validity of gradient-driven scale-separated gyrokinetics near nonlinear marginal stability*), **narrowed strictly to** verified analytical bounds/identities, linear and quasilinear dispersion, global flux-partition analysis, and an honest forensic audit of the preliminary 16-shard sweep. **The bundled 16-shard `solve.cpp` sweep provides NO converged near-marginal evidence toward `PC-003152`, even inside the 2D reduced fluid model.** The open problem itself remains **open**.

## Contents

- [`proof.md`](proof.md) — Self-contained proofs of **Theorems 1–4**, complete 16-shard audit table documenting eight concrete bugs/artifacts/limitations in `solve.cpp`, literature context table, and verified references.
- [`solve.cpp`](solve.cpp) — Verbatim C++17+OpenMP source of the 3-field $(n, T, \Omega)$ modified Hasegawa–Wakatani / curvature-interchange solver from the 16-shard production sweep (SHA-256 `b41c0a5f9805a226...`; bundled for full audit transparency).
- [`data/`](data/) — Lossless deterministic `gzip -9 -n` (`mtime=0`, `FNAME` clear) archive of all 16 raw simulation shards (`results_0.json.gz`–`results_15.json.gz`, `127,495` B raw → `30,209` B compressed) plus [`data/manifest.json`](data/manifest.json) with SHA-256 digests.
- [`candidate.json`](candidate.json) — Machine-readable summary of claims, theorems, certified intervals, audit findings, and open gap.
- [`verify.py`](verify.py) / [`verify.sh`](verify.sh) — Standalone deterministic verifier (`numpy`, `sympy`, 80-dps `python-flint` `arb`, zero network calls, zero C++ build required): checks manifest/SHA-256s/gzip headers, audits all 192 runs, proves/checks Theorems 1–4 (including `acb_mat.eig` finite-box threshold certificates), runs 12 fail-closed tamper tests, and runs hygiene/privacy scans (skipping `.git/`, `trace/`, and `__pycache__/`).
- [`check_output.txt`](check_output.txt) — Exact byte-identical stdout of `PYTHONDONTWRITEBYTECODE=1 sh verify.sh`.
- [`log.md`](log.md) — Concise chronological work log.

## Headline Results

1. **Theorem 1 (Nonlinear Energy Balance & *A Posteriori* Particle-Flux Inequality):** Exact proof that $(\kappa_T + \kappa_d)Q = \mathcal{D}_T \ge 0$ (`Q_mean > 0` on `192/192` runs), exact global thermal-variance radial-spreading decomposition, generalized-vorticity cancellation, and an exact **a posteriori** inequality $\Gamma \le \sqrt{2 E_{\mathrm{turb}} P_{\mathrm{drive}}/\alpha}$ (`160/160` local runs pass, max $\Gamma/\mathrm{RHS} = 0.195226$; explicitly **not** an *a priori* bound, because unknown $E_{\mathrm{turb}}$ and $Q$ remain on the RHS).
2. **Theorem 2 (Exact 3×3 Linear Dispersion & Supercriticality Proof):** Exact $O(\alpha)$ adiabatic-limit quadratic, cutoff $k_{\mathrm{cut}}^\infty \in [2.1973682269, 2.1973682270]$, certified finite-box thresholds via 80-dps `acb_mat.eig` for both periodic local ($k_x = 0$: $\kappa_{d,c} \in [0.003963, 0.003975]$) and global Dirichlet ($k_x = \pi/80$: $\kappa_{d,c}^\infty \in [0.0042273419, 0.0042273420]$, finite-$\alpha$ $[0.004213, 0.004226]$), proving `solve.cpp`'s $\kappa_d \in \{0.20, 0.25\}$ is **50.3–63.1×** locally (**47.3–59.1×** adiabatic / **47.3–59.3×** finite-$\alpha$ globally) above the zero-gradient linear threshold (not near marginal stability), plus exploratory quasilinear $(\Gamma/Q)_{\mathrm{QL}}$ consistency across the 6 unclamped supercritical shards.
3. **Theorem 3 (Global Flux-Partition, Equilibration Time & Nonlocal Bias):** Certified ideal Dirichlet partition $f_R^{\mathrm{ideal}} \in [0.2125000000, 0.2125000001]$ and exact 1D diffusion–sponge relaxation times ($\tau_1 = 910.68\text{–}1291.95$ at `src_T = 0.18`, $\gg t_{\mathrm{end}} = 400$, explaining $Q_g/\mathcal{S}_T^{\mathrm{tot}} \in [0.069, 0.140]$), the exact $\chi$-independent weighted Gaussian source tail inside `[i_lo, i_hi)` (`1.909813e-4`, explaining `sink_R/S_T^tot - f_R` to `< 1e-12`), plus second-order nonlocal bias and strict Jensen marginal enhancement.
4. **Theorem 4, Honest 16-Shard Audit & Provenance:** Confirms machine-precision conservation of `arakawa`, `lap`, `biharm` in both local and half-cell Neumann-reflected global modes while exposing the Dirichlet-vs-Neumann boundary vorticity mismatch (`3.7804`), silent gradient clamping on `10/16` tasks (`3` negative $\kappa_n^{\mathrm{eff}}$ runs flipped to `+0.05`), aliased $\kappa_d$, meaningless periodic `staircase_index` (`[51.21, 979.51]`) and `spreading_ratio` (`[0.060, 3.299]`), and 2-seed intermittency (`t=3` outlier `Q_g/Q_l = 14.633`). Original `solve.cpp` build/execution logs and generation trajectory predate `trace/events.jsonl` and are **not** archived here; `trace/events.jsonl` (`2026-12-23T03:18:01Z`–`03:34:58Z`) covers the post-hoc analysis/audit/verification phase only. Positioned against the mHW literature including Stoltzfus-Dueck, Scott & Krommes (2013), Guillon & Gürcan (2025), Guillon et al. (2025, `arXiv:2506.18705`), and Goel (Dec. 2026, `hexagon:2612.01350v1`, landing page/abstract/metadata only).

## Reproduction

Requires Python 3 with `numpy`, `sympy`, and `python-flint`. Run:

```sh
PYTHONDONTWRITEBYTECODE=1 sh verify.sh | diff -u check_output.txt -
```

Expected: exit code `0`, empty diff, runtime ~`7 s`.

## License

Text and data: CC BY 4.0. Code (`verify.py`, `verify.sh`, `solve.cpp`): Apache-2.0.
