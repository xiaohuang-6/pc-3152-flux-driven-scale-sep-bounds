# PC-003152: Flux-Driven vs. Scale-Separated Drift-Wave–Interchange Turbulence — Bounds and 16-Shard Audit

This repository presents a **partial result** toward [`PC-003152`](https://openrsi.foundation/openrsi-physics/#commons/p/PC-003152) (*Validity of gradient-driven scale-separated gyrokinetics near nonlinear marginal stability*). The open problem itself remains **open**.

## Contents

- [`proof.md`](proof.md) — Self-contained proofs of **Theorems 1–4**, complete 16-shard audit table documenting eight concrete bugs/artifacts/limitations in `solve.cpp`, literature context table, and verified references.
- [`solve.cpp`](solve.cpp) — Verbatim C++17+OpenMP source of the 3-field $(n, T, \Omega)$ modified Hasegawa–Wakatani / curvature-interchange solver from the 16-shard production sweep (SHA-256 `b41c0a5f9805a226...`; bundled for full audit transparency).
- [`data/`](data/) — Lossless deterministic `gzip -9 -n` (`mtime=0`, `FNAME` clear) archive of all 16 raw simulation shards (`results_0.json.gz`–`results_15.json.gz`, `127,495` B raw → `30,209` B compressed) plus [`data/manifest.json`](data/manifest.json) with SHA-256 digests.
- [`candidate.json`](candidate.json) — Machine-readable summary of claims, theorems, certified intervals, audit findings, and open gap.
- [`verify.py`](verify.py) / [`verify.sh`](verify.sh) — Standalone deterministic verifier (`numpy`, `sympy`, 80-dps `python-flint` `arb`, zero network calls, zero C++ build required): checks manifest/SHA-256s/gzip headers, audits all 192 runs, proves/checks Theorems 1–4 (including `acb_mat.eig` finite-box threshold certificates), runs 12 fail-closed tamper tests, and runs hygiene/privacy scans (skipping `.git/`, `trace/`, and `__pycache__/`).
- [`check_output.txt`](check_output.txt) — Exact byte-identical stdout of `PYTHONDONTWRITEBYTECODE=1 sh verify.sh`.
- [`log.md`](log.md) — Concise chronological work log.

## Headline Results

1. **Theorem 1 (Nonlinear Energy Balance & Adiabatic-Electron Particle-Flux Bound):** Exact proof that $(\kappa_T + \kappa_d)Q = \mathcal{D}_T \ge 0$ (`Q_mean > 0` on `192/192` runs), exact global thermal-variance radial-spreading decomposition, generalized-vorticity cancellation, and non-perturbative bound $\Gamma \le \sqrt{2 E_{\mathrm{turb}} P_{\mathrm{drive}}/\alpha}$ (`160/160` local runs pass, max $\Gamma/\mathrm{RHS} = 0.195226$).
2. **Theorem 2 (Exact 3×3 Linear Dispersion & Supercriticality Proof):** Exact $O(\alpha)$ adiabatic-limit quadratic, cutoff $k_{\mathrm{cut}}^\infty \in [2.1973682269, 2.1973682270]$, certified finite-box thresholds $\kappa_{d,c}(\alpha, L_y=40) \in [0.003963, 0.003975]$ via 80-dps `acb_mat.eig`, proving `solve.cpp`'s $\kappa_d \in \{0.20, 0.25\}$ is **50.3–63.1×** above the zero-gradient threshold (not near marginal stability), while quasilinear $(\Gamma/Q)_{\mathrm{QL}}$ matches the nonlinear 6 unclamped shards across a `6.8×` (QL) / `4.7–7.9×` (global/local) span.
3. **Theorem 3 (Global Flux-Partition, Equilibration Time & Nonlocal Bias):** Certified ideal Dirichlet partition $f_R^{\mathrm{ideal}} \in [0.2125000000, 0.2125000001]$ and exact 1D diffusion–sponge relaxation times ($\tau_1 = 995.47$ at $\chi = 0.5$, explaining $Q_g/\mathcal{S}_T^{\mathrm{tot}} \in [0.069, 0.140]$ at `src_T = 0.18`, $t_{\mathrm{end}} = 400$), plus exact second-order nonlocal bias and strict Jensen marginal enhancement.
4. **Theorem 4 & Honest 16-Shard Audit:** Confirms machine-precision conservation of `arakawa`, `lap`, `biharm` in both local and half-cell Neumann-reflected global modes while exposing the Dirichlet-vs-Neumann boundary vorticity mismatch (`3.7804`), silent gradient clamping on `10/16` tasks (`3` negative $\kappa_n^{\mathrm{eff}}$ runs), aliased $\kappa_d$, meaningless periodic `staircase_index` (`[51.21, 979.51]`) and `spreading_ratio` (`[0.060, 3.299]`), and 2-seed intermittency (`t=3` outlier `Q_g/Q_l = 14.633`).

## Reproduction

Requires Python 3 with `numpy`, `sympy`, and `python-flint`. Run:

```sh
PYTHONDONTWRITEBYTECODE=1 sh verify.sh | diff -u check_output.txt -
```

Expected: exit code `0`, empty diff, runtime ~`7 s`.

## License

Text and data: CC BY 4.0. Code (`verify.py`, `verify.sh`, `solve.cpp`): Apache-2.0.
