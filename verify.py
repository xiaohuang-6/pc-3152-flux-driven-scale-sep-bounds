#!/usr/bin/env python3
"""Standalone deterministic verifier for PC-003152 partial result.

Checks:
  1. On-disk SHA-256 integrity and deterministic gzip -9 -n headers (mtime=0,
     FNAME clear) of solve.cpp and all 16 raw simulation shards in data/.
  2. Full semantic audit of all 192 runs (32 global, 160 local) across 16 shards:
     parameter matrix, summary recomputation, 10 gradient-clamped tasks (incl.
     3 negative global kappa_n_eff runs), 6 genuinely matched tasks, local
     staircase_index/spreading_ratio artifacts, zonal_frac suppression,
     stiffness log-log fits, and seed-to-seed variance.
  3. Theorem 1 (Exact nonlinear energy balance, thermal positivity, and
     adiabatic-electron particle-flux bound): sympy verification of PDE inner
     products (thermal balance, total energy balance, generalized vorticity
     cancellation, global variance-spreading decomposition) plus exact check of
     Theorem 1A (Q > 0 on 192/192 runs) and Theorem 1B (Gamma <= sqrt(2 E_turb
     P_drive / alpha) and explicit quadratic solution on 160/160 local runs).
  4. Theorem 2 (Exact 3x3 linear dispersion, adiabatic limit, zero-gradient
     supercriticality, and quasilinear G/Q): sympy cubic and O(alpha) quadratic
     derivation, 80-dps python-flint arb certified outward-rounded brackets for
     k_cut^inf, kd_c^inf(pi/20), finite-box kd_c(alpha, kn=kT=0) via acb_mat.eig,
     zero-gradient peak growth rates (continuous & discrete modified-k),
     unclamped matched (G/Q)_QL vs nonlinear shard G/Q, and O(1/alpha) scaling.
  5. Theorem 3 (Global flux balance, 1D diffusion-sponge partition, relaxation
     timescale, and second-order nonlocal bias): sympy Taylor expansion and
     Jensen convexity check, 80-dps arb brackets for the Gaussian source integral
     and ideal Dirichlet partition, and exact discrete 1D diffusion-sponge BVP
     f_R and fundamental decay time tau_1 = 1/lambda_1 compared against all 16
     global shards.
  6. Theorem 4 (Discrete operator and static-source audit of solve.cpp):
     reproduces arakawa, lap, biharm, and solve_poisson (2D FFT & Thomas-x) on
     a 32x32 grid, confirming machine-precision conservation in both local and
     Neumann-reflected global operators while quantifying the exact Dirichlet-
     vs-Neumann boundary vorticity mismatch at i=0, nx-1, plus static checks.
  7. 12 non-tautological fail-closed tamper tests calling real verifier paths.
  8. Hygiene and privacy scan across all working files (incl. decompressed
     .json.gz payloads) using irreversible SHA-256 digests only, skipping
     .git/, trace/, and __pycache__/.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import re
import shutil
import tempfile
from pathlib import Path

import flint
import numpy as np
import sympy as sp

FLINT_DPS = 80
flint.ctx.dps = FLINT_DPS

REPO_ROOT = Path(__file__).resolve().parent

# Irreversible SHA-256 digests of forbidden lowercase environment, account,
# path, facility, scheduler, system, and job-identifier tokens.
FORBIDDEN_SHA256 = frozenset({
    "8c539ae423530aada3e6c95a75a97b23d1fe4e357258ac23de4fefb37136a24d",
    "b38a2e299618bbe51a6507a51941f8e13413cf7eee1b14ce49287c965c858396",
    "2c39f415bd606dce865ae476aa12f68d3333380135639dfb39b9a38aa3624c97",
    "031427247429a4d6d63296efba17ddeb79ab80db910c3523dabadb113a2d006b",
    "f1e6f1bdb7f90cc5e48ee85f794aaae09ca3dfa515712ec9055bb59905c1e7a0",
    "2cc974af6afc822c42a4e914df05c697348b80420941f6b27561b2bf688587b7",
    "a4085f1c07d01a998df30bc7dbc18e0c8de607a3aaf41002e7a5fdcff758d196",
    "57a4674dc1e772291c45d703d128ad13011e4dd769b1a756fea107431072de8a",
    "7d8f4efd71c08133a8c332b4dd3c9bbe0dc7cf9ec55351eb2cd9536ffb7dee8f",
    "2ca9126fd53aff231da777a562ad351b0186ab695cc5bd5ad4e8d04a1a43b542",
    "d185a63d4ca9a1d44b0fc345fab509d15e337f0f57901a4c4974866d92203a85",
    "32119eab4ae12e0d57c43006c8bd38f6fc2ca3885b7ca8432dd15fb2046d927a",
    "aadc3d32f3ea7e6f9d8acc82adb55045cf5556cce176cd1c020cf1c3fa8e1c41",
})

GENERIC_PRIVACY_REGEXES = [
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("uuid", re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)),
    ("node_host", re.compile(r"\b(?:n" + r"id\d{3,}|log" + r"in\d+)\b", re.I)),
]

DRAFT_MARKER_PATTERNS = [
    ("TO" + "DO", re.compile(r"\b" + "TO" + "DO" + r"\b")),
    ("FIX" + "ME", re.compile(r"\b" + "FIX" + "ME" + r"\b")),
    ("T" + "BD", re.compile(r"\b" + "T" + "BD" + r"\b")),
    ("COMMIT_PLACEHOLDER", re.compile("<COMMIT_" + "SHA>")),
    ("TRACE_PLACEHOLDER", re.compile("<TRACE_" + "ROWS>")),
]

ALPHAS = [0.2, 0.5, 1.0, 2.0]
SRCS = [0.015, 0.04, 0.09, 0.18]
MULTS = [0.5, 0.8, 1.0, 1.25, 1.6]
D_DIFF = 0.025
NU4 = 5.0e-5
LX_G = 80.0
LX_L = 40.0
LY = 40.0
NX_G = 512
NY_G = 256
NX_L = 256
NY_L = 256


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def arb_floor_str(x: flint.arb, digits: int) -> str:
    """Certified outward-rounded decimal floor: returned_val <= x."""
    flint.ctx.dps = FLINT_DPS
    scale = flint.arb(10) ** digits
    y = x * scale
    if not y.is_finite():
        raise ValueError("Non-finite arb value in arb_floor_str")
    k = int(flint.arb(y.lower()).floor().unique_fmpz())
    while not (flint.arb(k) <= y):
        k -= 1
    while flint.arb(k + 1) <= y:
        k += 1
    sgn = "-" if k < 0 else ""
    ak = abs(k)
    s = f"{ak:0{digits + 1}d}"
    return f"{sgn}{s[:-digits]}.{s[-digits:]}"


def arb_ceil_str(x: flint.arb, digits: int) -> str:
    """Certified outward-rounded decimal ceiling: returned_val >= x."""
    flint.ctx.dps = FLINT_DPS
    scale = flint.arb(10) ** digits
    y = x * scale
    if not y.is_finite():
        raise ValueError("Non-finite arb value in arb_ceil_str")
    k = int(flint.arb(y.upper()).ceil().unique_fmpz())
    while not (flint.arb(k) >= y):
        k += 1
    while flint.arb(k - 1) >= y:
        k -= 1
    sgn = "-" if k < 0 else ""
    ak = abs(k)
    s = f"{ak:0{digits + 1}d}"
    return f"{sgn}{s[:-digits]}.{s[-digits:]}"


def assert_encloses_arb(x: flint.arb, lo_str: str, hi_str: str, label: str) -> None:
    """Fail-closed check that rational interval [lo_str, hi_str] encloses arb ball x."""
    lo = flint.arb(flint.fmpq(lo_str)) if "/" in lo_str else flint.arb(lo_str)
    hi = flint.arb(flint.fmpq(hi_str)) if "/" in hi_str else flint.arb(hi_str)
    # Parse decimal strings exactly via fmpq to avoid binary rounding ambiguity.
    def exact_dec(s: str) -> flint.arb:
        s = s.strip()
        neg = s.startswith("-")
        if neg:
            s = s[1:]
        if "." in s:
            ip, fp = s.split(".")
            q = flint.fmpq(int(ip + fp), 10 ** len(fp))
        else:
            q = flint.fmpq(int(s), 1)
        return flint.arb(-q if neg else q)

    lo_e = exact_dec(lo_str)
    hi_e = exact_dec(hi_str)
    if not (lo_e <= x and x <= hi_e):
        raise ValueError(f"Interval [{lo_str}, {hi_str}] does not enclose {label} = {x}")


# ------------------------- 1. Manifest & Shards -------------------------
def verify_manifest_and_shards(root: Path) -> tuple[dict, list[dict]]:
    manifest_path = root / "data" / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("Missing data/manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("problem_id") != "PC-003152" or manifest.get("num_shards") != 16:
        raise ValueError("Unexpected manifest header")

    solve_bytes = (root / manifest["solve_cpp"]["name"]).read_bytes()
    if len(solve_bytes) != manifest["solve_cpp"]["bytes"]:
        raise ValueError("solve.cpp byte-size mismatch")
    if sha256_bytes(solve_bytes) != manifest["solve_cpp"]["sha256"]:
        raise ValueError("solve.cpp SHA-256 mismatch")

    shards: list[dict] = []
    raw_total = 0
    gz_total = 0
    if len(manifest["shards"]) != 16:
        raise ValueError("Expected 16 shards in manifest")
    for idx, entry in enumerate(manifest["shards"]):
        if entry["task_id"] != idx:
            raise ValueError(f"Unexpected task_id order: {entry['task_id']} != {idx}")
        gz_path = root / "data" / entry["gz_name"]
        gz_bytes = gz_path.read_bytes()
        if len(gz_bytes) < 18 or gz_bytes[:2] != b"\x1f\x8b":
            raise ValueError(f"{entry['gz_name']}: invalid gzip magic")
        if gz_bytes[4:8] != b"\x00\x00\x00\x00":
            raise ValueError(f"{entry['gz_name']}: non-zero gzip mtime header")
        if (gz_bytes[3] & 0x08) != 0:
            raise ValueError(f"{entry['gz_name']}: gzip FNAME flag is set")
        if len(gz_bytes) != entry["gz_bytes"]:
            raise ValueError(f"{entry['gz_name']}: compressed size mismatch")
        if sha256_bytes(gz_bytes) != entry["gz_sha256"]:
            raise ValueError(f"{entry['gz_name']}: compressed SHA-256 mismatch")
        raw_bytes = gzip.decompress(gz_bytes)
        if len(raw_bytes) != entry["raw_bytes"]:
            raise ValueError(f"{entry['gz_name']}: decompressed size mismatch")
        if sha256_bytes(raw_bytes) != entry["raw_sha256"]:
            raise ValueError(f"{entry['gz_name']}: decompressed SHA-256 mismatch")
        raw_total += len(raw_bytes)
        gz_total += len(gz_bytes)
        shards.append(json.loads(raw_bytes.decode("utf-8")))

    if raw_total != manifest["total_raw_bytes"] or gz_total != manifest["total_gz_bytes"]:
        raise ValueError("Total byte-count mismatch in manifest")
    return manifest, shards


# ------------------------- 2. Full 16-Shard Audit -------------------------
def audit_shards(shards: list[dict]) -> dict:
    if len(shards) != 16:
        raise ValueError(f"Expected 16 shards, got {len(shards)}")

    max_err = {k: 0.0 for k in ["kn", "kT", "Qg", "Gg", "Ql", "Gl", "rQ", "rG"]}
    clamped_tasks: list[int] = []
    unclamped_tasks: list[int] = []
    neg_kn_runs: list[tuple[int, str]] = []
    total_runs = 0
    global_runs = 0
    local_runs = 0
    total_node_sec = 0.0
    zf_loc_gt_glob = 0
    zf_loc_gt_glob_uncl = 0
    gq_by_alpha: dict[float, dict[str, list[float]]] = {
        a: {"global": [], "local": []} for a in ALPHAS
    }
    stiffness_rows: list[dict] = []
    task_rows: list[dict] = []
    local_stair_min = float("inf")
    local_stair_max = float("-inf")
    local_spr_min = float("inf")
    local_spr_max = float("-inf")

    for tid, d in enumerate(shards):
        if d.get("problem") != "PC-003152" or d.get("task_id") != tid:
            raise ValueError(f"Bad shard header for task {tid}")
        if d.get("smoke") is not False:
            raise ValueError(f"Task {tid} is marked smoke=true")
        total_node_sec += float(d["elapsed_sec"])

        ia = (tid // 4) % 4
        isrc = tid % 4
        exp_a = ALPHAS[ia]
        exp_sT = SRCS[isrc]
        exp_kd = 0.20 + 0.05 * (tid % 2)
        pr = d["params"]
        if (abs(pr["alpha"] - exp_a) > 1e-12 or abs(pr["src_T"] - exp_sT) > 1e-12
                or abs(pr["src_n"] - 0.5 * exp_sT) > 1e-12 or abs(pr["kappa_d"] - exp_kd) > 1e-12):
            raise ValueError(f"Task {tid} parameter matrix mismatch: {pr}")

        runs = d["runs"]
        if len(runs) != 12:
            raise ValueError(f"Task {tid}: expected 12 runs, got {len(runs)}")
        gr = [r for r in runs if r["global_mode"]]
        lr = [r for r in runs if not r["global_mode"]]
        if len(gr) != 2 or len(lr) != 10:
            raise ValueError(f"Task {tid}: expected 2 global + 10 local runs")

        total_runs += len(runs)
        global_runs += len(gr)
        local_runs += len(lr)

        for r in runs:
            if r["blew_up"]:
                raise ValueError(f"Task {tid} {r['label']}: unexpected blow-up")
            if abs(r["alpha"] - exp_a) > 1e-12 or abs(r["kappa_d"] - exp_kd) > 1e-12:
                raise ValueError(f"Task {tid} {r['label']}: param mismatch")
            if r["global_mode"]:
                if r["nx"] != NX_G or r["ny"] != NY_G or r["n_samples"] != 1201:
                    raise ValueError(f"Task {tid} {r['label']}: global grid/sample mismatch")
                if r["kappa_n_eff"] < 0:
                    neg_kn_runs.append((tid, r["label"]))
                gq_by_alpha[exp_a]["global"].append(r["G_mean"] / r["Q_mean"])
            else:
                if r["nx"] != NX_L or r["ny"] != NY_L or r["n_samples"] != 901:
                    raise ValueError(f"Task {tid} {r['label']}: local grid/sample mismatch")
                local_stair_min = min(local_stair_min, r["staircase_index"])
                local_stair_max = max(local_stair_max, r["staircase_index"])
                local_spr_min = min(local_spr_min, r["spreading_ratio"])
                local_spr_max = max(local_spr_max, r["spreading_ratio"])
                gq_by_alpha[exp_a]["local"].append(r["G_mean"] / r["Q_mean"])

        kn_avg = 0.5 * (gr[0]["kappa_n_eff"] + gr[1]["kappa_n_eff"])
        kT_avg = 0.5 * (gr[0]["kappa_T_eff"] + gr[1]["kappa_T_eff"])
        Qg_avg = 0.5 * (gr[0]["Q_mean"] + gr[1]["Q_mean"])
        Gg_avg = 0.5 * (gr[0]["G_mean"] + gr[1]["G_mean"])

        m2 = [r for r in lr if r["label"].startswith("local_m2_")]
        if len(m2) != 2:
            raise ValueError(f"Task {tid}: missing local_m2_ pair")
        Ql_m = 0.5 * (m2[0]["Q_mean"] + m2[1]["Q_mean"])
        Gl_m = 0.5 * (m2[0]["G_mean"] + m2[1]["G_mean"])
        rQ = Qg_avg / Ql_m
        rG = Gg_avg / Gl_m

        s = d["summary"]
        checks = [
            ("kn", kn_avg, s["kappa_n_eff_global"], 1e-6),
            ("kT", kT_avg, s["kappa_T_eff_global"], 1e-6),
            ("Qg", Qg_avg, s["Q_global_mean"], 1e-6),
            ("Gg", Gg_avg, s["G_global_mean"], 1e-6),
            ("Ql", Ql_m, s["Q_local_matched"], 1e-6),
            ("Gl", Gl_m, s["G_local_matched"], 1e-6),
            ("rQ", rQ, s["flux_ratio_Q"], 2e-6),
            ("rG", rG, s["flux_ratio_G"], 2e-6),
        ]
        for key, calc, stored, tol in checks:
            err = abs(calc - stored)
            max_err[key] = max(max_err[key], err)
            if err > tol:
                raise ValueError(f"Task {tid} summary.{key} mismatch: calc={calc} stored={stored} err={err}")

        # Verify exact gradient clamping rule from solve.cpp lines 738-739 & 754-755.
        kn_base = max(0.05, abs(s["kappa_n_eff_global"]))
        kT_base = max(0.10, abs(s["kappa_T_eff_global"]))
        for im, m in enumerate(MULTS):
            rs = [r for r in lr if r["label"].startswith(f"local_m{im}_")]
            if len(rs) != 2:
                raise ValueError(f"Task {tid}: missing multiplier {im} pair")
            for r in rs:
                if abs(r["kappa_n_in"] - m * kn_base) > 2e-6:
                    raise ValueError(f"Task {tid} {r['label']}: kappa_n_in mismatch vs m*kn_base")
                if abs(r["kappa_T_in"] - m * kT_base) > 2e-6:
                    raise ValueError(f"Task {tid} {r['label']}: kappa_T_in mismatch vs m*kT_base")

        is_clamped = (
            abs(m2[0]["kappa_n_in"] - s["kappa_n_eff_global"]) > 1e-6
            or abs(m2[0]["kappa_T_in"] - s["kappa_T_eff_global"]) > 1e-6
        )
        if is_clamped:
            clamped_tasks.append(tid)
        else:
            unclamped_tasks.append(tid)

        zf_g = 0.5 * (gr[0]["zonal_frac"] + gr[1]["zonal_frac"])
        zf_l = 0.5 * (m2[0]["zonal_frac"] + m2[1]["zonal_frac"])
        if zf_l > zf_g:
            zf_loc_gt_glob += 1
            if not is_clamped:
                zf_loc_gt_glob_uncl += 1

        # Log-log local stiffness fits.
        qs_m = [0.5 * sum(r["Q_mean"] for r in lr if r["label"].startswith(f"local_m{im}_")) for im in range(5)]
        gs_m = [0.5 * sum(r["G_mean"] for r in lr if r["label"].startswith(f"local_m{im}_")) for im in range(5)]
        lm = np.log(np.array(MULTS))
        lq = np.log(np.array(qs_m))
        lg = np.log(np.array(gs_m))
        bq, iq = np.polyfit(lm, lq, 1)
        bg, ig = np.polyfit(lm, lg, 1)
        r2_q = 1.0 - float(np.sum((lq - (bq * lm + iq)) ** 2) / np.sum((lq - np.mean(lq)) ** 2))
        r2_g = 1.0 - float(np.sum((lg - (bg * lm + ig)) ** 2) / np.sum((lg - np.mean(lg)) ** 2))

        stiffness_rows.append({
            "task_id": tid, "alpha": exp_a, "src_T": exp_sT, "kappa_d": exp_kd,
            "clamped": is_clamped, "rQ": rQ, "rG": rG,
            "beta_Q": float(bq), "r2_Q": r2_q, "beta_G": float(bg), "r2_G": r2_g,
        })
        task_rows.append({
            "task_id": tid, "alpha": exp_a, "src_T": exp_sT, "kappa_d": exp_kd,
            "clamped": is_clamped, "kn_eff": kn_avg, "kT_eff": kT_avg,
            "Qg": Qg_avg, "Ql": Ql_m, "rQ": rQ, "Gg": Gg_avg, "Gl": Gl_m, "rG": rG,
            "zf_g": zf_g, "zf_l": zf_l,
            "wE_g": 0.5 * (gr[0]["max_omega_E"] + gr[1]["max_omega_E"]),
        })

    if unclamped_tasks != [2, 3, 6, 7, 11, 15]:
        raise ValueError(f"Unexpected unclamped task set: {unclamped_tasks}")
    if len(clamped_tasks) != 10:
        raise ValueError(f"Expected 10 clamped tasks, got {len(clamped_tasks)}")

    uncl_rQ = [r["rQ"] for r in task_rows if not r["clamped"]]
    uncl_rG = [r["rG"] for r in task_rows if not r["clamped"]]
    gq_means = {
        a: {
            "global": float(np.mean(gq_by_alpha[a]["global"])),
            "local": float(np.mean(gq_by_alpha[a]["local"])),
        }
        for a in ALPHAS
    }
    return {
        "total_runs": total_runs,
        "global_runs": global_runs,
        "local_runs": local_runs,
        "total_node_sec": total_node_sec,
        "max_err": max_err,
        "clamped_tasks": clamped_tasks,
        "unclamped_tasks": unclamped_tasks,
        "neg_kn_runs": neg_kn_runs,
        "zf_loc_gt_glob": zf_loc_gt_glob,
        "zf_loc_gt_glob_uncl": zf_loc_gt_glob_uncl,
        "local_stair_range": (local_stair_min, local_stair_max),
        "local_spr_range": (local_spr_min, local_spr_max),
        "uncl_rQ_median": float(np.median(uncl_rQ)),
        "uncl_rQ_range": (float(min(uncl_rQ)), float(max(uncl_rQ))),
        "uncl_rG_median": float(np.median(uncl_rG)),
        "uncl_rG_range": (float(min(uncl_rG)), float(max(uncl_rG))),
        "gq_means": gq_means,
        "stiffness_rows": stiffness_rows,
        "task_rows": task_rows,
    }


# ------------------------- 3. Theorem 1 -------------------------
def check_theorem_1_thermal_positivity(shards: list[dict]) -> int:
    count = 0
    for d in shards:
        for r in d["runs"]:
            if not (r["Q_mean"] > 0.0):
                raise ValueError(f"Theorem 1A violation: Q_mean={r['Q_mean']} in task {d['task_id']} {r['label']}")
            count += 1
    return count


def check_theorem_1b_on_runs(shards: list[dict]) -> dict:
    """Checks exact Cauchy-Schwarz adiabatic-electron particle-flux bound on all 160 local runs.

    For every statistically steady local state:
        Gamma <= sqrt(2 * E_turb * P_drive / alpha),
    where P_drive = (kappa_n + 2*kappa_d)*Gamma + (kappa_T + 2*kappa_d)*Q.
    Equivalently, solving the quadratic in Gamma for c_n = kappa_n + 2*kappa_d > 0:
        Gamma <= (B + sqrt(B^2 + 4*A)) / 2,  A = 2*E_turb*(kT+2*kd)*Q/alpha, B = 2*E_turb*c_n/alpha.
    """
    max_rat = 0.0
    max_case = None
    per_alpha: dict[float, list[float]] = {a: [] for a in ALPHAS}
    checked = 0
    for d in shards:
        for r in d["runs"]:
            if r["global_mode"]:
                continue
            kn = float(r["kappa_n_in"])
            kT = float(r["kappa_T_in"])
            kd = float(r["kappa_d"])
            a = float(r["alpha"])
            G = float(r["G_mean"])
            Q = float(r["Q_mean"])
            Et = float(r["turb_energy"])
            if Et < 0.0 or a <= 0.0:
                raise ValueError("Invalid turb_energy or alpha")
            P = (kn + 2.0 * kd) * G + (kT + 2.0 * kd) * Q
            if P < 0.0:
                raise ValueError(f"Theorem 1A energy drive negative: P={P} in task {d['task_id']} {r['label']}")
            rhs = math.sqrt(2.0 * Et * P / a)
            if abs(G) > rhs:
                raise ValueError(
                    f"Theorem 1B violated in task {d['task_id']} {r['label']}: |G|={abs(G)} > RHS={rhs}"
                )
            # Closed-form quadratic solution check (eliminating G from RHS).
            B = 2.0 * Et * (kn + 2.0 * kd) / a
            A = 2.0 * Et * (kT + 2.0 * kd) * Q / a
            G_cap = 0.5 * (B + math.sqrt(B * B + 4.0 * A))
            if G > G_cap:
                raise ValueError(
                    f"Theorem 1B closed-form cap violated in task {d['task_id']} {r['label']}: G={G} > {G_cap}"
                )
            rat = G / rhs
            per_alpha[a].append(rat)
            if rat > max_rat:
                max_rat = rat
                max_case = (d["task_id"], r["label"], rat)
            checked += 1
    return {
        "checked": checked,
        "max_ratio": max_rat,
        "max_case": max_case,
        "alpha_means": {a: float(np.mean(vs)) for a, vs in per_alpha.items()},
    }


def verify_theorem_1(shards: list[dict]) -> dict:
    # Symbolic verification of the PDE inner-product identities via integration by parts.
    alpha, kd, kn, kT = sp.symbols("alpha kd kn kT", positive=True)
    n_phi_diff2, G, Q, D_n, D_T, D_om, D_T_only = sp.symbols(
        "n_phi_diff2 G Q D_n D_T D_om D_T_only", real=True
    )
    # Using <n, coup> + <-phi, coup> = -alpha * <(phi - n)^2>
    nt, pt = sp.symbols("nt pt", real=True)
    coup = alpha * (pt - nt)
    if sp.expand(nt * coup - pt * coup + alpha * (pt - nt) ** 2) != 0:
        raise ValueError("SymPy coupling dissipation identity failed")
    # Exact generalized vorticity zeta = om - n RHS identity (rom - rn):
    J_om, J_n, phi_y, n_y, T_y = sp.symbols("J_om J_n phi_y n_y T_y", real=True)
    lap_om, lap_n, bi_om, bi_n, Sn, sig, om_s, n_s = sp.symbols(
        "lap_om lap_n bi_om bi_n Sn sig om_s n_s", real=True
    )
    Dn_s, mu_s, nu4_s = sp.symbols("Dn_s mu_s nu4_s", positive=True)
    rn_sym = -J_n - kn * phi_y + coup - kd * (phi_y - n_y) + Dn_s * lap_n - nu4_s * bi_n + Sn - sig * n_s
    rom_sym = -J_om + coup - kd * (n_y + T_y) + mu_s * lap_om - nu4_s * bi_om - sig * om_s
    expected_zeta = (
        -(J_om - J_n) + kn * phi_y - kd * (2 * n_y + T_y - phi_y)
        + mu_s * lap_om - Dn_s * lap_n - nu4_s * (bi_om - bi_n) - Sn - sig * (om_s - n_s)
    )
    if sp.expand(rom_sym - rn_sym - expected_zeta) != 0:
        raise ValueError("Generalized vorticity (rom - rn) identity failed")
    # Exact quadratic identity for Theorem 1B closed-form cap:
    A, B, g = sp.symbols("A B g", positive=True)
    g_root = (B + sp.sqrt(B ** 2 + 4 * A)) / 2
    if sp.simplify(g_root ** 2 - B * g_root - A) != 0:
        raise ValueError("Theorem 1B quadratic root identity failed")
    # Symbolic global radial variance decomposition:
    # -(Tbar + Tt)*d_x(vx*Tbar) projection onto Tt yields (-d_x Tbar)*Tt*vx - (1/2)*d_x(vx*Tt^2).
    Tb, Tt, vx, Tb_x, Tt_x, vx_x = sp.symbols("Tb Tt vx Tb_x Tt_x vx_x")
    # For incompressible flow, adv = d_x(vx*(Tb+Tt)) + d_y(vy*(Tb+Tt)).
    # Its radial-x part times Tt is Tt*(vx_x*Tb + vx*Tb_x + vx_x*Tt + vx*Tt_x).
    # Subtracting (1/2)*d_x(vx*Tt^2) + Tt*vx*Tb_x leaves (1/2)*vx_x*Tt^2 + Tt*vx_x*Tb,
    # whose y-mean cancels against the y-derivative part by div v = 0.
    lhs_x = Tt * (vx_x * Tb + vx * Tb_x + vx_x * Tt + vx * Tt_x)
    rhs_x = Tt * vx * Tb_x + sp.Rational(1, 2) * (vx_x * Tt ** 2 + 2 * vx * Tt * Tt_x) + sp.Rational(1, 2) * vx_x * Tt ** 2 + Tt * vx_x * Tb
    if sp.expand(lhs_x - rhs_x) != 0:
        raise ValueError("Global variance-spreading decomposition failed")
    # Exact identity verifying quadratic combination of energy balance terms:
    # n*(-kn*py - kd*py) + T*(-kT*py - kd*py) + (-phi)*(-kd*(ny+Ty))
    # after IBP (-phi*ny -> +py*n, -phi*Ty -> +py*T) and vx = -py:
    py, ny, Ty, nvx, Tvx = sp.symbols("py ny Ty nvx Tvx")
    # Represent <n*(-py)> = G, <T*(-py)> = Q, <(-phi)*(-ny)> = <-phi_y * n> = G, etc.
    drive_expr = (kn + kd) * G + (kT + kd) * Q + kd * (G + Q)
    if sp.expand(drive_expr - ((kn + 2 * kd) * G + (kT + 2 * kd) * Q)) != 0:
        raise ValueError("Total energy drive identity failed")

    # Verify discrete PDE identity directly on random periodic trigonometric fields!
    rng = np.random.default_rng(3152)
    nx, ny = 32, 32
    lx, ly = 40.0, 40.0
    xs = np.linspace(0, lx, nx, endpoint=False)[:, None]
    ys = np.linspace(0, ly, ny, endpoint=False)[None, :]
    kxs = np.fft.fftfreq(nx, d=lx / nx) * 2 * math.pi
    kys = np.fft.fftfreq(ny, d=ly / ny) * 2 * math.pi
    KX, KY = np.meshgrid(kxs, kys, indexing="ij")
    K2 = KX ** 2 + KY ** 2
    # Smooth low-k fields for exact spectral differentiation.
    mask = (np.abs(KX) <= 3 * 2 * math.pi / lx) & (np.abs(KY) <= 3 * 2 * math.pi / ly)
    def rand_field():
        fh = (rng.normal(size=(nx, ny)) + 1j * rng.normal(size=(nx, ny))) * mask
        fh[0, 0] = 0.0
        return np.fft.ifft2(fh).real * 5.0
    n_f, T_f, phi_f = rand_field(), rand_field(), rand_field()
    def dx_(f): return np.fft.ifft2(1j * KX * np.fft.fft2(f)).real
    def dy_(f): return np.fft.ifft2(1j * KY * np.fft.fft2(f)).real
    def lap_(f): return np.fft.ifft2(-K2 * np.fft.fft2(f)).real
    def bi_(f): return np.fft.ifft2((K2 ** 2) * np.fft.fft2(f)).real
    om_f = lap_(phi_f)
    a_v, kd_v, kn_v, kT_v = 1.3, 0.25, 0.17, 0.41
    nt_f = n_f - np.mean(n_f, axis=1, keepdims=True)
    pt_f = phi_f - np.mean(phi_f, axis=1, keepdims=True)
    coup_f = a_v * (pt_f - nt_f)
    def jac(a, b): return dx_(a) * dy_(b) - dy_(a) * dx_(b)
    rn = -jac(phi_f, n_f) - kn_v * dy_(phi_f) + coup_f - kd_v * (dy_(phi_f) - dy_(n_f)) + D_DIFF * lap_(n_f) - NU4 * bi_(n_f)
    rT = -jac(phi_f, T_f) - kT_v * dy_(phi_f) - kd_v * (dy_(phi_f) - dy_(T_f)) + D_DIFF * lap_(T_f) - NU4 * bi_(T_f)
    rom = -jac(phi_f, om_f) + coup_f - kd_v * (dy_(n_f) + dy_(T_f)) + D_DIFF * lap_(om_f) - NU4 * bi_(om_f)
    vx_f = -dy_(phi_f)
    Q_f = float(np.mean(T_f * vx_f))
    G_f = float(np.mean(n_f * vx_f))
    dE_dt = float(np.mean(n_f * rn + T_f * rT - phi_f * rom))
    D_n_v = D_DIFF * float(np.mean(dx_(n_f) ** 2 + dy_(n_f) ** 2)) + NU4 * float(np.mean(lap_(n_f) ** 2))
    D_T_v = D_DIFF * float(np.mean(dx_(T_f) ** 2 + dy_(T_f) ** 2)) + NU4 * float(np.mean(lap_(T_f) ** 2))
    grad_om = float(np.mean(dx_(om_f) ** 2 + dy_(om_f) ** 2))
    D_o_v = D_DIFF * float(np.mean(om_f ** 2)) + NU4 * grad_om
    rhs_E = (kn_v + 2 * kd_v) * G_f + (kT_v + 2 * kd_v) * Q_f - a_v * float(np.mean((pt_f - nt_f) ** 2)) - (D_n_v + D_T_v + D_o_v)
    dT_dt = float(np.mean(T_f * rT))
    rhs_T = (kT_v + kd_v) * Q_f - D_T_v
    e_res = abs(dE_dt - rhs_E)
    t_res = abs(dT_dt - rhs_T)
    if e_res > 1e-13 or t_res > 1e-13:
        raise ValueError(f"Spectral PDE identity residual too large: e_res={e_res}, t_res={t_res}")

    q_pos_count = check_theorem_1_thermal_positivity(shards)
    t1b = check_theorem_1b_on_runs(shards)
    return {
        "spectral_e_res": e_res,
        "spectral_t_res": t_res,
        "q_pos_count": q_pos_count,
        "t1b": t1b,
    }


# ------------------------- 4. Theorem 2 -------------------------
def verify_adiabatic_cutoff_arb(k_cut_sq: flint.arb) -> tuple[str, str]:
    """Verifies exact root k_cut^inf = sqrt(2 + 2*sqrt(2)) of k^4 - 4*k^2 - 4 = 0."""
    val = k_cut_sq ** 2 - 4 * k_cut_sq - 4
    if not val.contains(flint.arb(0)):
        raise ValueError(f"k_cut_sq={k_cut_sq} does not satisfy k^4 - 4*k^2 - 4 = 0 (residual={val})")
    k_cut = k_cut_sq.sqrt()
    return arb_floor_str(k_cut, 10), arb_ceil_str(k_cut, 10)


def linear_matrix_arb(
    a: flint.arb, kd: flint.arb, kn: flint.arb, kT: flint.arb, ky: flint.arb, k2: flint.arb
) -> flint.acb_mat:
    I_c = flint.acb(0, 1)
    D_a = flint.arb(25) / 1000
    nu4_a = flint.arb(5) / 100000
    d_a = D_a * k2 + nu4_a * k2 * k2
    return flint.acb_mat([
        [flint.acb(-a - d_a) + I_c * flint.acb(ky * kd), flint.acb(0), flint.acb(a) - I_c * flint.acb(ky * (kn + kd))],
        [flint.acb(0), flint.acb(-d_a) + I_c * flint.acb(ky * kd), -I_c * flint.acb(ky * (kT + kd))],
        [flint.acb(a / k2) + I_c * flint.acb(ky * kd / k2), I_c * flint.acb(ky * kd / k2), flint.acb(-a / k2 - d_a)],
    ])


def max_real_eig_arb(
    a: flint.arb, kd: flint.arb, kn: flint.arb, kT: flint.arb, ky: flint.arb, k2: flint.arb
) -> flint.arb:
    M = linear_matrix_arb(a, kd, kn, kT, ky, k2)
    eigs = M.eig(multiple=False)
    reals = [e.real for e in eigs]
    best = reals[0]
    for r in reals[1:]:
        if r.lower() > best.lower():
            best = r
    return best


def certify_finite_box_kdc_bracket(
    alpha_rat: flint.fmpq, lo_str: str, hi_str: str, kx_a: flint.arb | None = None
) -> None:
    """Certifies via 80-dps acb_mat.eig that (at kx = kx_a, default 0):
      - at kd = lo_str: ALL integer modes my=1..20 (Ly=40) have strictly negative gamma;
      - at kd = hi_str: mode my=1 (ky=pi/20) has strictly positive gamma.
    """
    a = flint.arb(alpha_rat)
    pi_a = flint.arb.pi()
    zero = flint.arb(0)
    kx = zero if kx_a is None else kx_a
    kx2 = kx * kx
    kd_lo = flint.arb(lo_str)
    kd_hi = flint.arb(hi_str)
    if not (kd_lo < kd_hi):
        raise ValueError("Invalid bracket ordering")

    for my in range(1, 21):
        ky = my * pi_a / 20
        k2 = kx2 + ky * ky
        g_lo = max_real_eig_arb(a, kd_lo, zero, zero, ky, k2)
        if not (g_lo < zero):
            raise ValueError(f"Mode my={my} is NOT strictly stable at kd_lo={lo_str} (gamma={g_lo})")

    ky1 = pi_a / 20
    g_hi = max_real_eig_arb(a, kd_hi, zero, zero, ky1, kx2 + ky1 * ky1)
    if not (g_hi > zero):
        raise ValueError(f"Mode my=1 is NOT strictly unstable at kd_hi={hi_str} (gamma={g_hi})")


def linear_max_growth_np(
    a: float, kd: float, kn: float, kT: float, discrete: bool = False
) -> dict:
    best = None
    if discrete:
        dx, dy = LX_L / NX_L, LY / NY_L
        kxs = [(m, 2.0 * math.sin(math.pi * m / NX_L) / dx) for m in range(0, NX_L // 2 + 1)]
        kys = [
            (m, 2.0 * math.sin(math.pi * m / NY_L) / dy, math.sin(2.0 * math.pi * m / NY_L) / dy)
            for m in range(1, NY_L // 2 + 1)
        ]
        for mx, kxm in kxs:
            for my, kym, ky_c in kys:
                k2 = kxm * kxm + kym * kym
                dv = D_DIFF * k2 + NU4 * k2 * k2
                A = np.array([
                    [-a + 1j * ky_c * kd - dv, 0.0, a - 1j * ky_c * (kn + kd)],
                    [0.0, 1j * ky_c * kd - dv, -1j * ky_c * (kT + kd)],
                    [a / k2 + 1j * ky_c * kd / k2, 1j * ky_c * kd / k2, -a / k2 - dv],
                ], dtype=complex)
                vals, vecs = np.linalg.eig(A)
                idx = int(np.argmax(vals.real))
                gam = float(vals[idx].real)
                if best is None or gam > best["gamma"]:
                    v = vecs[:, idx]
                    n_r = v[0] / v[2]
                    T_r = v[1] / v[2]
                    Gv = float(-ky_c * np.imag(n_r))
                    Qv = float(-ky_c * np.imag(T_r))
                    best = {
                        "gamma": gam, "omega": float(vals[idx].imag),
                        "mx": mx, "my": my, "ky": ky_c, "GQ_QL": Gv / Qv,
                    }
    else:
        for k2 in np.geomspace((math.pi / 20.0) ** 2, 20.0, 4000):
            ky = math.sqrt(float(k2))
            dv = D_DIFF * float(k2) + NU4 * float(k2) ** 2
            A = np.array([
                [-a + 1j * ky * kd - dv, 0.0, a - 1j * ky * (kn + kd)],
                [0.0, 1j * ky * kd - dv, -1j * ky * (kT + kd)],
                [a / k2 + 1j * ky * kd / k2, 1j * ky * kd / k2, -a / k2 - dv],
            ], dtype=complex)
            vals, vecs = np.linalg.eig(A)
            idx = int(np.argmax(vals.real))
            gam = float(vals[idx].real)
            if best is None or gam > best["gamma"]:
                v = vecs[:, idx]
                n_r = v[0] / v[2]
                T_r = v[1] / v[2]
                Gv = float(-ky * np.imag(n_r))
                Qv = float(-ky * np.imag(T_r))
                best = {
                    "gamma": gam, "omega": float(vals[idx].imag),
                    "ky": ky, "GQ_QL": Gv / Qv,
                }
    return best


def verify_theorem_2(shards: list[dict]) -> dict:
    # 1. SymPy exact O(alpha) adiabatic quadratic & discriminant.
    lam, s, alpha, kd, kn, kT, d, ky, k2 = sp.symbols("lam s alpha kd kn kT d ky k2")
    I = sp.I
    M = sp.Matrix([
        [-alpha + I * ky * kd - d, 0, alpha - I * ky * (kn + kd)],
        [0, I * ky * kd - d, -I * ky * (kT + kd)],
        [alpha / k2 + I * ky * kd / k2, I * ky * kd / k2, -alpha / k2 - d],
    ])
    cp = sp.expand(k2 * M.charpoly(lam).as_expr())
    q_alpha = sp.expand(cp.coeff(alpha, 1).subs(lam, s - d))
    expected_q = (1 + k2) * s ** 2 + I * ky * (kn - (2 + k2) * kd) * s + ky ** 2 * kd * (kn - kT - 2 * kd)
    if sp.expand(q_alpha - expected_q) != 0:
        raise ValueError("Adiabatic O(alpha) quadratic mismatch")
    # Discriminant identity:
    disc_expr = sp.expand(
        4 * (1 + k2) * kd * (kT + 2 * kd - kn) - (kn - (2 + k2) * kd) ** 2
    )
    disc_target = 4 * (1 + k2) * kd * kT - kn ** 2 - 2 * k2 * kd * kn + (4 + 4 * k2 - k2 ** 2) * kd ** 2
    if sp.expand(disc_expr - disc_target) != 0:
        raise ValueError("Adiabatic discriminant identity mismatch")

    # 2. 80-dps arb brackets for adiabatic cutoff & finite-box threshold.
    k_cut_sq = flint.arb(2) + 2 * flint.arb(2).sqrt()
    kcut_lo, kcut_hi = verify_adiabatic_cutoff_arb(k_cut_sq)

    pi_a = flint.arb.pi()
    ky_min = pi_a / 20
    k2_min = ky_min ** 2
    k4_min = k2_min ** 2
    D_a = flint.arb(25) / 1000
    nu4_a = flint.arb(5) / 100000
    kdc_inf = 2 * (1 + k2_min) * (D_a * ky_min + nu4_a * ky_min * k2_min) / (4 + 4 * k2_min - k4_min).sqrt()
    kdc_inf_lo = arb_floor_str(kdc_inf, 10)
    kdc_inf_hi = arb_ceil_str(kdc_inf, 10)
    assert_encloses_arb(kdc_inf, kdc_inf_lo, kdc_inf_hi, "kd_c^inf(pi/20)")

    ratio_20 = (flint.arb(1) / 5) / kdc_inf
    ratio_25 = (flint.arb(1) / 4) / kdc_inf
    ratio_20_pair = (arb_floor_str(ratio_20, 4), arb_ceil_str(ratio_20, 4))
    ratio_25_pair = (arb_floor_str(ratio_25, 4), arb_ceil_str(ratio_25, 4))

    # Certify finite-box kd_c(alpha, kn=kT=0) brackets with acb_mat.eig!
    kdc_brackets = [
        (flint.fmpq(1, 5), "0.2", "0.003963", "0.003964"),
        (flint.fmpq(1, 2), "0.5", "0.003970", "0.003971"),
        (flint.fmpq(1, 1), "1.0", "0.003973", "0.003974"),
        (flint.fmpq(2, 1), "2.0", "0.003974", "0.003975"),
    ]
    for a_q, _, lo_s, hi_s in kdc_brackets:
        certify_finite_box_kdc_bracket(a_q, lo_s, hi_s)

    # Global Dirichlet kx = pi/80 zero-gradient threshold (adiabatic & finite-alpha).
    kx_g = pi_a / 80
    k2_g = kx_g * kx_g + k2_min
    k4_g = k2_g * k2_g
    kdc_inf_g = 2 * (1 + k2_g) * (D_a * k2_g + nu4_a * k4_g) / (ky_min * (4 + 4 * k2_g - k4_g).sqrt())
    kdc_inf_g_lo = arb_floor_str(kdc_inf_g, 10)
    kdc_inf_g_hi = arb_ceil_str(kdc_inf_g, 10)
    assert_encloses_arb(kdc_inf_g, kdc_inf_g_lo, kdc_inf_g_hi, "kd_c^inf(pi/80, pi/20)")
    ratio_g_20 = (flint.arb(1) / 5) / kdc_inf_g
    ratio_g_25 = (flint.arb(1) / 4) / kdc_inf_g
    ratio_g_20_pair = (arb_floor_str(ratio_g_20, 4), arb_ceil_str(ratio_g_20, 4))
    ratio_g_25_pair = (arb_floor_str(ratio_g_25, 4), arb_ceil_str(ratio_g_25, 4))
    kdc_glob_brackets = [
        (flint.fmpq(1, 5), "0.2", "0.004213", "0.004214"),
        (flint.fmpq(1, 2), "0.5", "0.004221", "0.004222"),
        (flint.fmpq(1, 1), "1.0", "0.004224", "0.004225"),
        (flint.fmpq(2, 1), "2.0", "0.004225", "0.004226"),
    ]
    for a_q, _, lo_s, hi_s in kdc_glob_brackets:
        certify_finite_box_kdc_bracket(a_q, lo_s, hi_s, kx_a=kx_g)

    # 3. Verify exact eigenmode energy & T-balance residual at (a=1, kd=0.2, ky=1, kn=kT=0).
    a_v, kd_v, ky_v = 1.0, 0.20, 1.0
    k2_v = 1.0
    d_v = D_DIFF * k2_v + NU4 * k2_v ** 2
    A_t = np.array([
        [-a_v + 1j * ky_v * kd_v - d_v, 0.0, a_v - 1j * ky_v * kd_v],
        [0.0, 1j * ky_v * kd_v - d_v, -1j * ky_v * kd_v],
        [a_v / k2_v + 1j * ky_v * kd_v / k2_v, 1j * ky_v * kd_v / k2_v, -a_v / k2_v - d_v],
    ], dtype=complex)
    vals, vecs = np.linalg.eig(A_t)
    idx = int(np.argmax(vals.real))
    ev = vals[idx]
    v = vecs[:, idx] / vecs[2, idx]
    Gv = float(-ky_v * np.imag(v[0]))
    Qv = float(-ky_v * np.imag(v[1]))
    e_lhs = 2 * kd_v * (Gv + Qv)
    e_rhs = a_v * abs(1.0 - v[0]) ** 2 + (d_v + ev.real) * (abs(v[0]) ** 2 + abs(v[1]) ** 2 + k2_v)
    t_lhs = kd_v * Qv
    t_rhs = (d_v + ev.real) * abs(v[1]) ** 2
    if abs(e_lhs - e_rhs) > 1e-13 or abs(t_lhs - t_rhs) > 1e-13:
        raise ValueError("Linear eigenmode balance residual too large")

    # 4. Zero-gradient growth rates across all 8 (alpha, kd) pairs + arb confirmation of gam > 0!
    zero_grad = []
    for a in ALPHAS:
        for kd_f in [0.20, 0.25]:
            gc = linear_max_growth_np(a, kd_f, 0.0, 0.0, discrete=False)
            gd = linear_max_growth_np(a, kd_f, 0.0, 0.0, discrete=True)
            # Certify positive growth at (kx=0, my=6 -> ky=6*pi/20) with arb.
            ky6 = 6 * pi_a / 20
            g6 = max_real_eig_arb(
                flint.arb(flint.fmpq(int(round(a * 10)), 10)),
                flint.arb(flint.fmpq(int(round(kd_f * 100)), 100)),
                flint.arb(0), flint.arb(0), ky6, ky6 * ky6,
            )
            if not (g6 > flint.arb(0)):
                raise ValueError(f"Expected positive zero-gradient growth at a={a}, kd={kd_f}")
            zero_grad.append({
                "alpha": a, "kd": kd_f, "cont": gc, "disc": gd,
                "arb_my6_lo": arb_floor_str(g6, 8), "arb_my6_hi": arb_ceil_str(g6, 8),
            })

    # 5. Unclamped matched tasks: (G/Q)_QL vs nonlinear shard Gg/Qg & Gl/Ql.
    ql_matched = []
    for tid in [2, 3, 6, 7, 11, 15]:
        d = shards[tid]
        pr, s = d["params"], d["summary"]
        gc = linear_max_growth_np(
            pr["alpha"], pr["kappa_d"], s["kappa_n_eff_global"], s["kappa_T_eff_global"], discrete=False
        )
        ql_matched.append({
            "task_id": tid, "alpha": pr["alpha"], "kd": pr["kappa_d"],
            "gamma": gc["gamma"], "GQ_QL": gc["GQ_QL"],
            "GQ_glob": s["G_global_mean"] / s["Q_global_mean"],
            "GQ_loc": s["G_local_matched"] / s["Q_local_matched"],
        })

    # 6. Large-alpha asymptotic O(1/alpha) check for alpha*(G/Q)_QL.
    asymp_100 = {
        kd_f: 100.0 * linear_max_growth_np(100.0, kd_f, 0.0, 0.0, discrete=False)["GQ_QL"]
        for kd_f in [0.20, 0.25]
    }

    return {
        "kcut_interval": (kcut_lo, kcut_hi),
        "kdc_inf_interval": (kdc_inf_lo, kdc_inf_hi),
        "ratio_20": ratio_20_pair,
        "ratio_25": ratio_25_pair,
        "kdc_brackets": kdc_brackets,
        "kdc_inf_glob_interval": (kdc_inf_g_lo, kdc_inf_g_hi),
        "ratio_g_20": ratio_g_20_pair,
        "ratio_g_25": ratio_g_25_pair,
        "kdc_glob_brackets": kdc_glob_brackets,
        "eig_balance_res": abs(e_lhs - e_rhs),
        "zero_grad": zero_grad,
        "ql_matched": ql_matched,
        "asymp_100": asymp_100,
    }


# ------------------------- 5. Theorem 3 -------------------------
def build_1d_diffusion_sponge_system(chi: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    dx = LX_G / NX_G
    xs = (np.arange(NX_G) + 0.5) * dx
    gs = np.exp(-0.5 * ((xs - 0.25 * LX_G) / (0.04 * LX_G)) ** 2)
    sp_prof = np.zeros(NX_G)
    for i, x in enumerate(xs):
        if x < 0.08 * LX_G:
            sp_prof[i] += 1.5 * ((0.08 * LX_G - x) / (0.08 * LX_G)) ** 2
        if x > 0.88 * LX_G:
            sp_prof[i] += 2.0 * ((x - 0.88 * LX_G) / (0.12 * LX_G)) ** 2
    A = np.zeros((NX_G, NX_G))
    inv_dx2 = 1.0 / (dx * dx)
    for i in range(NX_G):
        A[i, i] += sp_prof[i]
        if i > 0:
            A[i, i] += chi * inv_dx2
            A[i, i - 1] -= chi * inv_dx2
        if i < NX_G - 1:
            A[i, i] += chi * inv_dx2
            A[i, i + 1] -= chi * inv_dx2
    return A, gs, sp_prof, dx


def check_1d_diffusion_sponge_solution(chi: float, fR_claimed: float, tol: float = 1e-5) -> dict:
    A, gs, sp_prof, dx = build_1d_diffusion_sponge_system(chi)
    T = np.linalg.solve(A, gs)
    res = float(np.linalg.norm(A @ T - gs) / np.linalg.norm(gs))
    if res > 1e-11:
        raise ValueError(f"1D diffusion-sponge residual too large: {res}")
    xs = (np.arange(NX_G) + 0.5) * dx
    s_tot = float(np.sum(gs) * dx)
    i_lo = int(0.35 * NX_G)
    i_hi = int(0.75 * NX_G)
    Q_core = -chi * (T[i_hi] - T[i_lo]) / ((i_hi - i_lo) * dx)
    fR = float(Q_core / s_tot)
    sink_R = float(np.sum((sp_prof * T)[xs > 0.88 * LX_G]) * dx / s_tot)
    if abs(fR - fR_claimed) > tol:
        raise ValueError(f"f_R mismatch at chi={chi}: computed={fR:.8f} claimed={fR_claimed:.8f}")
    evals = np.linalg.eigvalsh(A)
    lam1 = float(evals[0])
    if lam1 <= 0.0:
        raise ValueError(f"Non-positive fundamental eigenvalue: {lam1}")
    return {"chi": chi, "fR": fR, "sink_R": sink_R, "tau1": 1.0 / lam1, "residual": res}


def verify_theorem_3(shards: list[dict]) -> dict:
    # 1. SymPy second-order nonlocal convolution bias identity.
    eps, ls = sp.symbols("eps ls")
    k0, k1, k2 = sp.symbols("k0 k1 k2")
    Q_fn = sp.Function("Q")
    kap_expr = k0 + k1 * eps + sp.Rational(1, 2) * k2 * eps ** 2
    series = sp.series(Q_fn(kap_expr), eps, 0, 3).removeO()
    c2 = sp.simplify(sp.expand(series).coeff(eps, 2))
    expected_c2 = sp.Rational(1, 2) * (sp.diff(Q_fn(k0), k0) * k2 + sp.diff(Q_fn(k0), k0, 2) * k1 ** 2)
    if sp.simplify(c2 - expected_c2) != 0:
        raise ValueError("Second-order nonlocal bias identity failed")
    # Convexity of marginal power-law flux Q(k) = (k - k_c)^beta for beta = 3/2 > 1.
    k_s, kc_s = sp.symbols("k kc", real=True)
    q_marg = (k_s - kc_s) ** sp.Rational(3, 2)
    q_mid = sp.Rational(1, 2) * (q_marg.subs(k_s, kc_s + 2) + q_marg.subs(k_s, kc_s)) - q_marg.subs(k_s, kc_s + 1)
    if not (sp.simplify(q_mid) > 0):
        raise ValueError("Strict Jensen inequality check failed")

    # 2. 80-dps arb Gaussian source integral & ideal Dirichlet partition.
    pi_a = flint.arb.pi()
    dx_a = flint.arb(80) / 512
    x_s = flint.arb(20)
    w_s = flint.arb(32) / 10
    x_L = flint.arb(64) / 10
    x_R = flint.arb(704) / 10
    xs_a = [(flint.arb(i) + flint.arb(1) / 2) * dx_a for i in range(512)]
    gs_a = [(-((x - x_s) ** 2) / (2 * w_s ** 2)).exp() for x in xs_a]
    int_gs_disc = sum(gs_a) * dx_a
    int_gs_an = (2 * pi_a).sqrt() * w_s
    fR_ideal = sum((x - x_L) * g for x, g in zip(xs_a, gs_a)) / ((x_R - x_L) * sum(gs_a))
    if not (abs(fR_ideal - flint.arb(17) / 80) < flint.arb("1e-9")):
        raise ValueError(f"Ideal Gaussian Dirichlet partition drifted from 17/80: {fR_ideal}")

    # 3. Exact discrete 1D diffusion-sponge steady-state partitions and tau_1.
    expected_fR = {
        0.025: 0.22328,
        0.200: 0.23023,
        0.400: 0.23334,
        0.500: 0.23444,
        1.000: 0.23822,
        1.500: 0.24076,
        2.000: 0.24278,
    }
    diff_rows = [check_1d_diffusion_sponge_solution(chi, val) for chi, val in expected_fR.items()]

    # Exact chi-independent weighted Gaussian source tail inside [i_lo, i_hi) (+ [i_hi, nx)):
    # Since Q_core = (1/N) * sum_{k=i_lo}^{i_hi-1} Q_{k+1/2} and sponge = 0 on [i_lo, i_hi],
    # sink_R/S_tot - fR(chi) = (sum_{j=i_lo}^{i_hi-1} ((j-i_lo)/N) g_j + sum_{j=i_hi}^{nx-1} g_j) / sum g_j.
    i_lo = int(0.35 * NX_G)
    i_hi = int(0.75 * NX_G)
    n_core = i_hi - i_lo
    sum_gs_a = sum(gs_a)
    wt_tail_a = (
        sum((flint.arb(j - i_lo) / n_core) * gs_a[j] for j in range(i_lo, i_hi))
        + sum(gs_a[j] for j in range(i_hi, NX_G))
    ) / sum_gs_a
    unwt_core_a = sum(gs_a[j] for j in range(i_lo, i_hi)) / sum_gs_a
    far_tail_f = float((sum(gs_a[j] for j in range(i_hi, NX_G)) / sum_gs_a).mid())
    wt_tail_f = float(wt_tail_a.mid())
    max_tail_res = max(abs((r["sink_R"] - r["fR"]) - wt_tail_f) for r in diff_rows)
    if max_tail_res > 1e-12:
        raise ValueError(f"Weighted Gaussian source tail mismatch: max_tail_res={max_tail_res}")

    # 4. Compare Qg / ST_tot across all 16 shards (grouped by src_T) and compute src_T=0.18 tau_1.
    int_gs_f = float(int_gs_disc.mid())
    low_src_ratios = []
    high_src_ratios = []
    high_src_tau1 = []
    for d in shards:
        pr, s = d["params"], d["summary"]
        st_tot = pr["src_T"] * int_gs_f
        rat = s["Q_global_mean"] / st_tot
        if rat > 1.0:
            raise ValueError(f"Task {d['task_id']}: Q_global={s['Q_global_mean']} > ST_tot={st_tot}")
        if abs(pr["src_T"] - 0.015) < 1e-12:
            low_src_ratios.append(rat)
        if abs(pr["src_T"] - 0.18) < 1e-12:
            high_src_ratios.append(rat)
            chi_t = s["Q_global_mean"] / s["kappa_T_eff_global"]
            A_t, _, _, _ = build_1d_diffusion_sponge_system(chi_t)
            lam1_t = float(np.linalg.eigvalsh(A_t)[0])
            high_src_tau1.append((d["task_id"], chi_t, 1.0 / lam1_t))

    return {
        "int_gs_disc": (arb_floor_str(int_gs_disc, 10), arb_ceil_str(int_gs_disc, 10)),
        "int_gs_an": (arb_floor_str(int_gs_an, 10), arb_ceil_str(int_gs_an, 10)),
        "fR_ideal": (arb_floor_str(fR_ideal, 10), arb_ceil_str(fR_ideal, 10)),
        "wt_tail_arb": (arb_floor_str(wt_tail_a, 10), arb_ceil_str(wt_tail_a, 10)),
        "unwt_core_arb": (arb_floor_str(unwt_core_a, 8), arb_ceil_str(unwt_core_a, 8)),
        "far_tail": far_tail_f,
        "max_tail_res": max_tail_res,
        "diff_rows": diff_rows,
        "low_src_range": (min(low_src_ratios), max(low_src_ratios)),
        "high_src_range": (min(high_src_ratios), max(high_src_ratios)),
        "high_src_tau1": high_src_tau1,
    }


# ------------------------- 6. Theorem 4 -------------------------
def _arakawa_np(a: np.ndarray, b: np.ndarray, dx: float, dy: float, global_mode: bool) -> np.ndarray:
    nx, ny = a.shape
    def mx(i: int) -> int:
        return max(0, min(nx - 1, i)) if global_mode else (i % nx)
    ip = np.array([mx(i + 1) for i in range(nx)])
    im = np.array([mx(i - 1) for i in range(nx)])
    jp = (np.arange(ny) + 1) % ny
    jm = (np.arange(ny) - 1) % ny
    a_ip_j, a_im_j, a_i_jp, a_i_jm = a[ip, :], a[im, :], a[:, jp], a[:, jm]
    a_ip_jp, a_ip_jm = a[ip, :][:, jp], a[ip, :][:, jm]
    a_im_jp, a_im_jm = a[im, :][:, jp], a[im, :][:, jm]
    b_ip_j, b_im_j, b_i_jp, b_i_jm = b[ip, :], b[im, :], b[:, jp], b[:, jm]
    b_ip_jp, b_ip_jm = b[ip, :][:, jp], b[ip, :][:, jm]
    b_im_jp, b_im_jm = b[im, :][:, jp], b[im, :][:, jm]
    jpp = (a_ip_j - a_im_j) * (b_i_jp - b_i_jm) - (a_i_jp - a_i_jm) * (b_ip_j - b_im_j)
    jpx = (a_ip_j * (b_ip_jp - b_ip_jm) - a_im_j * (b_im_jp - b_im_jm)
           - a_i_jp * (b_ip_jp - b_im_jp) + a_i_jm * (b_ip_jm - b_im_jm))
    jxp = (a_ip_jp * (b_i_jp - b_ip_j) - a_im_jm * (b_im_j - b_i_jm)
           - a_im_jp * (b_i_jp - b_im_j) + a_ip_jm * (b_ip_j - b_i_jm))
    return (jpp + jpx + jxp) / (12.0 * dx * dy)


def _lap_np(f: np.ndarray, dx: float, dy: float, global_mode: bool) -> np.ndarray:
    nx, ny = f.shape
    def mx(i: int) -> int:
        return max(0, min(nx - 1, i)) if global_mode else (i % nx)
    ip = np.array([mx(i + 1) for i in range(nx)])
    im = np.array([mx(i - 1) for i in range(nx)])
    jp = (np.arange(ny) + 1) % ny
    jm = (np.arange(ny) - 1) % ny
    return (f[ip, :] - 2.0 * f + f[im, :]) / (dx * dx) + (f[:, jp] - 2.0 * f + f[:, jm]) / (dy * dy)


def verify_global_poisson_mismatch(max_allowed_bnd_err: float | None = None) -> tuple[float, float]:
    rng = np.random.default_rng(42)
    nx, ny = 32, 32
    dx, dy = 40.0 / nx, 40.0 / ny
    om = rng.normal(size=(nx, ny))
    spec = np.fft.fft(om, axis=1)
    m = np.array([k if k <= ny // 2 else k - ny for k in range(ny)])
    ky2_mod = 4.0 * np.sin(math.pi * m / ny) ** 2 / (dy * dy)
    sol_spec = np.zeros_like(spec)
    mm = nx - 2
    for ky in range(ny):
        diag = (-2.0 / (dx * dx) - ky2_mod[ky]) * np.ones(mm)
        off = (1.0 / (dx * dx)) * np.ones(mm - 1)
        A = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
        sol_spec[1:-1, ky] = np.linalg.solve(A, spec[1:-1, ky])
    phi = np.fft.ifft(sol_spec, axis=1).real
    lap_phi = _lap_np(phi, dx, dy, True)
    int_err = float(np.max(np.abs(lap_phi[1:-1, :] - om[1:-1, :])))
    bnd_err = float(np.max(np.abs(lap_phi[[0, -1], :] - om[[0, -1], :])))
    if int_err > 1e-12:
        raise ValueError(f"Thomas interior Poisson residual too large: {int_err}")
    if max_allowed_bnd_err is not None and bnd_err > max_allowed_bnd_err:
        raise ValueError(
            f"Global Dirichlet-vs-Neumann boundary mismatch: bnd_err={bnd_err:.6f} > {max_allowed_bnd_err}"
        )
    return int_err, bnd_err


def verify_theorem_4(root: Path) -> dict:
    rng = np.random.default_rng(42)
    nx, ny = 32, 32
    dx, dy = 40.0 / nx, 40.0 / ny
    phi = rng.normal(size=(nx, ny))
    f = rng.normal(size=(nx, ny))
    g = rng.normal(size=(nx, ny))
    phi_g = phi.copy()
    phi_g[0, :] = 0.0
    phi_g[-1, :] = 0.0

    op_stats = {}
    for gm in [False, True]:
        ph = phi_g if gm else phi
        om = _lap_np(ph, dx, dy, gm)
        J_pf = _arakawa_np(ph, f, dx, dy, gm)
        J_po = _arakawa_np(ph, om, dx, dy, gm)
        skew = float(abs(np.sum(f * J_pf)) / (np.linalg.norm(f) * np.linalg.norm(J_pf)))
        ener = float(abs(np.sum(ph * J_po)) / (np.linalg.norm(ph) * np.linalg.norm(J_po)))
        enst = float(abs(np.sum(om * J_po)) / (np.linalg.norm(om) * np.linalg.norm(J_po)))
        lap_sa = float(
            abs(np.sum(f * _lap_np(g, dx, dy, gm)) - np.sum(g * _lap_np(f, dx, dy, gm)))
            / (np.linalg.norm(f) * np.linalg.norm(_lap_np(g, dx, dy, gm)))
        )
        bih_g = _lap_np(_lap_np(g, dx, dy, gm), dx, dy, gm)
        bih_f = _lap_np(_lap_np(f, dx, dy, gm), dx, dy, gm)
        bih_sa = float(abs(np.sum(f * bih_g) - np.sum(g * bih_f)) / (np.linalg.norm(f) * np.linalg.norm(bih_g)))
        if max(skew, ener, enst, lap_sa, bih_sa) > 1e-13:
            raise ValueError(f"Operator conservation defect in global_mode={gm}")
        op_stats["global" if gm else "local"] = {
            "skew": skew, "ener": ener, "enst": enst, "lap_sa": lap_sa, "bih_sa": bih_sa,
        }

    # Verify periodic 2D FFT Poisson residual.
    om_p = rng.normal(size=(nx, ny))
    om_p -= np.mean(om_p)
    spec2 = np.fft.fft2(om_p)
    mx = np.array([k if k <= nx // 2 else k - nx for k in range(nx)])
    my = np.array([k if k <= ny // 2 else k - ny for k in range(ny)])
    kx2 = (4.0 * np.sin(math.pi * mx / nx) ** 2 / (dx * dx))[:, None]
    ky2 = (4.0 * np.sin(math.pi * my / ny) ** 2 / (dy * dy))[None, :]
    k2 = kx2 + ky2
    sol2 = np.where(k2 > 1e-14, spec2 / np.where(k2 > 1e-14, -k2, 1.0), 0.0)
    phi_p = np.fft.ifft2(sol2).real
    loc_pois_err = float(np.max(np.abs(_lap_np(phi_p, dx, dy, False) - om_p)))
    if loc_pois_err > 1e-12:
        raise ValueError(f"Local 2D FFT Poisson residual too large: {loc_pois_err}")

    int_err, bnd_err = verify_global_poisson_mismatch(None)
    if bnd_err < 1.0:
        raise ValueError(f"Expected substantial global boundary mismatch, got {bnd_err}")

    # Static source audit checks against bundled solve.cpp.
    src_txt = (root / "solve.cpp").read_text(encoding="utf-8")
    markers = {
        "dead_gl_gr": "(void)gl; (void)gr;",
        "dead_fft_buf_y": "std::vector<std::complex<double>> fft_buf_y;",
        "clamp_kn": "std::max(0.05, std::fabs(kn_eff_avg))",
        "clamp_kT": "std::max(0.10, std::fabs(kT_eff_avg))",
        "center_only_finite": "std::isfinite(phi[idx(nx / 2, ny / 2)])",
        "aliased_kd": "double kappa_d = 0.20 + 0.05 * (task_id % 2);",
    }
    for name, needle in markers.items():
        if needle not in src_txt:
            raise ValueError(f"Missing expected static audit marker '{name}' in solve.cpp")

    return {
        "ops": op_stats,
        "local_poisson_err": loc_pois_err,
        "global_poisson_int_err": int_err,
        "global_poisson_bnd_err": bnd_err,
        "static_markers": len(markers),
    }


# ------------------------- 7. Hygiene & Privacy Scan -------------------------
def _check_text_payload(
    text: str, rel: str, forbidden_hashes: frozenset[str]
) -> None:
    if "\r\n" in text:
        raise ValueError(f"CRLF detected in {rel}")
    for i, line in enumerate(text.splitlines(), 1):
        if line.endswith((" ", "\t")):
            raise ValueError(f"Trailing whitespace in {rel}:{i}")
    for name, pat in DRAFT_MARKER_PATTERNS:
        if pat.search(text):
            raise ValueError(f"Draft marker '{name}' found in {rel}")
    for name, pat in GENERIC_PRIVACY_REGEXES:
        if pat.search(text):
            raise ValueError(f"Privacy pattern '{name}' matched in {rel}")

    # Irreversible SHA-256 token scan (lowercase words, slash-prefixed paths,
    # alphanumeric tokens, and standalone 8-digit integers).
    candidates = set()
    for tok in re.findall(r"/[A-Za-z0-9_.-]+", text):
        candidates.add(tok.lower())
    for tok in re.findall(r"[A-Za-z0-9_]+", text):
        candidates.add(tok.lower())
    for tok in re.findall(r"(?<![.\d])\d{8}(?!\d)", text):
        candidates.add(tok)
    for tok in candidates:
        if sha256_text(tok) in forbidden_hashes:
            raise ValueError(f"Forbidden token digest matched in {rel}")


def scan_hygiene_and_privacy(
    root: Path, forbidden_hashes: frozenset[str] = FORBIDDEN_SHA256
) -> tuple[int, int]:
    """Scans all working files (incl. decompressed .json.gz), skipping .git/, trace/, __pycache__/."""
    skip_dirs = {".git", "trace", "__pycache__"}
    n_text = 0
    n_gz = 0
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in skip_dirs for part in rel_parts[:-1]):
            continue
        rel = path.relative_to(root).as_posix()
        if path.suffix == ".gz":
            raw = gzip.decompress(path.read_bytes())
            _check_text_payload(raw.decode("utf-8"), f"{rel} (decompressed)", forbidden_hashes)
            n_gz += 1
        elif path.suffix in {".md", ".py", ".sh", ".cpp", ".json", ".txt"}:
            _check_text_payload(path.read_text(encoding="utf-8"), rel, forbidden_hashes)
            n_text += 1
    return n_text, n_gz


# ------------------------- 8. Fail-Closed Tamper Tests -------------------------
def run_tamper_tests(shards: list[dict]) -> int:
    passed = 0

    def expect_fail(name: str, fn) -> None:
        nonlocal passed
        try:
            fn()
        except (ValueError, AssertionError, gzip.BadGzipFile):
            passed += 1
            return
        raise AssertionError(f"Tamper test {name} unexpectedly PASSED")

    def copy_min_repo(td: Path) -> Path:
        tr = td / "repo"
        (tr / "data").mkdir(parents=True)
        shutil.copy2(REPO_ROOT / "solve.cpp", tr / "solve.cpp")
        shutil.copy2(REPO_ROOT / "data" / "manifest.json", tr / "data" / "manifest.json")
        for i in range(16):
            shutil.copy2(REPO_ROOT / "data" / f"results_{i}.json.gz", tr / "data" / f"results_{i}.json.gz")
        return tr

    # T1: Corrupted compressed byte in results_0.json.gz
    def t1():
        with tempfile.TemporaryDirectory() as td:
            tr = copy_min_repo(Path(td))
            p = tr / "data" / "results_0.json.gz"
            b = bytearray(p.read_bytes())
            b[-1] ^= 0x01
            p.write_bytes(bytes(b))
            verify_manifest_and_shards(tr)

    expect_fail("T1_corrupted_gz_byte", t1)

    # T2: Non-zero gzip mtime header
    def t2():
        with tempfile.TemporaryDirectory() as td:
            tr = copy_min_repo(Path(td))
            p = tr / "data" / "results_0.json.gz"
            raw = gzip.decompress(p.read_bytes())
            p.write_bytes(gzip.compress(raw, compresslevel=9, mtime=1))
            verify_manifest_and_shards(tr)

    expect_fail("T2_nonzero_gz_mtime", t2)

    # T3: Tampered summary.flux_ratio_Q
    def t3():
        s2 = copy.deepcopy(shards)
        s2[3]["summary"]["flux_ratio_Q"] += 1.0e-3
        audit_shards(s2)

    expect_fail("T3_summary_flux_ratio_tamper", t3)

    # T4: Tampered local kappa_n_in violating clamping consistency
    def t4():
        s2 = copy.deepcopy(shards)
        s2[0]["runs"][2]["kappa_n_in"] = 0.0157
        audit_shards(s2)

    expect_fail("T4_clamp_consistency_tamper", t4)

    # T5: Theorem 1B violation (G_mean pushed above Cauchy-Schwarz bound)
    def t5():
        s2 = copy.deepcopy(shards)
        s2[5]["runs"][8]["G_mean"] = 10.0
        check_theorem_1b_on_runs(s2)

    expect_fail("T5_theorem1b_violation", t5)

    # T6: Theorem 1A violation (negative Q_mean)
    def t6():
        s2 = copy.deepcopy(shards)
        s2[2]["runs"][4]["Q_mean"] = -1.0e-3
        check_theorem_1_thermal_positivity(s2)

    expect_fail("T6_theorem1a_negative_Q", t6)

    # T7: Wrong adiabatic k_cut^2 fed into exact root verifier
    expect_fail("T7_wrong_adiabatic_kcut", lambda: verify_adiabatic_cutoff_arb(flint.arb(4)))

    # T8: Wrong finite-box kd_c upper bracket (already unstable at 0.0045!)
    expect_fail(
        "T8_wrong_finite_box_kdc",
        lambda: certify_finite_box_kdc_bracket(flint.fmpq(1, 5), "0.0045", "0.0050"),
    )

    # T9: Non-enclosing interval rejected by exact arb enclosure check
    def t9():
        pi_a = flint.arb.pi()
        ky = pi_a / 20
        k2 = ky * ky
        kdc = 2 * (1 + k2) * (flint.arb(25) / 1000 * ky + flint.arb(5) / 100000 * ky * k2) / (4 + 4 * k2 - k2 * k2).sqrt()
        assert_encloses_arb(kdc, "0.0039756344", "0.0039756345", "kd_c^inf")

    expect_fail("T9_arb_non_enclosing_bracket", t9)

    # T10: Perturbed 1D diffusion-sponge partition f_R
    expect_fail("T10_sponge_partition_wrong_fR", lambda: check_1d_diffusion_sponge_solution(0.5, 0.24444))

    # T11: Global Poisson boundary mismatch rejected by strict tolerance
    expect_fail("T11_global_poisson_boundary_mismatch", lambda: verify_global_poisson_mismatch(1.0e-6))

    # T12: Hygiene/privacy scanner detects SHA-256 hit inside .json.gz, trailing ws,
    # and draft marker, while skipping .git/ and trace/
    def t12():
        sentinel = "synthprivacysentinel99"
        extra_hashes = FORBIDDEN_SHA256 | {sha256_text(sentinel)}
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td)
            # First confirm .git/ and trace/ are skipped cleanly!
            (tr / ".git").mkdir()
            (tr / "trace").mkdir()
            (tr / ".git" / "config").write_text(f"{sentinel}   \nTO" + "DO\n", encoding="utf-8")
            (tr / "trace" / "log.txt").write_text(f"{sentinel}   \nTO" + "DO\n", encoding="utf-8")
            (tr / "ok.md").write_text("clean line\n", encoding="utf-8")
            try:
                scan_hygiene_and_privacy(tr, extra_hashes)
            except ValueError as exc:
                raise AssertionError(f"Expected .git/ and trace/ to be skipped, got: {exc}") from exc
            # Confirm trailing whitespace is rejected
            bad_ws = tr / "ws.md"
            bad_ws.write_text("trailing \n", encoding="utf-8")
            try:
                scan_hygiene_and_privacy(tr, extra_hashes)
            except ValueError as exc:
                if "Trailing whitespace" not in str(exc):
                    raise AssertionError(f"Unexpected error for ws test: {exc}") from exc
            else:
                raise AssertionError("Trailing whitespace was not rejected")
            bad_ws.unlink()
            # Confirm draft marker is rejected
            bad_dm = tr / "dm.md"
            bad_dm.write_text("TO" + "DO fix\n", encoding="utf-8")
            try:
                scan_hygiene_and_privacy(tr, extra_hashes)
            except ValueError as exc:
                if "Draft marker" not in str(exc):
                    raise AssertionError(f"Unexpected error for draft marker test: {exc}") from exc
            else:
                raise AssertionError("Draft marker was not rejected")
            bad_dm.unlink()
            # Finally inject sentinel into a gzipped JSON payload and verify rejection!
            payload = json.dumps({"note": sentinel}).encode("utf-8")
            (tr / "leak.json.gz").write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
            scan_hygiene_and_privacy(tr, extra_hashes)

    expect_fail("T12_hygiene_gz_sha256_and_skip_git_trace", t12)

    return passed


def main() -> None:
    manifest, shards = verify_manifest_and_shards(REPO_ROOT)
    audit = audit_shards(shards)
    thm1 = verify_theorem_1(shards)
    thm2 = verify_theorem_2(shards)
    thm3 = verify_theorem_3(shards)
    thm4 = verify_theorem_4(REPO_ROOT)
    n_tamper = run_tamper_tests(shards)
    n_text, n_gz = scan_hygiene_and_privacy(REPO_ROOT)

    print("PC-3152 FLUX-DRIVEN VS SCALE-SEPARATED TURBULENCE PARTIAL RESULT VERIFIED")
    print(f"flint_dps: {FLINT_DPS}")
    print(
        f"bundle: solve_cpp_sha256={manifest['solve_cpp']['sha256'][:16]} "
        f"shards={manifest['num_shards']} raw_bytes={manifest['total_raw_bytes']} gz_bytes={manifest['total_gz_bytes']}"
    )
    print(
        f"shard_audit: runs={audit['total_runs']} (global={audit['global_runs']},local={audit['local_runs']}) "
        f"node_hr={audit['total_node_sec'] / 3600.0:.3f} "
        f"max_mean_err={max(audit['max_err'][k] for k in ['kn','kT','Qg','Gg','Ql','Gl']):.2e} "
        f"max_ratio_err={max(audit['max_err']['rQ'], audit['max_err']['rG']):.2e}"
    )
    print(
        f"audit_bugs: clamped={len(audit['clamped_tasks'])}/16 {audit['clamped_tasks']} "
        f"unclamped={audit['unclamped_tasks']} neg_kn_runs={len(audit['neg_kn_runs'])} "
        f"local_stair=[{audit['local_stair_range'][0]:.2f},{audit['local_stair_range'][1]:.2f}] "
        f"local_spr=[{audit['local_spr_range'][0]:.3f},{audit['local_spr_range'][1]:.3f}]"
    )
    print(
        f"unclamped_ratios: rQ_med={audit['uncl_rQ_median']:.3f} [{audit['uncl_rQ_range'][0]:.3f},{audit['uncl_rQ_range'][1]:.3f}] "
        f"rG_med={audit['uncl_rG_median']:.3f} [{audit['uncl_rG_range'][0]:.3f},{audit['uncl_rG_range'][1]:.3f}] "
        f"zf_loc_gt_glob={audit['zf_loc_gt_glob']}/16 (uncl={audit['zf_loc_gt_glob_uncl']}/6)"
    )
    print(
        "gq_by_alpha: "
        + " ".join(
            f"a={a:.1f}:(g={audit['gq_means'][a]['global']:.4f},l={audit['gq_means'][a]['local']:.4f})"
            for a in ALPHAS
        )
    )
    t1b = thm1["t1b"]
    print(
        f"theorem1: Q_pos={thm1['q_pos_count']}/192 T1B={t1b['checked']}/160 "
        f"max_G_over_RHS={t1b['max_ratio']:.6f} "
        + " ".join(f"a={a:.1f}:{t1b['alpha_means'][a]:.4f}" for a in ALPHAS)
    )
    print(
        f"theorem2_adiabatic: k_cut=[{thm2['kcut_interval'][0]},{thm2['kcut_interval'][1]}] "
        f"kd_c_inf=[{thm2['kdc_inf_interval'][0]},{thm2['kdc_inf_interval'][1]}] "
        f"0.20/kd_c=[{thm2['ratio_20'][0]},{thm2['ratio_20'][1]}] "
        f"0.25/kd_c=[{thm2['ratio_25'][0]},{thm2['ratio_25'][1]}]"
    )
    print(
        "theorem2_kdc_box_arb: "
        + " ".join(f"a={lbl}:[{lo},{hi}]" for _, lbl, lo, hi in thm2["kdc_brackets"])
    )
    print(
        f"theorem2_global_kx_pi80: kd_c_inf=[{thm2['kdc_inf_glob_interval'][0]},{thm2['kdc_inf_glob_interval'][1]}] "
        f"0.20/kd_c=[{thm2['ratio_g_20'][0]},{thm2['ratio_g_20'][1]}] "
        f"0.25/kd_c=[{thm2['ratio_g_25'][0]},{thm2['ratio_g_25'][1]}] "
        + " ".join(f"a={lbl}:[{lo},{hi}]" for _, lbl, lo, hi in thm2["kdc_glob_brackets"])
    )
    print(
        "theorem2_zero_grad_disc: "
        + " ".join(
            f"a={r['alpha']:.1f},kd={r['kd']:.2f}:gam={r['disc']['gamma']:.5f}(my={r['disc']['my']})"
            for r in thm2["zero_grad"]
        )
    )
    print(
        "theorem2_uncl_GQ_QL: "
        + " ".join(
            f"t{r['task_id']}(QL={r['GQ_QL']:.4f},g={r['GQ_glob']:.4f},l={r['GQ_loc']:.4f})"
            for r in thm2["ql_matched"]
        )
    )
    print(
        f"theorem2_asymp_a100: kd0.20={thm2['asymp_100'][0.20]:.5f} kd0.25={thm2['asymp_100'][0.25]:.5f}"
    )
    print(
        f"theorem3_source: int_gs_disc=[{thm3['int_gs_disc'][0]},{thm3['int_gs_disc'][1]}] "
        f"fR_ideal=[{thm3['fR_ideal'][0]},{thm3['fR_ideal'][1]}] "
        f"Qg/ST_s0.015=[{thm3['low_src_range'][0]:.3f},{thm3['low_src_range'][1]:.3f}] "
        f"Qg/ST_s0.18=[{thm3['high_src_range'][0]:.3f},{thm3['high_src_range'][1]:.3f}]"
    )
    print(
        "theorem3_1d_sponge: "
        + " ".join(
            f"chi={r['chi']:g}:(fR={r['fR']:.5f},tau1={r['tau1']:.2f})"
            for r in thm3["diff_rows"]
        )
    )
    print(
        f"theorem3_tail_offset: sinkR_minus_fR_arb=[{thm3['wt_tail_arb'][0]},{thm3['wt_tail_arb'][1]}] "
        f"src_in_core=[{thm3['unwt_core_arb'][0]},{thm3['unwt_core_arb'][1]}] "
        f"far_tail={thm3['far_tail']:.2e} max_chi_res={thm3['max_tail_res']:.2e}"
    )
    print(
        "theorem3_src018_tau1: "
        + " ".join(f"t{tid}:(chiT={chi_t:.4f},tau1={tau1_t:.2f})" for tid, chi_t, tau1_t in thm3["high_src_tau1"])
    )
    print(
        f"theorem4_ops: loc_pois_err={thm4['local_poisson_err']:.2e} "
        f"glob_pois_int={thm4['global_poisson_int_err']:.2e} "
        f"glob_pois_bnd={thm4['global_poisson_bnd_err']:.4f} "
        f"static_markers={thm4['static_markers']}/6"
    )
    print(f"tamper_tests: {n_tamper}/{n_tamper} PASSED")
    print(
        f"privacy_and_hygiene: PASS (text={n_text}, gz={n_gz}, 0 CRLF, 0 trailing ws, "
        "0 draft markers, 0 sha256 matches)"
    )


if __name__ == "__main__":
    main()
