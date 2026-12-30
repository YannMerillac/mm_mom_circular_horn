"""Régénération des résultats numériques du lot 5 avec le code ``src`` actuel.

Les étapes peuvent être lancées séparément pour limiter mémoire et temps de calcul :
``reference``, ``convergence``, ``yfs``, ``sweep`` et ``figures``.
Les données sont écrites dans ``/tmp/opencode`` et ne remplacent pas
``horn_30ghz_results.npz``.
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import numpy as np

from .constants import c, gauss_legendre, mu0
from .free_space import FreeSpaceAdmittance
from .horn import reflection_matrices, solve_horn
from .modes import CircularMode
from .radiation import (
    directivity,
    far_field_power,
    half_power_beamwidth,
    pattern_cuts,
)

F_REFERENCE = 30e9
A_COL = 4.2e-3
B_APERTURE = 15e-3
LENGTH = 50e-3
N_SECONDS = 48
N_MODES = 12
OUT = Path("/tmp/opencode")
REPORT = Path(__file__).resolve().parents[1] / "rapport"


def solve(frequency=F_REFERENCE, nsec=N_SECONDS, nte=6, ntm=6):
    """Résolution séquentielle avec les paramètres de référence."""
    return solve_horn(
        frequency, A_COL, B_APERTURE, LENGTH,
        nsec=nsec, nte=nte, ntm=ntm,
    )


def axis_directivity(sol):
    return float(directivity(sol, [0.0], [0.0])[0, 0])


def summarize(sol, extended=True):
    """Grandeurs nécessaires au rapport pour une solution."""
    gamma = sol.Gamma
    D = axis_directivity(sol)
    k0 = sol.fs.k0
    lam0 = 2.0 * np.pi / k0
    result = {
        "frequency": sol.frequency,
        "nsec": sol.nsec,
        "nte": sol.nte,
        "ntm": sol.ntm,
        "na": sol.nte + sol.ntm,
        "Gamma": gamma,
        "Gamma_dB": 20.0 * np.log10(abs(gamma)),
        "Gamma_arg_deg": np.degrees(np.angle(gamma)),
        "V": sol.V.copy(),
        "P_inc": sol.P_inc,
        "P_ref": sol.P_ref,
        "P_rad": sol.P_rad,
        "P_acc": sol.P_acc,
        "eta_r": sol.eta_radiation,
        "eta_m": sol.eta_mismatch,
        "eta_tot": sol.eta_total,
        "power_error": sol.power_error,
        "D": D,
        "D_dBi": 10.0 * np.log10(D),
        "eta_ap": lam0**2 * D / (4.0 * np.pi**2 * sol.b**2),
        "Aeff": lam0**2 * D / (4.0 * np.pi),
        "sym_Yin": float(np.max(np.abs(sol.Y_in - sol.Y_in.T))),
        "sym_Yfs": float(np.max(np.abs(sol.Y_fs - sol.Y_fs.T))),
        "min_eig_ReYfs": float(np.min(np.linalg.eigvalsh(np.real(sol.Y_fs)))),
        "condition": float(np.linalg.cond(sol.Y_in + sol.Y_fs)),
    }
    if not extended:
        return result

    gamma_direct, gamma_charge = reflection_matrices(sol)
    g_ff = sol.fs.far_field_conductance()
    p_gff = 0.5 * np.real(np.vdot(sol.V, g_ff @ sol.V))
    p_ff = far_field_power(sol)
    result.update({
        "gamma_charge_error": float(np.max(np.abs(gamma_direct - gamma_charge))),
        "P_ff": p_ff,
        "P_ff_rel": abs(p_ff - sol.P_rad) / sol.P_rad,
        "P_gff": p_gff,
        "P_gff_rel": abs(p_gff - sol.P_rad) / sol.P_rad,
        "Gff_error": float(np.max(np.abs(np.real(sol.Y_fs) - np.real(g_ff)))),
    })
    return result


def run_reference():
    print("Référence Ns=48, Na=12", flush=True)
    sol = solve()
    summary = summarize(sol)
    summary["pattern"] = pattern_metrics(sol)
    summary["aperture"] = aperture_metrics(sol)
    summary["power_groups"] = power_groups(sol)
    np.savez(
        OUT / "lot5_reference.npz",
        **{k: v for k, v in summary.items() if k not in ("pattern", "aperture", "power_groups")},
        pattern_theta=summary["pattern"]["theta"],
        pattern_E=summary["pattern"]["D_E"],
        pattern_H=summary["pattern"]["D_H"],
    )
    write_json(OUT / "lot5_reference.json", summary)
    print_summary("RÉFÉRENCE", summary)
    return sol, summary


def pattern_metrics(sol):
    theta, D_E, D_H = pattern_cuts(sol, ntheta=721)
    D_ref = axis_directivity(sol)
    result = {
        "theta": theta,
        "D_E": D_E,
        "D_H": D_H,
        "D_ref": D_ref,
        "HPBW_E_deg": np.degrees(half_power_beamwidth(theta, D_E)[0]),
        "HPBW_H_deg": np.degrees(half_power_beamwidth(theta, D_H)[0]),
    }
    for name, D in (("E", D_E), ("H", D_H)):
        minima = np.where((D[1:-1] < D[:-2]) & (D[1:-1] < D[2:]))[0] + 1
        maxima = np.where((D[1:-1] > D[:-2]) & (D[1:-1] > D[2:]))[0] + 1
        result[f"minima_{name}_deg"] = np.degrees(theta[minima])
        result[f"minima_{name}_dB"] = 10.0 * np.log10(D[minima] / D_ref)
        result[f"maxima_{name}_deg"] = np.degrees(theta[maxima])
        result[f"maxima_{name}_dB"] = 10.0 * np.log10(D[maxima] / D_ref)
        result[f"monotonic_{name}"] = bool(np.all(np.diff(D) <= 1e-10 * np.max(D)))
    return result


def aperture_field(sol, x, y):
    """Champ transverse reconstruit sur l'ouverture, hors disque masqué."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    er = np.zeros_like(r, dtype=complex)
    ep = np.zeros_like(r, dtype=complex)
    for coefficient, mode in zip(sol.V, sol.modes_out):
        theta_r, theta_phi = mode.angular(theta)
        er += coefficient * mode.e_r(r) * theta_r
        ep += coefficient * mode.e_phi(r) * theta_phi
    ex = er * np.cos(theta) - ep * np.sin(theta)
    ey = er * np.sin(theta) + ep * np.cos(theta)
    mask = r <= sol.b + 1e-15
    return ex, ey, mask


def aperture_metrics(sol):
    b = sol.b
    points = {
        "center": (0.0, 0.0),
        "x_plus": (b, 0.0),
        "x_minus": (-b, 0.0),
        "y_plus": (0.0, b),
        "y_minus": (0.0, -b),
    }
    values = {}
    for name, (x, y) in points.items():
        ex, ey, _ = aperture_field(sol, np.array([x]), np.array([y]))
        values[name] = {
            "Ex": ex[0], "Ey": ey[0],
            "amplitude": float(np.hypot(abs(ex[0]), abs(ey[0]))),
            "phase_Ey_deg": float(np.degrees(np.angle(ey[0]))),
        }
    center = values["center"]
    edge = values["y_plus"]
    amplitude_drop = 20.0 * np.log10(edge["amplitude"] / center["amplitude"])
    phase_difference = (edge["phase_Ey_deg"] - center["phase_Ey_deg"] + 180.0) % 360.0 - 180.0
    return {
        "points": values,
        "amplitude_drop_E_dB": amplitude_drop,
        "phase_difference_E_deg": phase_difference,
    }


def power_groups(sol):
    """Puissances diagonales TE/TM et terme croisé dans V†YfsV."""
    nte = sol.nte
    V = sol.V
    Y = sol.Y_fs
    V_te = V[:nte]
    V_tm = V[nte:]
    P_te = 0.5 * np.real(np.vdot(V_te, Y[:nte, :nte] @ V_te))
    P_tm = 0.5 * np.real(np.vdot(V_tm, Y[nte:, nte:] @ V_tm))
    cross = 0.5 * np.real(
        np.vdot(V_te, Y[:nte, nte:] @ V_tm)
        + np.vdot(V_tm, Y[nte:, :nte] @ V_te)
    )
    total = P_te + P_tm + cross
    return {
        "TE": P_te, "TM": P_tm, "cross": cross, "total": total,
        "TE_percent": 100.0 * P_te / total,
        "TM_percent": 100.0 * P_tm / total,
        "cross_percent": 100.0 * cross / total,
    }


def print_summary(title, summary):
    print(f"\n{title}")
    print(f"  Gamma = {summary['Gamma_dB']:.4f} dB, arg = {summary['Gamma_arg_deg']:.2f} deg")
    print(f"  D = {summary['D_dBi']:.4f} dBi, eta_ap = {summary['eta_ap']:.6f}")
    print(f"  eta_r = {summary['eta_r']:.6f}, eta_m = {summary['eta_m']:.6f}, eta_tot = {summary['eta_tot']:.6f}")
    print(f"  P_inc = {summary['P_inc']:.6e}, P_ref = {summary['P_ref']:.6e}, P_rad = {summary['P_rad']:.6e}")
    print(f"  power_error = {summary['power_error']:.3e}, condition = {summary['condition']:.3f}")


def write_json(path, value):
    def convert(obj):
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [convert(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return convert(obj.tolist())
        if isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        if isinstance(obj, (np.floating, float)):
            return float(obj)
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        if isinstance(obj, (np.complexfloating, complex)):
            return [float(np.real(obj)), float(np.imag(obj))]
        return obj
    path.write_text(json.dumps(convert(value), indent=2, ensure_ascii=False))


def run_convergence():
    ns_values = (8, 12, 18, 24, 36, 48, 64, 96)
    na_values = (4, 6, 8, 10, 12, 16, 20, 24)
    rows_ns = []
    for nsec in ns_values:
        print(f"Convergence Ns={nsec}", flush=True)
        sol = solve(nsec=nsec)
        rows_ns.append(summarize(sol, extended=False))
        del sol
        gc.collect()
    rows_na = []
    for na in na_values:
        print(f"Convergence Na={na}", flush=True)
        sol = solve(nte=na // 2, ntm=na // 2)
        rows_na.append(summarize(sol, extended=False))
        del sol
        gc.collect()
    print("Sans modes TM", flush=True)
    sol_tm0 = solve(nte=6, ntm=0)
    summary_tm0 = summarize(sol_tm0)
    np.savez(
        OUT / "lot5_convergence.npz",
        ns_values=np.array(ns_values),
        na_values=np.array(na_values),
        ns_Gamma_dB=np.array([r["Gamma_dB"] for r in rows_ns]),
        ns_D_dBi=np.array([r["D_dBi"] for r in rows_ns]),
        ns_eta_tot=np.array([r["eta_tot"] for r in rows_ns]),
        na_Gamma_dB=np.array([r["Gamma_dB"] for r in rows_na]),
        na_D_dBi=np.array([r["D_dBi"] for r in rows_na]),
        na_eta_tot=np.array([r["eta_tot"] for r in rows_na]),
        tm0_Gamma_dB=summary_tm0["Gamma_dB"],
        tm0_D_dBi=summary_tm0["D_dBi"],
    )
    write_json(
        OUT / "lot5_convergence.json",
        {"Ns": rows_ns, "Na": rows_na, "TM0": summary_tm0},
    )
    for label, rows in (("Ns", rows_ns), ("Na", rows_na)):
        print(f"\nConvergence {label}")
        for row in rows:
            key = "nsec" if label == "Ns" else "na"
            print(f"  {row[key]:3d}  Gamma={row['Gamma_dB']:8.3f} dB  D={row['D_dBi']:7.3f} dBi  eta_tot={row['eta_tot']:.6f}")
    print(f"TM0 : Gamma={summary_tm0['Gamma_dB']:.3f} dB, D={summary_tm0['D_dBi']:.3f} dBi")


def spectral_components(fs):
    """Matrices et noyaux réutilisés pour les tableaux de bandes."""
    alpha, w_alpha = gauss_legendre(0.0, 0.5 * np.pi, fs.nth)
    kt_alpha = fs.k0 * np.sin(alpha)
    K_alpha = fs.kernel_average(kt_alpha)
    weights_alpha = fs.k0 * np.sin(alpha) * w_alpha
    Y_prop = np.einsum("k,kij->ij", weights_alpha, K_alpha, optimize=True) / (
        2.0 * np.pi * fs.omega * mu0
    )

    u, w_u = gauss_legendre(0.0, fs.umax, fs.nu)
    kt_u = fs.k0 * np.cosh(u)
    K_u = fs.kernel_average(kt_u)
    weights_u = 1j * fs.k0 * np.cosh(u) * w_u
    Y_evan = np.einsum("k,kij->ij", weights_u, K_u, optimize=True) / (
        2.0 * np.pi * fs.omega * mu0
    )
    return {
        "alpha": alpha, "weights_alpha": weights_alpha, "K_alpha": K_alpha,
        "u": u, "weights_u": weights_u, "K_u": K_u,
        "Y_prop": Y_prop, "Y_evan": Y_evan,
    }


def run_yfs():
    modes = [
        CircularMode("TE", 1, 1, B_APERTURE, F_REFERENCE),
        CircularMode("TE", 1, 2, B_APERTURE, F_REFERENCE),
        CircularMode("TM", 1, 1, B_APERTURE, F_REFERENCE),
        CircularMode("TM", 1, 2, B_APERTURE, F_REFERENCE),
    ]
    fs = FreeSpaceAdmittance(modes, F_REFERENCE)
    parts = spectral_components(fs)
    Y = parts["Y_prop"] + parts["Y_evan"]
    checks = fs.checks(Y)
    Gff = fs.far_field_conductance()
    alpha_bands = (0.0, 15.0, 30.0, 45.0, 90.0)
    u_bands = (0.0, 1.0, 2.0, 3.0, 4.0)
    band_re = []
    for left, right in zip(alpha_bands[:-1], alpha_bands[1:]):
        mask = (np.degrees(parts["alpha"]) >= left) & (np.degrees(parts["alpha"]) < right)
        contribution = np.einsum(
            "k,kij->ij", parts["weights_alpha"][mask], parts["K_alpha"][mask], optimize=True
        ) / (2.0 * np.pi * fs.omega * mu0)
        band_re.append(contribution)
    band_im = []
    for left, right in zip(u_bands[:-1], u_bands[1:]):
        mask = (parts["u"] >= left) & (parts["u"] < right)
        contribution = np.einsum(
            "k,kij->ij", parts["weights_u"][mask], parts["K_u"][mask], optimize=True
        ) / (2.0 * np.pi * fs.omega * mu0)
        band_im.append(contribution)
    band_re = np.array(band_re)
    band_im = np.array(band_im)
    np.savez(
        OUT / "lot5_yfs.npz",
        Y=Y, Y_prop=parts["Y_prop"], Y_evan=parts["Y_evan"],
        Yq=np.array([m.Y for m in modes]),
        band_re=band_re, band_im=band_im,
        alpha_bands=np.array(alpha_bands), u_bands=np.array(u_bands),
        Gff=Gff,
        symmetry_error=checks["symmetry_error"],
        min_eigenvalue=checks["min_eigenvalue_ReY"],
        Gff_error=np.max(np.abs(np.real(Y) - np.real(Gff))),
        prop_band_error=np.max(np.abs(np.sum(band_re, axis=0) - parts["Y_prop"])),
        evan_band_error=np.max(np.abs(np.sum(band_im, axis=0) - parts["Y_evan"])),
    )
    summary = {
        "Y": Y, "Y_prop": parts["Y_prop"], "Y_evan": parts["Y_evan"],
        "Yq": np.array([m.Y for m in modes]),
        "band_re": band_re, "band_im": band_im,
        "alpha_bands": alpha_bands, "u_bands": u_bands,
        "checks": checks,
        "Gff_error": float(np.max(np.abs(np.real(Y) - np.real(Gff)))),
        "prop_band_error": float(np.max(np.abs(np.sum(band_re, axis=0) - parts["Y_prop"]))),
        "evan_band_error": float(np.max(np.abs(np.sum(band_im, axis=0) - parts["Y_evan"]))),
    }
    write_json(OUT / "lot5_yfs.json", summary)
    print("\nYFS 4 modes")
    print("Re(Y) =\n", np.real(Y))
    print("Im(Y) =\n", np.imag(Y))
    print("Contrôles :", checks, "Gff_error =", summary["Gff_error"])
    print("Erreurs de somme des bandes :", summary["prop_band_error"], summary["evan_band_error"])


def run_sweep():
    frequencies = np.arange(26e9, 40.1e9, 2e9)
    rows = []
    for frequency in frequencies:
        print(f"Balayage f={frequency / 1e9:.0f} GHz", flush=True)
        sol = solve(frequency=frequency)
        rows.append(summarize(sol, extended=False))
        del sol
        gc.collect()
    data = {
        "frequency": frequencies,
        "Gamma_dB": np.array([r["Gamma_dB"] for r in rows]),
        "D_dBi": np.array([r["D_dBi"] for r in rows]),
        "eta_ap": np.array([r["eta_ap"] for r in rows]),
        "eta_tot": np.array([r["eta_tot"] for r in rows]),
    }
    np.savez(OUT / "lot5_sweep.npz", **data)
    write_json(OUT / "lot5_sweep.json", {"rows": rows, **data})
    for row in rows:
        print(f"  {row['frequency'] / 1e9:.0f} GHz  Gamma={row['Gamma_dB']:.3f} dB  D={row['D_dBi']:.3f} dBi  eta_ap={row['eta_ap']:.4f}  eta_tot={row['eta_tot']:.6f}")
    return data


def make_figures(reference, sweep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    REPORT.mkdir(exist_ok=True)
    for name in ("fig_patterns.pdf", "fig_aperture.pdf", "fig_sweep.pdf"):
        source = REPORT / name
        if source.exists():
            (OUT / "lot5_figures").mkdir(exist_ok=True)
            (OUT / "lot5_figures" / name.replace(".pdf", "_old.pdf")).write_bytes(source.read_bytes())

    sol = solve()
    theta, D_E, D_H = pattern_cuts(sol, ntheta=721)
    D_ref = axis_directivity(sol)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(np.degrees(theta), 10 * np.log10(D_E / D_ref), label=r"plan E ($\varphi=90^\circ$)")
    ax.plot(np.degrees(theta), 10 * np.log10(D_H / D_ref), "--", label=r"plan H ($\varphi=0^\circ$)")
    ax.axhline(-3.0, color="gray", linestyle=":", linewidth=1.0)
    ax.set(xlabel=r"$\vartheta$ (deg)", ylabel="directivité normalisée (dB)", xlim=(0, 90), ylim=(-40, 2))
    ax.grid(True, alpha=0.35)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(REPORT / "fig_patterns.pdf")
    plt.close(fig)

    n = 241
    x_mm = np.linspace(-15.0, 15.0, n)
    y_mm = np.linspace(-15.0, 15.0, n)
    X, Y = np.meshgrid(x_mm, y_mm)
    Ex, Ey, mask = aperture_field(sol, X * 1e-3, Y * 1e-3)
    amplitude = np.hypot(np.abs(Ex), np.abs(Ey))
    amplitude = np.where(mask, amplitude / np.nanmax(amplitude), np.nan)
    phase_center = np.angle(Ey[n // 2, n // 2])
    phase_relative = (np.degrees(np.angle(Ey) - phase_center) + 180.0) % 360.0 - 180.0
    phase = np.where(mask, phase_relative, np.nan)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
    image0 = axes[0].imshow(amplitude, extent=(-15, 15, -15, 15), origin="lower", vmin=0.0, vmax=1.0, cmap="viridis")
    axes[0].set_title(r"$|\vec E_a|$ normalisé")
    axes[0].set(xlabel="x (mm)", ylabel="y (mm)")
    fig.colorbar(image0, ax=axes[0])
    image1 = axes[1].imshow(phase, extent=(-15, 15, -15, 15), origin="lower", vmin=-180, vmax=180, cmap="RdBu_r")
    axes[1].set_title(r"phase relative de $E_y$ (deg)")
    axes[1].set(xlabel="x (mm)", ylabel="y (mm)")
    fig.colorbar(image1, ax=axes[1])
    fig.tight_layout()
    fig.savefig(REPORT / "fig_aperture.pdf")
    plt.close(fig)

    frequencies = sweep["frequency"] / 1e9
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    axes[0].plot(frequencies, sweep["Gamma_dB"], marker="o")
    axes[0].set(xlabel="f (GHz)", ylabel=r"$|\Gamma|$ (dB)")
    axes[0].grid(True, alpha=0.35)
    axes[1].plot(frequencies, sweep["D_dBi"], marker="o", label=r"$D_{max}$ (dBi)")
    axes[1].set(xlabel="f (GHz)", ylabel=r"$D_{max}$ (dBi)")
    axes[1].grid(True, alpha=0.35)
    right = axes[1].twinx()
    right.plot(frequencies, sweep["eta_ap"], marker="s", linestyle="--", color="darkorange", label=r"$\eta_{ap}$")
    right.set_ylabel(r"$\eta_{ap}$")
    lines = axes[1].get_lines() + right.get_lines()
    axes[1].legend(lines, [line.get_label() for line in lines], loc="lower left")
    fig.tight_layout()
    fig.savefig(REPORT / "fig_sweep.pdf")
    plt.close(fig)
    del sol
    gc.collect()


def main():
    stages = sys.argv[1:] or ["reference", "convergence", "yfs", "sweep", "figures"]
    reference = None
    sweep = None
    if "reference" in stages:
        _, reference = run_reference()
    if "convergence" in stages:
        run_convergence()
    if "yfs" in stages:
        run_yfs()
    if "sweep" in stages:
        sweep = run_sweep()
    if "figures" in stages:
        if reference is None:
            reference = json.loads((OUT / "lot5_reference.json").read_text())
        if sweep is None:
            sweep = dict(np.load(OUT / "lot5_sweep.npz"))
        make_figures(reference, sweep)


if __name__ == "__main__":
    main()
