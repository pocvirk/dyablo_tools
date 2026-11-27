"""IGM averages of a dyablo run, in the form the ramses-cudaton dashboard (rc/dashboard_tools_averages.py) plots.

One row per grid snapshot, cached in <out>/averages/iterNNNNNNN.csv so that re-running on a growing run only
reads the new snapshots. Columns:
  aexp z xHII_V xHII_M nH xnH Gamma_V Gamma_ion f_ion S T
  - xHII_V / xHII_M: volume / mass weighted x_HII = rho_HII/rho
  - nH, xnH: volume averages of n_H and x_HII n_H, physical cm^-3 (dyablo cosmo_reio is H only: n_H = rho/m_p)
  - Gamma_V: volume average of Gamma_HI = sigma_N c_rad n_gamma over all cells (s^-1, physical, reduced c_rad as in the code)
  - Gamma_ion: same, over ionized cells only (x_HII > 0.5) -- what Lya-forest measurements probe
  - S: intrinsic ionizing photon rate of the box (photons/s): source_model = constant: spawn_rate x mass of stars younger
    than t_life (src field); source_model = bpass: integral of the photon rate density src_ndot
  - T: volume-weighted temperature (K) when the snapshot has the fields for it, else NaN

(2026-11-20) If the run wrote a runtime averages file (dyablo [run] dump_averages = true -> <outputDir>/averages.txt, one row
per time step, AveragesLogger), it is used instead: snapshots are read only for the part of the run it does not cover
(a run switched to dump_averages after its start).
"""
import os

import numpy as np

from .run import MP, MPC

COLUMNS = ["iter", "aexp", "z", "xHII_V", "xHII_M", "nH", "xnH", "Gamma_V", "Gamma_ion", "f_ion", "S", "T"]


def snapshot_averages(run, grid_file):
    a = run.snapshot_aexp(grid_file)
    d = run.read_grid(grid_file, ["rho", "rho_HII", "e_rad", "src", "src_ndot"])
    v = d["vol"]
    x = d["rho_HII"] / d["rho"]
    vt = v.sum()
    m = d["rho"] * v
    # rho is supercomoving density (code kg/m3 x length^-3 scaling): physical = code / a^3
    nh = d["rho"] / MP / a**3 * 1e-6                       # cm^-3, physical
    gam = run.sigma_n * run.c_rad * d["e_rad"] / a**3      # e_rad: photons per m^3 (supercomoving) -> s^-1
    ion = x > 0.5
    s = np.nan
    if run.source_model == "bpass":
        if "src_ndot" in d:   # supercomoving photons/m^3/code time -> photons/s
            s = np.sum(d["src_ndot"] * v) * MPC**3 / (a**2 * run.t_unit)
    elif "src" in d:
        mstar_young = np.sum(d["src"] * v) * (MPC / run.l_unit)**3 * run.m_unit / 1.98847e30   # Msun
        s = run.spawn_rate * mstar_young
    return dict(aexp=a, z=1 / a - 1,
                xHII_V=np.sum(x * v) / vt, xHII_M=np.sum(x * m) / m.sum(),
                nH=np.sum(nh * v) / vt, xnH=np.sum(x * nh * v) / vt,
                Gamma_V=np.sum(gam * v) / vt,
                Gamma_ion=np.sum(gam[ion] * v[ion]) / v[ion].sum() if ion.any() else 0.0,
                f_ion=v[ion].sum() / vt, S=s, T=np.nan)


def _averages_row(run, it, grid_file):
    r = snapshot_averages(run, grid_file)
    r["iter"] = it
    return [r[c] for c in COLUMNS]


RUNTIME_HEADER = "# aexp one nH x xnH T Gamma S num_stars Gamma_ion f_ion heat lmax ncells iter"


def runtime_averages(run):
    """the run's runtime averages.txt (dyablo AveragesLogger) as rows in COLUMNS order, or None.
    Duplicate iterations (a restart that redid some steps) keep the last row written."""
    for d in dict.fromkeys([getattr(run, "outdir", run.rundir), run.rundir]):
        f = os.path.join(d, "averages.txt")
        if not os.path.exists(f):
            continue
        with open(f) as fh:
            if not fh.readline().startswith(RUNTIME_HEADER):     # e.g. a RAMSES-cudaton averages.txt
                continue
        t = np.atleast_2d(np.loadtxt(f, comments="#"))
        if t.size == 0:
            return None
        names = RUNTIME_HEADER[2:].split()
        c = {n: t[:, i] for i, n in enumerate(names)}
        _, last = np.unique(c["iter"][::-1], return_index=True)   # last occurrence of each iteration
        k = len(t) - 1 - last
        k = k[np.argsort(c["iter"][k])]
        nh = c["nH"][k]
        return np.column_stack([c["iter"][k], c["aexp"][k], 1 / c["aexp"][k] - 1, c["x"][k],
                                np.where(nh > 0, c["xnH"][k] / np.where(nh > 0, nh, 1), np.nan), nh, c["xnH"][k],
                                c["Gamma"][k], c["Gamma_ion"][k], c["f_ion"][k], c["S"][k], c["T"][k]])
    return None


def compute_averages(run, outdir, stride=1, nproc=1, verbose=True):
    """averages table (structured numpy array): the run's runtime averages.txt when it exists (one row per step), else
    one row per snapshot, reusing the per-snapshot cache.
    The snapshot pass is I/O bound (~13 s per 50M-cell snapshot on one Lustre OST): nproc > 1 reads snapshots in parallel."""
    rt = runtime_averages(run)
    snaps = run.snapshots()[::stride]
    if rt is not None:
        a0, it0 = rt[0, 1], rt[0, 0]
        snaps = [s for s in snaps if s[0] < it0]       # by iteration: the dashboard's snapshot aexp differs from the code's by ~1e-6
        if verbose:
            print(f"  runtime averages.txt: {len(rt)} steps from a = {a0:.5f}; {len(snaps)} earlier snapshots read for the start",
                  flush=True)
    elif verbose:
        print("  no runtime averages.txt ([run] dump_averages): IGM history from the snapshots (coarser sampling)", flush=True)
    cache = os.path.join(outdir, "averages")
    os.makedirs(cache, exist_ok=True)
    cached = lambda it, g: os.path.join(cache, f"iter{it:07d}.csv")  # noqa: E731
    todo = [(it, g) for it, g, _ in snaps
            if not (os.path.exists(cached(it, g)) and os.path.getmtime(cached(it, g)) > os.path.getmtime(g))]
    if todo:
        if nproc > 1:
            from multiprocessing import Pool
            with Pool(min(nproc, len(todo))) as pool:
                rows = pool.starmap(_averages_row, [(run, it, g) for it, g in todo])
        else:
            rows = [_averages_row(run, it, g) for it, g in todo]
        for (it, g), row in zip(todo, rows):
            np.savetxt(cached(it, g), [row], delimiter=",", header=",".join(COLUMNS), comments="")
            if verbose:
                print(f"  averages iter {it:7d} z={row[2]:6.2f} xHII_V={row[3]:.4e} Gamma_ion={row[8]:.3e}", flush=True)
    rows = []
    for it, g, _ in snaps:
        r = np.genfromtxt(cached(it, g), delimiter=",", names=True)
        rows.append([float(r[c]) for c in COLUMNS])
    tab = np.array(rows).reshape(-1, len(COLUMNS))
    if rt is not None:
        tab = np.vstack([tab, rt])
    out = np.zeros(len(tab), dtype=[(c, float) for c in COLUMNS])
    for i, c in enumerate(COLUMNS):
        out[c] = tab[:, i]
    np.savetxt(os.path.join(outdir, "averages.txt"), tab, header=" ".join(COLUMNS), fmt="%.6e")
    return out


# (2026-11-23, PO) Gamma of ionized regions = average over cells with x_HII > 0.99 (Gamma_ion above uses x_HII > 0.5, as
# does the runtime AveragesLogger). Read from the snapshots (rho, rho_HII, e_rad only), cached per snapshot in
# <out>/gamma_x0.99/iterNNNNNNN.csv, table in <out>/gamma_ion_x0.99.txt.
XCUT_GAMMA = 0.99
GAMMA_COLUMNS = ["iter", "aexp", "z", "Gamma_ion", "f_ion"]


def _gamma_row(run, it, grid_file, xcut):
    a = run.snapshot_aexp(grid_file)
    d = run.read_grid(grid_file, ["rho", "rho_HII", "e_rad"])
    v = d["vol"]
    ion = d["rho_HII"] / d["rho"] > xcut
    gam = run.sigma_n * run.c_rad * d["e_rad"] / a**3
    return [it, a, 1 / a - 1, np.sum(gam[ion] * v[ion]) / v[ion].sum() if ion.any() else 0.0, v[ion].sum() / v.sum()]


def gamma_ion_history(run, outdir, xcut=XCUT_GAMMA, stride=1, nproc=1, verbose=True):
    """Gamma_HI averaged over cells with x_HII > xcut, one row per snapshot (structured array, GAMMA_COLUMNS)."""
    snaps = run.snapshots()[::stride]
    cache = os.path.join(outdir, f"gamma_x{xcut:g}")
    os.makedirs(cache, exist_ok=True)
    cached = lambda it: os.path.join(cache, f"iter{it:07d}.csv")  # noqa: E731
    todo = [(it, g) for it, g, _ in snaps if not (os.path.exists(cached(it)) and os.path.getmtime(cached(it)) > os.path.getmtime(g))]
    if todo:
        if nproc > 1:
            from multiprocessing import Pool
            with Pool(min(nproc, len(todo))) as pool:
                rows = pool.starmap(_gamma_row, [(run, it, g, xcut) for it, g in todo])
        else:
            rows = [_gamma_row(run, it, g, xcut) for it, g in todo]
        for (it, g), row in zip(todo, rows):
            np.savetxt(cached(it), [row], delimiter=",", header=",".join(GAMMA_COLUMNS), comments="")
        if verbose:
            print(f"  Gamma (x_HII > {xcut:g}): {len(todo)} new snapshots", flush=True)
    tab = np.array([np.loadtxt(cached(it), delimiter=",", skiprows=1) for it, g, _ in snaps]).reshape(-1, len(GAMMA_COLUMNS))
    np.savetxt(os.path.join(outdir, f"gamma_ion_x{xcut:g}.txt"), tab, header=" ".join(GAMMA_COLUMNS), fmt="%.6e")
    out = np.zeros(len(tab), dtype=[(c, float) for c in GAMMA_COLUMNS])
    for i, c in enumerate(GAMMA_COLUMNS):
        out[c] = tab[:, i]
    return out


GAMMA_NOTE = (rf"$\Gamma$ of ionized regions: solid = mean over cells with $x_{{HII}} > {XCUT_GAMMA:g}$, "
              r"dashed = $\Gamma_V / x_{HII,V}$")


def gamma_ratio(av):
    """(z, Gamma_V / xHII_V): the ramses-cudaton estimate of Gamma in ionized regions (Gamma ~ 0 in neutral cells)."""
    ok = (av["xHII_V"] > 0) & (av["Gamma_V"] > 0)
    return av["z"][ok], av["Gamma_V"][ok] / av["xHII_V"][ok]


def plot_averages(av, plotdir, simname, gam=None):
    """the ramses-cudaton dashboard IGM plots, fed with dyablo averages."""
    from .rc import dashboard_tools_averages as dbt
    z = av["z"]
    simname = simname.replace("_", r"\_").replace(" ", r"\ ")   # dbt puts the name inside $\mathrm{...}$
    # dbt.plotgamma/plotJ21 take a volume-averaged J21 and plot Gamma = J*K/xHII, K = 6.38e22*3e8*2.493e-22.
    # Feed J = Gamma_ion * xHII / K, so that the plotted curve is Gamma measured in ionized cells (x_HII > 0.5).
    K = 6.38e22 * 3.e8 * 2.493e-22
    J = av["Gamma_ion"] * av["xHII_V"] / K
    dbt.plotxhi(z, 1 - av["xHII_V"], dir=plotdir, simname=simname)
    dbt.plotxhii(z, av["xHII_V"], dir=plotdir, simname=simname)
    dbt.plotJ21(z, J, av["xHII_V"], dir=plotdir, simname=simname)
    zr, gr = gamma_ratio(av)
    if gam is not None and (gam["f_ion"] > 0).any():     # Gamma of ionized regions, x_HII > XCUT_GAMMA (snapshots), solid
        g = gam[gam["f_ion"] > 0]
        dbt.plotgamma(g["z"], g["Gamma_ion"] / K, np.ones(len(g)), dir=plotdir, simname=simname, note=GAMMA_NOTE, z2=zr, gamma2=gr)
    else:
        dbt.plotgamma(zr, gr / K, np.ones(len(zr)), dir=plotdir, simname=simname, note=r"$\Gamma_V / x_{HII,V}$ only (no snapshot pass)")
    if np.isfinite(av["T"]).any():
        dbt.plotTemp(z, av["T"], dir=plotdir, simname=simname)
    # dbt.plottaues divides xnH by 0.76/0.82 to add HeII electrons to an H-only n_e. dyablo's n_H = rho/m_p counts
    # all baryons as H, so pass the hydrogen part 0.76 x n_H x_HII: n_e = 0.82 rho x_HII / m_p (H + HeII).
    dbt.plottaues(z, 0.76 * av["xnH"], dir=plotdir, simname=simname)
