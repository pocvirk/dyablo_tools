#!/usr/bin/env python3
"""Multi-run version of the dashboard: the same dashboard_rc plots (xHII, xHI, Gamma, tau_es, CSFRD, UV LF) with one
curve per run (observations drawn once), stellar mass - halo mass and fesc(R200) (ray-traced and M1 flux) per run,
and the per-run halo SFH / HMF panels side by side. Reads what run_dashboard.py wrote in each <rundir>/dashboard
(averages.txt, halos_iterN.txt, galaxies_iterN.npz), so run that first, with --snap at the redshifts to compare.

  python -I compare_dashboard.py --out DIR [--z 7.7] [--ref DYABLO_RUN] rundir1[:label1] rundir2[:label2] ...
A RAMSES-RT run directory (output_* dirs, no last.ini) is read through ramses_run.RamsesRun (dashboard made with
run_dashboard.py --ref); its emission model reference is --ref or the first dyablo run of the list.

Output: DIR/*.png (+ pdf) and DIR/dashboard_compare.pdf (all pages).
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import PolyCollection
from matplotlib.container import ErrorbarContainer
from matplotlib.backends.backend_pdf import PdfPages
import astropy.units as u

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dashboard_reio_dyablo.run import DyabloRun  # noqa: E402
from dashboard_reio_dyablo.averages import COLUMNS, GAMMA_COLUMNS, XCUT_GAMMA, GAMMA_NOTE, gamma_ratio  # noqa: E402
from dashboard_reio_dyablo.rc import dashboard_tools_averages as dbt  # noqa: E402
from dashboard_reio_dyablo.rc import dashboard_tools_galaxies as dbtg  # noqa: E402
from dashboard_reio_dyablo.galaxies import behroozi19_smhm, stefanon21_shmr, read17_smhm  # noqa: E402

COLORS = ["k", "C0", "C1", "C2", "C3", "C4", "C5", "C6", "C8", "C9"]


def overlay(calls, out):
    """calls: [(label, color, f)], f draws one run with a dashboard_rc function (which also draws observations and
    saves). Observations are kept from the first call only; each run's curve gets its color and label."""
    save, close = plt.savefig, plt.close
    plt.figure(figsize=(7, 5))
    try:
        plt.savefig = lambda *a, **k: None
        plt.close = lambda *a, **k: None
        for i, (lab, col, f) in enumerate(calls):
            ax = plt.gca()
            before, cbefore = set(ax.get_children()), list(ax.containers)
            f()
            ax = plt.gca()
            new = [a for a in ax.get_children() if a not in before]
            newc = [c for c in ax.containers if c not in cbefore]
            errl = {l for c in newc if isinstance(c, ErrorbarContainer) for l in c.get_children()}
            alts = [a for a in new if isinstance(a, Line2D) and a.get_gid() == "alt"]   # 2nd estimate of the run, kept
            for l in alts:
                l.set_color(col)
            lines = [a for a in new if isinstance(a, Line2D) and a not in errl and a not in alts]
            sim = lines[0] if lines else None
            bands = [a for a in new if isinstance(a, PolyCollection) and a.get_label().startswith("_")]
            if sim is not None:
                sim.set_color(col); sim.set_label(lab); sim.set_linewidth(1.6)
            for b in bands:
                b.set_facecolor(col); b.set_alpha(0.12)
            if i > 0:                                           # observations already drawn by the first run
                for c in newc:
                    c.remove()
                for a in new:
                    if a is not sim and a not in bands and a not in alts and a is not ax.get_legend() and a.axes is not None:
                        try:
                            a.remove()
                        except (ValueError, NotImplementedError):
                            pass
        plt.gca().legend(fontsize=7)
    finally:
        plt.savefig, plt.close = save, close
    plt.savefig(out + ".pdf"); plt.savefig(out + ".png", dpi=110)
    plt.close()


def pick(files, z):
    zs = [float(re.search(r"z=([0-9.]+)", open(f).readline()).group(1)) for f in files]
    return files[int(np.argmin(np.abs(np.array(zs) - z)))] if files else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="rundir[:label]")
    p.add_argument("--out", required=True)
    p.add_argument("--z", type=float, default=7.7, help="redshift of the galaxy plots (closest analysed snapshot)")
    p.add_argument("--ref", help="dyablo run directory used as reference for RAMSES-RT runs (dirs without last.ini)")
    p.add_argument("--title", help="caption written at the bottom-left of every figure (e.g. the series / recipe family)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.title:     # stamp the caption once per figure, whatever path saves it (plt.savefig, PdfPages)
        import matplotlib.figure as _mf
        _save = _mf.Figure.savefig

        import textwrap

        def _stamped(fig, *args, **kw):     # caption below the axes, wrapped to the figure width; canvas grows to fit
            if not getattr(fig, "_cmp_title", False):
                w = max(40, int(fig.get_figwidth() * 72 / (0.6 * 9)))
                fig.text(0.01, -0.01, textwrap.fill(a.title, w), ha="left", va="top", fontsize=9, color="0.25")
                fig._cmp_title = True
            kw.setdefault("bbox_inches", "tight")
            return _save(fig, *args, **kw)
        _mf.Figure.savefig = _stamped
    R = []
    for i, s in enumerate(a.runs):
        d, _, lab = s.partition(":")
        if not os.path.exists(os.path.join(d, "last.ini")) and glob.glob(os.path.join(d, "output_*")):
            from dashboard_reio_dyablo.ramses_run import RamsesRun     # RAMSES-RT run (ramses_run.py)
            run = RamsesRun(d, a.ref or next(x.partition(":")[0] for x in a.runs
                                             if os.path.exists(os.path.join(x.partition(":")[0], "last.ini"))))
        else:
            run = DyabloRun(d)
        dash = os.path.join(d, "dashboard")
        cat = pick(sorted(glob.glob(f"{dash}/halos_iter*.txt")), a.z)
        npz = cat.replace("halos_", "galaxies_").replace(".txt", ".npz") if cat else None
        R.append(dict(dir=d, run=run, lab=lab or run.prefix, col=COLORS[i % len(COLORS)],
                      av=np.genfromtxt(f"{dash}/averages.txt", names=COLUMNS), cat=cat,
                      gam=np.genfromtxt(f"{dash}/gamma_ion_x{XCUT_GAMMA:g}.txt", names=GAMMA_COLUMNS)
                      if os.path.exists(f"{dash}/gamma_ion_x{XCUT_GAMMA:g}.txt") else None,
                      gal=np.load(npz) if npz and os.path.exists(npz) else None))
        print(f"{R[-1]['lab']}: {cat}, galaxies npz: {R[-1]['gal'] is not None}")
    mr = lambda s: s.replace("_", r"\_").replace(" ", r"\ ")
    K = 6.38e22 * 3.e8 * 2.493e-22                               # as averages.plot_averages
    o = lambda n: os.path.join(a.out, n)
    # IGM
    overlay([(r["lab"], r["col"], lambda r=r: dbt.plotxhii(r["av"]["z"], r["av"]["xHII_V"], dir="", simname=mr(r["lab"])))
             for r in R], o("xHII"))
    overlay([(r["lab"], r["col"], lambda r=r: dbt.plotxhi(r["av"]["z"], 1 - r["av"]["xHII_V"], dir="", simname=mr(r["lab"])))
             for r in R], o("xHI"))
    # Gamma of ionized regions: cells with x_HII > XCUT_GAMMA (dashboard gamma_ion_x0.99.txt, from the snapshots);
    # runs without that file fall back to the x_HII > 0.5 average of averages.txt, named in the title
    # solid: x_HII > XCUT_GAMMA cells; dashed: Gamma_V / xHII_V (ramses-cudaton estimate) from averages.txt
    def gplot(r):
        g = r["gam"]
        zr, gr = gamma_ratio(r["av"])
        if g is not None and (np.atleast_1d(g["f_ion"]) > 0).any():
            g = np.atleast_1d(g)[np.atleast_1d(g["f_ion"]) > 0]
            return dbt.plotgamma(g["z"], g["Gamma_ion"] / K, np.ones(len(g)), dir="", simname=mr(r["lab"]), z2=zr, gamma2=gr)
        return dbt.plotgamma(zr, gr / K, np.ones(len(zr)), dir="", simname=mr(r["lab"]))
    fb = [r["lab"] for r in R if r["gam"] is None or not (np.atleast_1d(r["gam"]["f_ion"]) > 0).any()]
    gnote = GAMMA_NOTE + (f"\n({len(fb)} run(s) without snapshot pass: solid = " + r"$\Gamma_V / x_{HII,V}$)" if fb else "")
    overlay([(r["lab"], r["col"], lambda r=r: (gplot(r), plt.title(gnote, fontsize=9))) for r in R], o("gamma"))
    overlay([(r["lab"], r["col"], lambda r=r: dbt.plottaues(r["av"]["z"], 0.76 * r["av"]["xnH"], dir="", simname=mr(r["lab"])))
             for r in R], o("tau_planck"))
    # galaxies
    G = [r for r in R if r["gal"] is not None]
    if G:
        def csfrd(r):
            dbtg.set_cosmology(r["run"].cosmo); g = r["gal"]
            dbtg.plotCSFRD(g["sage"] * u.Myr, g["sm_init"], float(g["cuage"]) * u.Myr, float(g["boxh"]), float(g["H0"]),
                           dir="", simname=r["lab"])
        overlay([(r["lab"], r["col"], lambda r=r: csfrd(r)) for r in G], o("CSFRD"))
        def uvlf(r):
            g = r["gal"]; m = g["mags"]
            dbtg.plot_LF(m[m > -99], np.float64(g["z"]), float(g["boxh"]), float(g["H0"]), np.float64(g["z"]), dir="", simname=r["lab"])
        overlay([(r["lab"], r["col"], lambda r=r: uvlf(r)) for r in G], o(f"UVLF_z={a.z:g}"))
    # SMHM + fesc
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    zc = None
    for r in R:
        if r["cat"] is None:
            continue
        zc = float(re.search(r"z=([0-9.]+)", open(r["cat"]).readline()).group(1))
        c = np.loadtxt(r["cat"])
        mh, ms, nd, fe = c[:, 4], c[:, 7], c[:, 9], c[:, 10]
        frt = c[:, 15] if c.shape[1] > 15 else np.full(len(mh), np.nan)
        bins = np.logspace(7, 11, 17); bc = np.sqrt(bins[1:] * bins[:-1])
        s = ms > 0
        med = [np.median(ms[s & (mh >= lo) & (mh < hi)]) if (s & (mh >= lo) & (mh < hi)).sum() >= 3 else np.nan
               for lo, hi in zip(bins[:-1], bins[1:])]
        ax[0].loglog(bc, med, "-o", ms=3, color=r["col"], label=f"{r['lab']} (median, halos with stars)")
        for f, ls, tag in ((frt, "-", "ray-traced"), (fe, "--", "M1 flux")):
            k0 = np.isfinite(f) & (nd > 0)
            if not k0.any():
                continue
            fm = [np.sum(f[k0 & (mh >= lo) & (mh < hi)] * nd[k0 & (mh >= lo) & (mh < hi)]) / np.sum(nd[k0 & (mh >= lo) & (mh < hi)])
                  if (k0 & (mh >= lo) & (mh < hi)).sum() >= 3 else np.nan for lo, hi in zip(bins[:-1], bins[1:])]
            glob_ = np.sum(f[k0] * nd[k0]) / np.sum(nd[k0])
            ax[1].loglog(bc, fm, ls, marker="o" if ls == "-" else None, ms=3, color=r["col"],
                           label=f"{r['lab']} {tag} (global {glob_:.3f})")
    mhg = np.logspace(9, 12, 200); okb = mhg >= 10**10.5
    if zc is not None:
        ax[0].loglog(mhg[okb], behroozi19_smhm(mhg[okb], zc), color="0.4", lw=2, label=f"Behroozi+19 z={zc:.1f}")
        ax[0].loglog(mhg[~okb], behroozi19_smhm(mhg[~okb], zc), ":", color="0.4", lw=2, label="  (extrapolated)")
        t = stefanon21_shmr(); zs = np.unique(t[:, 0]); rr = t[t[:, 0] == zs[np.argmin(np.abs(zs - zc))]]
        ax[0].errorbar(10**rr[:, 2], 10**rr[:, 1] / 1.7, fmt="s", color="g", ms=5, label="Stefanon+21 (/1.7, Chabrier)")
    rd = read17_smhm()
    ax[0].errorbar(rd[:, 2], rd[:, 0], xerr=[rd[:, 4], rd[:, 3]], yerr=rd[:, 1], fmt="D", mfc="none", color="0.3", ms=5,
                   label="Read+17 z=0 field dwarfs")
    shmr = 2 * 0.0297 / ((mhg / 10**11.5)**-1.35 + (mhg / 10**11.5)**0.4) / 1.7
    ax[0].loglog(mhg, shmr * mhg, "g--", lw=1, label="Stefanon+21 fit z~6-10 (/1.7)")
    ax[0].set(xlabel=r"$M_h$ [M$_\odot$]", ylabel=r"$M_\star$ [M$_\odot$]", xlim=(1e7, 1e11), ylim=(1e3, 1e10),
              title=f"stellar mass - halo mass z~{a.z:g}")
    ax[1].plot([1e9], [0.5], "k*", ms=14, label="CoDa: fesc(1e9) ~ 0.5")
    ax[1].plot([1e10, 1e10], [0.02, 0.05], "k-", lw=5, label="CoDa: fesc(1e10) ~ 0.02-0.05")
    ax[1].set(xlabel=r"$M_h$ [M$_\odot$]", ylabel=r"photon-weighted $f_{\rm esc}(R_{200})$", ylim=(1e-4, 1.2), yscale="log",
              xlim=(1e7, 2e10), title=f"ionizing escape fraction z~{a.z:g}: ray-traced (solid), M1 flux (dashed)\ngaps: mass bins with < 3 halos emitting ionizing photons at the snapshot")
    for x in ax:
        x.grid(alpha=0.3); x.legend(fontsize=7)
    plt.savefig(o(f"smhm_fesc_z={a.z:g}.pdf")); plt.savefig(o(f"smhm_fesc_z={a.z:g}.png"), dpi=110); plt.close()
    # per-run panels (halo SFH, HMF, flows) side by side
    for kind in ("Halo_SFR_M_z", "HMF", "flows"):
        imgs = []
        for r in R:
            f = pick(sorted(glob.glob(os.path.join(r["dir"], "dashboard", "PDFs", f"{kind}_z=*.png"))), a.z) if False else None
            cand = sorted(glob.glob(os.path.join(r["dir"], "dashboard", "PDFs", f"{kind}_z=*.png")))
            if cand:
                zz = [float(re.search(r"z=([0-9.]+)\.png", c).group(1)) for c in cand]
                imgs.append((r["lab"], cand[int(np.argmin(np.abs(np.array(zz) - a.z)))]))
        if kind == "HMF":
            imgs = imgs[:1]                                     # same ICs: one is enough
        if not imgs:
            continue
        n = len(imgs); nc = min(n, 3); nr = int(np.ceil(n / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(6 * nc, 4.6 * nr), squeeze=False, constrained_layout=True)
        for x in axs.flat:
            x.axis("off")
        for x, (lab, f) in zip(axs.flat, imgs):
            x.imshow(plt.imread(f)); x.set_title(lab, fontsize=10)
        plt.savefig(o(f"{kind}_z={a.z:g}.png"), dpi=110); plt.close()
    # all pages in one pdf
    order = ["xHII", "xHI", "gamma", "tau_planck", "CSFRD", f"UVLF_z={a.z:g}", f"smhm_fesc_z={a.z:g}",
             f"Halo_SFR_M_z_z={a.z:g}", f"HMF_z={a.z:g}", f"flows_z={a.z:g}"]
    with PdfPages(o("dashboard_compare.pdf")) as pdf:
        for n in order:
            f = o(n + ".png")
            if os.path.exists(f):
                im = plt.imread(f)
                fig = plt.figure(figsize=(im.shape[1] / 110, im.shape[0] / 110))
                plt.imshow(im); plt.axis("off"); plt.subplots_adjust(0, 0, 1, 1)
                pdf.savefig(fig); plt.close(fig)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
