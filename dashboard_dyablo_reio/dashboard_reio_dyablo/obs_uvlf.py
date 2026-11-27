"""High-z UV luminosity function observations (JWST + HST legacy) for the reio dashboard (2026-11-25).

Data: aux/obs/uvlf_jwst/uvlf_compilation.txt, parsed from the arXiv HTML tables by build_compilation.py (same folder):
  Donnan+24 PRIMER (2403.03171), Whitler+25 JADES (2501.00984), Chemerynska+26 GLIMPSE lensed faint end (2509.24881),
  McLeod+26 (2604.16666), Weibel+25 PANORAMIC bright end (2507.06292), Harikane+25 spectroscopic (2406.18352, mostly lower
  limits), Finkelstein+24 CEERS (2311.04279), Franco+25 COSMOS-Web (2508.04791), Perez-Gonzalez+25 MIDIS+NGDEEP z~17/25
  (2503.15594), Bouwens+21 HST z~6-9 (2102.07775), Oesch+18 HST z~10 (1711.02090).
Consensus curve: Fontana+26 review (2610.12121) Table 1, Schechter fits to ~30 JWST UVLF papers at z = 9-14.5
  (evolving 4-parameter fit, and per-redshift fits); Perez-Gonzalez+25 Schechter fits at z ~ 17 and 25.

Functions
  load()                         -> list of dicts (ref, arxiv, z, zlo, zhi, MUV, phi, err_lo, err_hi, kind)
  schechter(M, phi_s, M_s, alpha)  Schechter function in magnitudes [mag^-1 Mpc^-3]
  consensus(M, z)                 Fontana+26 evolving fit (valid 9 <= z <= 14.5), None outside 8.5-15
  plot_obs(ax, z, ...)            overlay the data of every bin containing z (+ consensus curve)
  sim_lf(mags, box_cmpc, bins)    binned simulated LF with Poisson errors (box side in cMpc, not cMpc/h)
  uvlf_panels(runs, zs, out, ...) multi-redshift grid: one panel per target z, each run at its closest snapshot
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "aux", "obs", "uvlf_jwst", "uvlf_compilation.txt")
# Bouwens+17 HFF lensed z~6 faint end (to M_UV = -12.75), the dashboard's long-standing z = 6 reference; values in Mpc^-3 mag^-1
# (the file header says 10^-3 but the values are absolute); columns M, phi, err+, err- (negative)
B17 = os.path.join(HERE, "aux", "obs", "bouwens2016_reformatted", "z=6")
PANELS_LOWZ = (6, 7, 8)                       # PO 2026-11-25: z = 6-8 tells most of the story; default
PANELS_HIGHZ = (9, 10, 11, 12.5, 14)          # JWST z > 8: only for early-stage runs in large boxes

# Fontana+26 (arXiv:2610.12121) Table 1: log10 phi* [mag^-1 Mpc^-3], M*, alpha
FONTANA26_EVOL = dict(logphi0=-4.81, logphi1=-0.17, M0=-21.62, alpha0=-2.31)     # log phi* = logphi0 + logphi1 (z-9)
FONTANA26_BINS = {9: (-4.82, -21.70, -2.25), 10: (-4.94, -21.50, -2.28), 11: (-4.84, -21.22, -2.33),
                  12: (-5.06, -21.16, -2.27), 13.12: (-5.17, -20.95, -2.28), 14: (-5.08, -21.03, -2.30)}
# lensed z ~ 6-8 Schechter fits (log phi*, M*, alpha): Atek+26 GLIMPSE z~7 (2604.23823 Table 2), Livermore+17 HFF
# (1604.06799 Table 3), Ishigaki+18 HFF (1702.04867 Table 3)
LENSED_FITS = {"Atek+26 GLIMPSE fit": {7: (-3.68, -21.29, -1.98)},
               "Livermore+17 HFF fit": {6: (-3.647, -20.825, -2.10), 7: (-3.673, -20.802, -2.06), 8: (-3.768, -20.723, -2.01)},
               "Ishigaki+18 HFF fit": {6.5: (-3.78, -20.89, -2.15), 8: (-3.60, -20.35, -1.96)}}
PG25 = {17: (np.log10(3.55e-5), -19.0, -2.12), 25: (np.log10(1.22e-5), -18.5, -2.12)}  # Perez-Gonzalez+25 Table 4

MARK = {"Donnan+24 (PRIMER)": ("o", "C0"), "Whitler+25 (JADES)": ("s", "C1"), "Chemerynska+26 (GLIMPSE, lensed)": ("D", "C2"),
        "McLeod+26": ("^", "C3"), "Weibel+25 (PANORAMIC)": ("v", "C4"), "Harikane+25 (spec.)": ("*", "C5"),
        "Finkelstein+24 (CEERS)": ("p", "C6"), "Franco+25 (COSMOS-Web)": ("h", "C8"), "Perez-Gonzalez+25 (MIDIS+NGDEEP)": ("P", "C9"),
        "Bouwens+17 (HFF lensed)": ("o", "k"), "Bouwens+22 (HFF lensed)": ("s", "0.2"), "Atek+18 (HFF lensed)": ("d", "C7"),
        "Atek+26 (GLIMPSE, lensed)": ("H", "m"), "Bouwens+21 (HST)": ("x", "0.35"), "Oesch+18 (HST)": ("+", "0.35")}


def load(path=DATA):
    out = []
    for l in open(path):
        if l.startswith("#") or not l.strip():
            continue
        c = l.rstrip("\n").split("|")
        out.append(dict(ref=c[0], arxiv=c[1], z=float(c[2]), zlo=float(c[3]), zhi=float(c[4]), MUV=float(c[5]),
                        phi=float(c[6]), err_lo=float(c[7]), err_hi=float(c[8]), kind=c[9]))
    if os.path.exists(B17):
        for l in open(B17):
            if l.startswith("#") or not l.strip():
                continue
            M, p, ep, em = (float(x) for x in l.split(","))
            out.append(dict(ref="Bouwens+17 (HFF lensed)", arxiv="1610.00283", z=6.0, zlo=5.5, zhi=6.5, MUV=M, phi=p,
                            err_lo=abs(em), err_hi=ep, kind="det"))
    return out


def default_panels(runs, box_min_cmpc=11.0):
    """PO rule (2026-11-25): z = 6, 7, 8 always; add the JWST z > 8 panels only when a run is still at high z (no analysed
    snapshot below z = 8.5) and its box is large enough to sample JWST densities (>= 8 cMpc/h ~ 11.9 cMpc).
    runs: list of (label, color, {z: (mags, box_cmpc)})"""
    hz = any(s and min(s) > 8.5 and next(iter(s.values()))[1] >= box_min_cmpc for _, _, s in runs)
    return list(PANELS_HIGHZ) if hz and all(not s or min(s) > 8.5 for _, _, s in runs) else         (list(PANELS_LOWZ) + list(PANELS_HIGHZ) if hz else list(PANELS_LOWZ))


def schechter(M, logphi_s, M_s, alpha):
    x = 10 ** (-0.4 * (np.asarray(M) - M_s))
    return 0.4 * np.log(10) * 10 ** logphi_s * x ** (alpha + 1) * np.exp(-x)


def consensus(M, z):
    """Fontana+26 evolving Schechter fit to the JWST data (fit range 9 <= z <= 14.5; None outside 8.5-15)."""
    if not 8.5 <= z <= 15:
        return None
    p = FONTANA26_EVOL
    return schechter(M, p["logphi0"] + p["logphi1"] * (z - 9), p["M0"], p["alpha0"])


def select(z, data=None, dzmax=1.25):
    """data points of every published bin whose redshift range contains z and whose central z is within dzmax of z"""
    data = data or load()
    return [d for d in data if d["zlo"] <= z <= d["zhi"] and abs(d["z"] - z) <= dzmax]


def plot_obs(ax, z, data=None, curve=True, legend_refs=None, ms=5):
    """Overlay the observations whose bin contains z; Fontana+26 consensus curve (+/- its per-z fits) when 8.5 <= z <= 15;
    Perez-Gonzalez+25 Schechter fits near z ~ 17 / 25. Upper limits: open markers with down arrows; spectroscopic lower
    limits (Harikane+25): up arrows."""
    sel = select(z, data)
    seen = set() if legend_refs is None else legend_refs
    for ref in dict.fromkeys(d["ref"] for d in sel):
        mk, col = MARK.get(ref, ("o", "k"))
        D = [d for d in sel if d["ref"] == ref]
        zr = sorted({d["z"] for d in D})
        lab = None if ref in seen else f"{ref} z~{'/'.join(f'{x:g}' for x in zr)}"
        seen.add(ref)
        det = [d for d in D if d["kind"] == "det"]
        if det:
            M = np.array([d["MUV"] for d in det]); p = np.array([d["phi"] for d in det])
            lo = np.minimum([d["err_lo"] for d in det], p * 0.999); hi = np.array([d["err_hi"] for d in det])
            ax.errorbar(M, p, yerr=[lo, hi], fmt=mk, color=col, ms=ms, lw=1, capsize=0, label=lab, zorder=3)
            lab = None
        for d in D:
            if d["kind"] == "ul":
                ax.errorbar(d["MUV"], d["phi"], yerr=[[d["phi"] * 0.6], [0]], uplims=True, fmt=mk, mfc="none", color=col,
                            ms=ms, lw=1, label=lab, zorder=3); lab = None
            elif d["kind"] == "ll":
                ax.errorbar(d["MUV"], d["phi"], yerr=[[0], [d["phi"] * 1.5]], lolims=True, fmt=mk, mfc="none", color=col,
                            ms=ms + 2, lw=1, label=lab, zorder=3); lab = None
    M = np.linspace(-24, -12, 200)
    if curve:
        c = consensus(M, z)
        if c is not None:
            ls = "-" if 9 <= z <= 14.5 else "--"
            ax.plot(M, c, ls, color="k", lw=1.5, alpha=0.7, label=f"Fontana+26 JWST consensus fit (z={z:.1f})", zorder=2)
        for (nm, fits), ls in zip(LENSED_FITS.items(), ("-.", (0, (3, 1, 1, 1)), (0, (5, 2)))):
            zz = min(fits, key=lambda q: abs(q - z))
            if abs(zz - z) <= 0.5:
                ax.plot(M, schechter(M, *fits[zz]), ls=ls, color="0.45", lw=1.2, label=f"{nm} z~{zz:g}", zorder=2)
        for zz, (lp, Ms, al) in PG25.items():
            if abs(z - zz) <= 2.5:
                ax.plot(M, schechter(M, lp, Ms, al), ":", color="C9", lw=1.5, label=f"Perez-Gonzalez+25 Schechter z~{zz}")
    return seen


def sim_lf(mags, box_cmpc, bins=np.arange(-25, -5.99, 0.5)):
    """binned UV LF of a simulation [mag^-1 cMpc^-3] with Gehrels (1986) 1 sigma Poisson limits; box side in cMpc
    (not cMpc/h). Returns bin centres, phi, (phi_lo, phi_hi), counts."""
    mags = np.asarray(mags); mags = mags[np.isfinite(mags) & (mags > -99)]
    n, _ = np.histogram(mags, bins)
    norm = 1.0 / np.diff(bins) / box_cmpc ** 3
    nn = np.maximum(n, 1e-30)
    lo = np.where(n > 0, nn * (1 - 1 / (9 * nn) - 1 / (3 * np.sqrt(nn))) ** 3, 0)
    hi = n + np.sqrt(n + 0.75) + 1
    return 0.5 * (bins[1:] + bins[:-1]), n * norm, (lo * norm, hi * norm), n


def uvlf_panels(runs, zs, out, title=None, data=None, mlim=(-24, -12), ylim=(1e-8, 1)):
    """runs: list of (label, color, {z_snapshot: (mags, box_cmpc)}). One panel per target z in zs; each run is drawn at its
    closest snapshot within |dz| < 0.5 (else skipped). Simulated LFs: line + Poisson band, bins with N=0 omitted, a faint dotted
    line marks 1 galaxy per bin for the largest box."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    data = data or load()
    nc = min(4, len(zs)); nr = int(np.ceil(len(zs) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(4.4 * nc, 3.9 * nr), squeeze=False, sharey=True)
    for k, z in enumerate(zs):
        ax = axs.flat[k]
        plot_obs(ax, z, data)
        vmax = 0
        for lab, col, snaps in runs:
            if not snaps:
                continue
            zz = min(snaps, key=lambda s: abs(s - z))
            if abs(zz - z) > 0.5:
                continue
            mags, L = snaps[zz]; vmax = max(vmax, L ** 3)
            m, p, e, n = sim_lf(mags, L)
            s = n > 0
            ax.plot(m[s], p[s], "-", color=col, lw=2, label=f"{lab} (z={zz:.2f})", zorder=4)
            ax.fill_between(m[s], np.maximum(e[0][s], ylim[0]), e[1][s], color=col, alpha=0.25, lw=0, zorder=4)
        if vmax:
            ax.axhline(1 / 0.5 / vmax, color="0.5", ls=":", lw=1)
        ax.set_yscale("log"); ax.set_xlim(mlim[1], mlim[0]); ax.set_ylim(*ylim)
        ax.set_title(f"UV LF z ~ {z:g}", fontsize=10); ax.grid(alpha=0.25)
        ax.set_xlabel(r"$M_{\rm UV}$ (AB)")
        if k % nc == 0:
            ax.set_ylabel(r"$\Phi$ [mag$^{-1}$ cMpc$^{-3}$]")
        ax.legend(fontsize=5.5, loc="lower left")
    for ax in axs.flat[len(zs):]:
        ax.set_visible(False)
    if title:
        fig.text(0.01, 0.005, title, fontsize=7, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out, dpi=120); plt.close(fig)
    return out
