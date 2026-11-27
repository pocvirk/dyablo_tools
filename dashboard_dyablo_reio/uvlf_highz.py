"""Multi-redshift UV LF grid (default z = 6, 7, 8; JWST z > 8 panels added only for early-stage runs in boxes >= 8 cMpc/h) of dyablo reio runs against the JWST/HST compilation (dashboard_reio_dyablo/obs_uvlf.py).
Uses every analysed snapshot (<run>/dashboard/halos_iter*.txt, column M_AB1600) of each run. 2026-11-25.
usage: python -I uvlf_highz.py --out uvlf_highz.png [--z 6,7,8,9,10,11,12.5,14] [--title "..."] rundir[:label] ..."""
import argparse, glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dashboard_reio_dyablo import obs_uvlf
from dashboard_reio_dyablo.run import DyabloRun

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+"); p.add_argument("--out", required=True)
p.add_argument("--z", default="auto", help="auto (z 6,7,8; + 9-14 for early-stage large-box runs), all, or a list"); p.add_argument("--title")
a = p.parse_args()
runs = []
for k, r in enumerate(a.runs):
    d, lab = (r.split(":", 1) + [None])[:2]
    lab = lab or os.path.basename(d.rstrip("/"))
    L = DyabloRun(d).lbox_mpc                                  # box side in cMpc
    snaps = {}
    for f in sorted(glob.glob(os.path.join(d, "dashboard", "halos_iter*.txt"))):
        z = float(open(f).readline().split("z=")[1].split(":")[0])
        m = np.loadtxt(f, ndmin=2)
        snaps[z] = (m[:, 8] if m.size else np.array([]), L)
    print(f"{lab}: box {L:.2f} cMpc, snapshots z = {', '.join(f'{z:.2f}' for z in sorted(snaps))}")
    runs.append((lab, f"C{k}" if k < 1 else ["C0", "C3", "C2", "C1", "C4"][k % 5], snaps))
zs = obs_uvlf.default_panels(runs) if a.z == "auto" else (list(obs_uvlf.PANELS_LOWZ) + list(obs_uvlf.PANELS_HIGHZ) if a.z == "all"
      else [float(x) for x in a.z.split(",")])
print("panels z =", zs)
print("wrote", obs_uvlf.uvlf_panels(runs, zs, a.out, title=a.title))
