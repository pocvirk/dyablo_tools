"""A RAMSES-RT cosmological run seen through the DyabloRun interface, so that the dyablo dashboard (averages, FoF,
SMHM, fesc M1 + ray-traced, CSFRD, UV LF) runs unchanged on it and compare_dashboard.py can overlay it on dyablo runs.

Written for the RAMSES-RT counterpart of the reio_v2 boxes (runs/ramses_box, pure H X=1, 1 photon group, cosmo):
the stellar emission model (BPASS Q(age), eta_SN, t_SN), c_rad and the grey cross-section are taken from the matching
dyablo run (ref_rundir/last.ini) -- the RAMSES SED table was built to reproduce them (ramses_box/make_sed.py).
Cosmology, box size and all snapshot data come from the RAMSES outputs.

Conversions to the dyablo supercomoving conventions the dashboard expects:
  rho, rho_HII   : kg/m3 physical x a^3              (RAMSES density x unit_d, x_HII = scalar_00)
  e_rad          : photons/m3 physical x a^3          (RAMSES photon_flux_01 = c_red N_p in unit_pf: N_p = f unit_pf / c_red)
  fx/fy/fz_rad   : photons/m2/s physical x a^4 t_unit/l_unit (RAMSES photon_flux_01_x x unit_pf)
  rho_vx/y/z     : rho x dyablo code velocity (v_pec a t_unit/l_unit), for the gas flows (2026-11-27)
  particles      : comoving Mpc, Msun, birth time -> dyablo physical time (Myr, from today)
                   (rt_star forces use_proper_time: RAMSES birth_time = proper time in 1/H0, origin today)
FoF (fof_dyablo) reads a dyablo-like particle file + ini written once per output in <out>/ramses_particles/.
usage: python -I run_dashboard.py --ramses <ramses rundir> --ref <dyablo rundir> [--snap NOUT ...]
"""
import glob
import os
import re
import sys

import h5py
import numpy as np
from astropy.cosmology import FlatLambdaCDM
import astropy.units as u
from scipy.integrate import cumulative_trapezoid

from . import ramses_reader
from .run import DyabloRun, MPC, MYR, MSUN, KMS_MPC_PER_MYR

C_CGS = 2.99792458e10


def _info(path):
    d = {}
    for l in open(path):
        if "=" in l:
            k, v = l.split("=", 1)
            try:
                d[k.strip()] = float(v.split()[0].replace("D", "E"))
            except ValueError:
                d[k.strip()] = v.strip()
    return d


class RamsesRun(DyabloRun):
    def __init__(self, rundir, ref_rundir, out=None, name=None):
        super().__init__(ref_rundir)                          # emission model, c_rad, sigma_N, eta_SN, t_SN
        self.rundir = os.path.abspath(rundir)
        self.outdir = self.rundir
        self.prefix = name or "ramses_" + os.path.basename(self.rundir)
        self.out = os.path.abspath(out or os.path.join(self.rundir, "dashboard"))
        outs = sorted(glob.glob(os.path.join(self.rundir, "output_*")))
        nl = self._nout(outs[-1])                             # 2026-11-27: exact names (info_*.txt also matched info_rt_*)
        inf = _info(os.path.join(outs[-1], f"info_{nl:05d}.txt"))
        rt = _info(os.path.join(outs[-1], f"info_rt_{nl:05d}.txt"))
        self.om, self.ol, self.ob = inf["omega_m"], inf["omega_l"], inf["omega_b"]
        self.H0 = inf["H0"]
        self.h = self.H0 / 100
        self.cosmo = FlatLambdaCDM(name=self.prefix, H0=self.H0 * u.km / u.s / u.Mpc, Tcmb0=0 * u.K, Om0=self.om, Ob0=self.ob)
        self.lbox_mpc = inf["unit_l"] / inf["aexp"] / (MPC * 100) * inf["boxlen"]       # comoving Mpc
        self.lbox = self.lbox_mpc
        self.bx = 1                                                                      # dx = L / 2^level (RAMSES level)
        self.c_red_frac = rt["rt_c_frac"]
        self.c_rad = self.c_red_frac * C_CGS / 100                                       # m/s
        self.sigma_n_ramses = rt.get("csn    [cm^2]")
        self._tables()
        # super-conformal time tau(a) in 1/H0 (RAMSES friedman: dtau = H0 dt / a^2), 0 today
        a = self._a
        E = np.sqrt(a**4 * (1 - self.om - self.ol) + a**3 * self.om + a**6 * self.ol)
        it = cumulative_trapezoid(1 / E, a, initial=0)
        self._tau = -(it[-1] - it)
        self.ini_file = os.path.join(self.out, "ramses_particles", "fof_run.ini")
        self._cache = (None, None)
        self.nproc = int(os.environ.get("RAMSES_READ_NPROC", 32))

    def _vconv(self, unit_l, unit_t, a):
        """RAMSES velocity -> dyablo code velocity (2026-11-27). RAMSES: v_pec [cm/s] = v x unit_l/unit_t;
        dyablo (supercomoving): v_pec [m/s] = v_code x (l_unit/t_unit) / a  (flows.py)."""
        return unit_l / unit_t / 100 * a / (self.l_unit / self.t_unit)

    # ---------------------------------------------------------------- snapshots
    def _nout(self, path):
        return int(re.search(r"output_(\d+)", path).group(1))

    def snapshots(self):
        out = []
        for d in sorted(glob.glob(os.path.join(self.rundir, "output_*"))):
            n = self._nout(d)
            if not glob.glob(os.path.join(d, f"hydro_{n:05d}.out*")):
                continue
            out.append((n, d, self.particle_file(n)))
        return out

    def particle_file(self, nout):
        return os.path.join(self.out, "ramses_particles", f"part_{nout:05d}.h5")

    def snapshot_aexp(self, grid_file):
        return _info(os.path.join(grid_file, f"info_{self._nout(grid_file):05d}.txt"))["aexp"]

    def _load(self, grid_file):
        if self._cache[0] == grid_file:
            return self._cache[1]
        n = self._nout(grid_file)
        s = {"data": ramses_reader.read_cells(grid_file, nproc=self.nproc),
             "info": _info(os.path.join(grid_file, f"info_{n:05d}.txt"))}
        self._cache = (grid_file, s)
        return s

    def has_fields(self, path, fields):
        return all(f in ("rho", "rho_HII", "e_rad", "fx_rad", "fy_rad", "fz_rad", "rho_vx", "rho_vy", "rho_vz") for f in fields)

    def read_grid(self, path, fields):
        s = self._load(path)
        d0 = s["data"]
        a = s["info"]["aexp"] if "aexp" in s["info"] else self.snapshot_aexp(path)
        ud, ul, ut = s["info"]["unit_d"], s["info"]["unit_l"], s["info"]["unit_t"]
        upf = _info(os.path.join(path, f"info_rt_{self._nout(path):05d}.txt"))["unit_pf"]
        d = {}
        rho = d0["density"] * ud * 1e3 * a**3                                  # g/cm3 -> kg/m3, supercomoving
        for f in fields:
            if f == "rho":
                d[f] = rho
            elif f == "rho_HII":
                d[f] = rho * d0["scalar_00"]
            elif f == "e_rad":
                d[f] = d0["photon_flux_01"] * upf / (self.c_red_frac * C_CGS) * 1e6 * a**3
            elif f in ("fx_rad", "fy_rad", "fz_rad"):
                d[f] = d0["photon_flux_01_" + f[1]] * upf * 1e4 * a**4 * self.t_unit / self.l_unit
            elif f in ("rho_vx", "rho_vy", "rho_vz"):                         # 2026-11-27: for flows.py
                d[f] = rho * d0["velocity_" + f[-1]] * self._vconv(ul, ut, a)
        lev = d0["level"].astype(int)                                          # RAMSES level: dx = boxlen 2^-level
        d["level"] = lev
        d["dx"] = self.lbox_mpc / 2.0**lev
        d["vol"] = d["dx"]**3
        return d

    def cell_centers(self, path):
        d0 = self._load(path)["data"]
        return (np.stack([d0["x"], d0["y"], d0["z"]], 1) * self.lbox_mpc) % self.lbox_mpc

    # ---------------------------------------------------------------- particles
    def a_of_tau(self, tau):
        return np.interp(tau, self._tau, self._a)

    def write_particles(self, nout):
        """dyablo-like particle file (+ fof ini) for one RAMSES output: coordinates [cMpc], mass [Msun],
        birth_time = dyablo physical time [Myr] for stars, 1000 for DM; family kept."""
        pf = self.particle_file(nout)
        if os.path.exists(pf):
            with h5py.File(pf, "r") as h:
                ok = h.attrs.get("velocity_units", "") == "dyablo_code"
            if ok:
                return pf
            os.replace(pf, pf + ".rawvel")          # 2026-11-27: cached before velocities were converted: rebuild
        os.makedirs(os.path.dirname(pf), exist_ok=True)
        g = os.path.join(self.rundir, f"output_{nout:05d}")
        p = ramses_reader.read_particles(g, nproc=self.nproc)
        inf = _info(os.path.join(g, f"info_{nout:05d}.txt"))
        mu = inf["unit_d"] * inf["unit_l"]**3 / (MSUN * 1e3)                             # code mass -> Msun
        fam = p["family"].astype(int)
        keep = (fam == 1) | (fam == 2)
        pos = np.stack([p["position_x"], p["position_y"], p["position_z"]], 1)[keep] * self.lbox_mpc
        m = p["mass"][keep] * mu
        st = fam[keep] == 2
        bt = np.full(keep.sum(), 1000.0)
        # RAMSES-RT (rt_star) forces use_proper_time: birth_time = proper time in 1/H0 from today = dyablo t_phys x H0
        bt[st] = p["birth_time"][keep][st] / (self.H0 * KMS_MPC_PER_MYR)
        with h5py.File(pf, "w") as h:
            h["coordinates"] = pos % self.lbox_mpc
            h["mass"] = m
            h["birth_time"] = bt
            h["family"] = fam[keep]
            vc = self._vconv(inf["unit_l"], inf["unit_t"], inf["aexp"])        # 2026-11-27: dyablo code velocity
            for k, v in (("vx", "velocity_x"), ("vy", "velocity_y"), ("vz", "velocity_z")):
                h[k] = p[v][keep] * vc
            h.attrs["velocity_units"] = "dyablo_code"
        npd = round((fam == 1).sum()**(1 / 3))
        self.npart_1d = npd
        if not os.path.exists(self.ini_file):
            with open(self.ini_file, "w") as f:
                f.write(f"[mesh]\nxmin = 0\nxmax = {self.lbox_mpc}\nymin = 0\nymax = {self.lbox_mpc}\nzmin = 0\n"
                        f"zmax = {self.lbox_mpc}\n\n[particle_grid]\nnx = {npd}\n")
        return pf

    def read_particles(self, path):
        with h5py.File(path, "r") as h:
            pos, mass, bt, fam = h["coordinates"][()], h["mass"][()], h["birth_time"][()], h["family"][()]
        return pos, mass, bt, fam == 2

    def summary(self):
        return (f"{self.prefix} (RAMSES-RT): box {self.lbox_mpc:.4f} cMpc, H0={self.H0:.3f}, Om={self.om}, Ob={self.ob}; "
                f"c_red={self.c_red_frac}c; emission/eta_SN/t_SN from the dyablo reference run; sigma_N dyablo "
                f"{self.sigma_n * 1e4:.3e} cm2 vs RAMSES csn {self.sigma_n_ramses}")
