"""Fast RAMSES output reader (leaf cells + particles), one process per cpu file.

Reads the Fortran sequential records of amr/hydro/rt/part_NNNNN.outXXXXX directly (numpy views on the file bytes),
keeps the leaf cells of each file's own domain. Returns plain dicts of numpy arrays:
  cells: level (1 = coarsest box cell), x, y, z (box units, cell centres), + every hydro / rt variable by descriptor name
  particles: every variable by descriptor name
Tested on RAMSES @386c7742 outputs (hilbert ordering, nboundary = 0).
"""
import os
import glob
from multiprocessing import Pool

import numpy as np


def _records(path):
    b = np.fromfile(path, dtype=np.uint8)
    out, i, n = [], 0, len(b)
    while i < n:
        L = int(b[i:i + 4].view(np.int32)[0])
        out.append(b[i + 4:i + 4 + L])
        i += L + 8
    return out


def _desc(path):
    names, types = [], []
    for l in open(path):
        if l.startswith("#"):
            continue
        p = [s.strip() for s in l.split(",")]
        names.append(p[1]); types.append(p[2])
    return names, types


def _cpu_cells(args):
    d, n, k, hvars, rvars = args
    amr = _records(f"{d}/amr_{n:05d}.out{k:05d}")
    ncpu, ndim = int(amr[0].view(np.int32)[0]), int(amr[1].view(np.int32)[0])
    nx = amr[2].view(np.int32)
    lmax = int(amr[3].view(np.int32)[0])
    nbound = int(amr[5].view(np.int32)[0])
    assert nbound == 0, "boundaries not supported"
    noutput = int(amr[8].view(np.int32)[0])
    numbl = amr[21].view(np.int32).reshape(lmax, ncpu).T             # (ncpu, lmax)
    ordering = amr[24].tobytes().decode().strip()
    assert ordering.startswith("hilbert"), ordering
    ir = 24 + 1 + 1 + 3                                              # ordering, bound_key, coarse son/flag/cpu_map
    hyd = _records(f"{d}/hydro_{n:05d}.out{k:05d}") if hvars else None
    rt = _records(f"{d}/rt_{n:05d}.out{k:05d}") if rvars else None
    ih = ir_rt = 6
    xb = np.array([nx[0] // 2, nx[1] // 2, nx[2] // 2], float)
    off = np.array([[(i & 1), (i >> 1) & 1, (i >> 2) & 1] for i in range(8)], float) - 0.5
    out = {v: [] for v in ["level", "x", "y", "z"] + hvars + rvars}
    for il in range(lmax):
        dx = 0.5**(il + 1)
        for j in range(ncpu):
            nc = int(numbl[j, il])
            if hyd is not None:
                ih += 2
            if rt is not None:
                ir_rt += 2
            if nc == 0:
                continue
            xg = np.stack([amr[ir + 3 + q].view(np.float64) for q in range(3)], 1)
            son = np.stack([amr[ir + 3 + 3 + 1 + 6 + q].view(np.int32) for q in range(8)], 1)   # (nc, 8)
            ir += 3 + 3 + 1 + 6 + 8 + 8 + 8
            own = j == k - 1
            if hyd is not None:
                hv = [[hyd[ih + c * len(hvars) + q].view(np.float64) for q in range(len(hvars))] for c in range(8)] if own else None
                ih += 8 * len(hvars)
            if rt is not None:
                rv = [[rt[ir_rt + c * len(rvars) + q].view(np.float64) for q in range(len(rvars))] for c in range(8)] if own else None
                ir_rt += 8 * len(rvars)
            if not own:
                continue
            for c in range(8):
                leaf = (son[:, c] == 0) | (il == lmax - 1)
                if not leaf.any():
                    continue
                pos = xg[leaf] + off[c] * dx - xb
                out["level"].append(np.full(leaf.sum(), il + 1, np.int8))
                for q, a in enumerate("xyz"):
                    out[a].append(pos[:, q])
                for q, v in enumerate(hvars):
                    out[v].append(hv[c][q][leaf])
                for q, v in enumerate(rvars):
                    out[v].append(rv[c][q][leaf])
    return {v: (np.concatenate(a) if a else np.zeros(0)) for v, a in out.items()}


def read_cells(outdir, nproc=32, rt=True):
    n = int(os.path.basename(outdir.rstrip("/")).split("_")[-1])
    hvars, _ = _desc(f"{outdir}/hydro_file_descriptor.txt")
    rvars = _desc(f"{outdir}/rt_file_descriptor.txt")[0] if rt and os.path.exists(f"{outdir}/rt_file_descriptor.txt") else []
    ncpu = len(glob.glob(f"{outdir}/amr_{n:05d}.out*"))
    with Pool(min(nproc, ncpu)) as p:
        parts = p.map(_cpu_cells, [(outdir, n, k, hvars, rvars) for k in range(1, ncpu + 1)])
    return {v: np.concatenate([q[v] for q in parts]) for v in parts[0]}


_NP = {"d": np.float64, "i": np.int32, "b": np.int8, "q": np.int64, "f": np.float32}


def _cpu_parts(args):
    path, names, types = args
    r = _records(path)
    data = r[-len(names):]
    return {v: data[q].view(_NP[t]).copy() for q, (v, t) in enumerate(zip(names, types))}


def read_particles(outdir, nproc=32):
    n = int(os.path.basename(outdir.rstrip("/")).split("_")[-1])
    names, types = _desc(f"{outdir}/part_file_descriptor.txt")
    files = sorted(glob.glob(f"{outdir}/part_{n:05d}.out*"))
    with Pool(min(nproc, len(files))) as p:
        parts = p.map(_cpu_parts, [(f, names, types) for f in files])
    return {v: np.concatenate([q[v] for q in parts]) for v in names}
