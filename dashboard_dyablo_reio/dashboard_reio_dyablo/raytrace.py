"""Ray-traced ionizing escape fraction through R200 (complementary to the M1-flux fesc).

For a halo: the R200 sphere is tessellated with HEALPix (nside 12 -> 1728 equal-area control points). From every star
(grouped by the voxel it sits in) a ray goes to each control point; the transmission is exp(-sigma N_HI) with N_HI
integrated along the segment through the gas of the snapshot (HI = rho - rho_HII). fesc of a star = mean transmission
over the control points; fesc of the galaxy = emissivity-weighted mean over its stars (photon-weighted fesc).

Gas: the AMR cells around the halo are painted on a uniform grid at the finest local cell size, rays are sampled at
half a voxel. sigma = grey number-averaged cross-section of the run's black body (the opacity the M1 solver uses), so the
two fesc estimates see the same HI opacity; no dust, no He.
Units: everything physical, cm and cm^-3 (callers convert).
"""
import numpy as np


def healpix_dirs(nside=12):
    import healpy as hp
    return np.array(hp.pix2vec(nside, np.arange(hp.nside2npix(nside)))).T          # (npix, 3) unit vectors


def paint(rel, dx, val, half):
    """uniform grid (n^3, voxel = min dx) of val over the cube |rel| < half; a coarse cell fills its k^3 voxels.
    rel: cell centres relative to the cube centre, dx: cell sizes (same units). Returns grid, voxel size, lower corner."""
    dv = dx.min()
    n = int(np.ceil(2 * half / dv))
    lo = -0.5 * n * dv
    G = np.zeros((n, n, n))
    for d in np.unique(dx):
        s = dx == d
        k = max(int(round(d / dv)), 1)
        i0 = np.floor((rel[s] - 0.5 * d - lo) / dv + 0.5).astype(int)
        o = np.stack(np.meshgrid(*[np.arange(k)] * 3, indexing="ij"), -1).reshape(-1, 3)
        for chunk in np.array_split(np.arange(s.sum()), max(1, s.sum() * len(o) // 4_000_000)):
            idx = (i0[chunk, None, :] + o[None]).reshape(-1, 3)
            ok = np.all((idx >= 0) & (idx < n), axis=1)
            G[tuple(idx[ok].T)] = np.repeat(val[s][chunk], len(o))[ok]
    return G, dv, lo


def fesc_halo(rel_cells, dx_cells, nhi_cells, rel_stars, w_stars, r200, sigma, dirs, max_groups=4000, chunk=8, half=None):
    """photon-weighted ray-traced fesc of one halo, and per-star fesc.
    rel_*: positions relative to the halo centre [cm]; dx_cells [cm]; nhi_cells [cm^-3]; w_stars: emissivities;
    r200 [cm]; sigma [cm^2]; dirs: (npix, 3) control-point directions; half: half-width of the painted cube [cm]
    (default r200 + largest cell). Voxel groups beyond max_groups (faintest) are left out of the weighting."""
    keep = w_stars > 0
    if not keep.any():
        return np.nan, np.full(len(w_stars), np.nan)
    G, dv, lo = paint(rel_cells, dx_cells, nhi_cells, half if half is not None else r200 + dx_cells.max())
    n = G.shape[0]
    vox = np.floor((rel_stars - lo) / dv).astype(int)
    # stars in the same voxel share their rays (start at the voxel-mean star position)
    key = np.ravel_multi_index(tuple(np.clip(vox, 0, n - 1).T), (n, n, n))
    ukey, inv = np.unique(np.where(keep, key, -1), return_inverse=True)
    groups = [g for g in range(len(ukey)) if ukey[g] >= 0]
    if len(groups) > max_groups:                                     # cap the cost: brightest voxels first
        wg = np.bincount(inv, weights=w_stars, minlength=len(ukey))
        groups = sorted(groups, key=lambda g: -wg[g])[:max_groups]
    cnt = np.bincount(inv, minlength=len(ukey))                     # voxel-mean star positions, one pass (2026-11-27)
    gsum = np.stack([np.bincount(inv, weights=rel_stars[:, q], minlength=len(ukey)) for q in range(3)], 1)
    start = gsum[groups] / cnt[groups, None]
    ends = r200 * dirs                                               # (npix, 3)
    nstep = int(np.ceil(2 * r200 / (0.5 * dv)))
    f = (np.arange(nstep) + 0.5) / nstep
    fg = np.full(len(ukey), np.nan)
    for c0 in range(0, len(start), chunk):
        s = start[c0:c0 + chunk]                                     # (g, 3)
        seg = ends[None] - s[:, None]                                # (g, npix, 3)
        L = np.linalg.norm(seg, axis=-1)                             # (g, npix)
        pts = s[:, None, None] + seg[:, :, None] * f[None, None, :, None]
        ii = np.floor((pts - lo) / dv).astype(int)
        ins = np.all((ii >= 0) & (ii < n), axis=-1)
        nh = np.where(ins, G[tuple(np.clip(ii, 0, n - 1).transpose(3, 0, 1, 2))], 0.0)
        N = nh.sum(-1) * L / nstep                                   # column density (g, npix)
        fg[np.array(groups[c0:c0 + chunk])] = np.exp(-sigma * N).mean(-1)
    fs = fg[inv]
    fs[~keep] = np.nan
    ok = np.isfinite(fs)
    return np.sum(fs[ok] * w_stars[ok]) / np.sum(w_stars[ok]), fs
