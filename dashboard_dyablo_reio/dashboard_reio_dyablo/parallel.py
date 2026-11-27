"""Fork-based parallel map over halos for the per-halo loops of the dashboard (ray-traced fesc, M1-flux fesc, gas flows).

The big read-only inputs (cell centres, KD-tree, gas fields, star arrays) are not pickled: they are handed to the workers
through a module global before the pool is forked, so each worker sees them copy-on-write. Only the halo index goes out
and (index, result) comes back. Halos are dispatched most expensive first (cost ~ R200^3) to balance the load.
Results are identical to the serial loops (same per-halo code, independent halos).

Number of workers: $DASH_NPROC if set, else the CPUs this process may use (srun -c), capped at 56; 1 -> serial.
"""
import os
import multiprocessing as mp

_FUNC = None
_ARGS = None


def nproc():
    n = os.environ.get("DASH_NPROC")
    if n:
        return max(1, int(n))
    try:
        return min(len(os.sched_getaffinity(0)), 56)
    except AttributeError:
        return min(os.cpu_count() or 1, 56)


def _call(k):
    return k, _FUNC(k, *_ARGS)


def pmap(func, ks, args=(), cost=None, n=None):
    """{k: func(k, *args)} for k in ks, on n forked workers. cost: per-k cost estimate (array indexed by k), largest first."""
    global _FUNC, _ARGS
    ks = [int(k) for k in ks]
    if cost is not None:
        ks.sort(key=lambda k: -cost[k])
    n = n or nproc()
    if n <= 1 or len(ks) < 2 * n:
        return {k: func(k, *args) for k in ks}
    _FUNC, _ARGS = func, args
    try:
        with mp.get_context("fork").Pool(n) as pool:
            return dict(pool.imap_unordered(_call, ks, chunksize=1 if len(ks) < 200 * n else 4))
    finally:
        _FUNC, _ARGS = None, None
