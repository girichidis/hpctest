# bench/common.py
from __future__ import annotations
import numpy as np
from mpi4py import MPI

def rank_node_map(comm: MPI.Comm):
    """Return (hostname, ranks_on_same_host)."""
    import socket
    host = socket.gethostname()
    all_hosts = comm.allgather(host)
    same = [r for r, h in enumerate(all_hosts) if h == host]
    return host, same

def barrier_time(comm: MPI.Comm):
    comm.Barrier()

def gather_stats(comm: MPI.Comm, value: float):
    """Gather scalar from all ranks and return (min, median, max) on rank0."""
    vals = comm.gather(float(value), root=0)
    if comm.rank == 0:
        arr = np.array(vals, dtype=float)
        return float(arr.min()), float(np.median(arr)), float(arr.max())
    return None

def pretty_bw(bytes_total: float, seconds: float) -> float:
    """Return GiB/s."""
    if seconds <= 0:
        return float("inf")
    return (bytes_total / seconds) / (1024**3)

def print_rank0(comm: MPI.Comm, *args, **kwargs):
    if comm.rank == 0:
        print(*args, **kwargs)
