# bench/io_bcast.py
from __future__ import annotations
import os, time, argparse
import numpy as np
from mpi4py import MPI
from common import barrier_time, gather_stats, pretty_bw, print_rank0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True)
    ap.add_argument("--chunk-mb", type=int, default=256, help="Broadcast chunk size.")
    ap.add_argument("--iters", type=int, default=8, help="How many chunks to read+cast.")
    args = ap.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.rank

    chunk_bytes = args.chunk_mb * 1024 * 1024
    buf = np.empty(chunk_bytes, dtype=np.uint8)

    if rank == 0 and not os.path.exists(args.path):
        raise FileNotFoundError(args.path)

    barrier_time(comm)

    t0 = time.perf_counter()
    total = 0
    if rank == 0:
        with open(args.path, "rb", buffering=0) as f:
            for _ in range(args.iters):
                data = f.read(chunk_bytes)
                if not data:
                    break
                n = len(data)
                buf[:n] = np.frombuffer(data, dtype=np.uint8, count=n)
                comm.bcast(n, root=0)
                comm.Bcast([buf, n, MPI.UNSIGNED_CHAR], root=0)
                total += n
    else:
        for _ in range(args.iters):
            n = comm.bcast(None, root=0)
            comm.Bcast([buf, n, MPI.UNSIGNED_CHAR], root=0)
            total += n
    comm.Barrier()
    t1 = time.perf_counter()

    # Effective delivered bytes = total bytes received per rank (incl. rank0)
    eff_bytes = total
    bw = pretty_bw(eff_bytes, t1 - t0)

    stats = gather_stats(comm, bw)
    if rank == 0:
        mn, md, mx = stats
        print(f"[io_bcast] ranks={comm.size} chunk={args.chunk_mb}MiB iters={args.iters}")
        print(f"[io_bcast] Effective per-rank BW GiB/s: min={mn:.3f} median={md:.3f} max={mx:.3f}")
        print(f"[io_bcast] Aggregate delivered GiB/s (rough) ~ {md*comm.size:.3f}")

if __name__ == "__main__":
    main()
