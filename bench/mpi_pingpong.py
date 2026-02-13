# bench/mpi_pingpong.py
from __future__ import annotations
import time, argparse
import numpy as np
from mpi4py import MPI
from common import print_rank0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--peer-a", type=int, default=0)
    ap.add_argument("--peer-b", type=int, default=1)
    ap.add_argument("--msg-kb", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=200)
    args = ap.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.rank

    a, b = args.peer_a, args.peer_b
    nbytes = args.msg_kb * 1024
    buf = np.ones(nbytes, dtype=np.uint8)

    comm.Barrier()
    if rank == a:
        t0 = time.perf_counter()
        for _ in range(args.iters):
            comm.Send([buf, MPI.UNSIGNED_CHAR], dest=b, tag=0)
            comm.Recv([buf, MPI.UNSIGNED_CHAR], source=b, tag=1)
        t1 = time.perf_counter()
        rtt = (t1 - t0) / args.iters
        # one-way bandwidth estimate: bytes / (rtt/2)
        bw_gib = (nbytes / (rtt / 2.0)) / (1024**3)
        lat_us = (rtt / 2.0) * 1e6
        print_rank0(comm, f"[pingpong] a={a} b={b} msg={args.msg_kb}KiB iters={args.iters}")
        print_rank0(comm, f"[pingpong] one-way latency ~ {lat_us:.2f} us, one-way BW ~ {bw_gib:.3f} GiB/s")

    elif rank == b:
        for _ in range(args.iters):
            comm.Recv([buf, MPI.UNSIGNED_CHAR], source=a, tag=0)
            comm.Send([buf, MPI.UNSIGNED_CHAR], dest=a, tag=1)

if __name__ == "__main__":
    main()
