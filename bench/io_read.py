# bench/io_read.py
from __future__ import annotations
import os, time, argparse
from mpi4py import MPI
from common import barrier_time, gather_stats, pretty_bw, print_rank0, rank_node_map

def read_file(path: str, block_mb: int, iters: int):
    bs = block_mb * 1024 * 1024
    total = 0
    t0 = time.perf_counter()
    with open(path, "rb", buffering=0) as f:
        for _ in range(iters):
            data = f.read(bs)
            if not data:
                break
            total += len(data)
    t1 = time.perf_counter()
    return total, (t1 - t0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True, help="File to read (ideally large).")
    ap.add_argument("--block-mb", type=int, default=64)
    ap.add_argument("--iters", type=int, default=16)
    ap.add_argument("--same-file", action="store_true",
                    help="All ranks read the same file. Default: rank-specific file path.{rank}")
    args = ap.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.rank
    host, same = rank_node_map(comm)

    # Support either same file or per-rank file naming convention
    path = args.path if args.same_file else args.path.format(rank=rank)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Rank {rank} cannot find: {path}")

    barrier_time(comm)
    total_bytes, dt = read_file(path, args.block_mb, args.iters)
    bw = pretty_bw(total_bytes, dt)

    stats = gather_stats(comm, bw)
    if rank == 0:
        mn, md, mx = stats
        print(f"[io_read] ranks={comm.size} block={args.block_mb}MiB iters={args.iters}")
        print(f"[io_read] BW GiB/s: min={mn:.3f} median={md:.3f} max={mx:.3f}")
        print(f"[io_read] note: host-local effects depend on placement; sample host={host}")

if __name__ == "__main__":
    main()
