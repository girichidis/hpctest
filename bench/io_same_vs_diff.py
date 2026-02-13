# bench/io_same_vs_diff.py
from __future__ import annotations
import argparse, subprocess, sys
from mpi4py import MPI
from common import print_rank0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--same", required=True, help="Same file path.")
    ap.add_argument("--diff", required=True, help="Per-rank path template, e.g. /p/f_{rank}.bin")
    ap.add_argument("--block-mb", type=int, default=64)
    ap.add_argument("--iters", type=int, default=16)
    args = ap.parse_args()

    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        print("\n=== SAME FILE ===")
    comm.Barrier()
    subprocess.run([sys.executable, "-m", "mpi4py", "bench/io_read.py",
                    "--path", args.same, "--same-file",
                    "--block-mb", str(args.block_mb),
                    "--iters", str(args.iters)], check=True)

    comm.Barrier()
    if comm.rank == 0:
        print("\n=== DIFFERENT FILES ===")
    comm.Barrier()
    subprocess.run([sys.executable, "-m", "mpi4py", "bench/io_read.py",
                    "--path", args.diff,
                    "--block-mb", str(args.block_mb),
                    "--iters", str(args.iters)], check=True)

if __name__ == "__main__":
    main()
