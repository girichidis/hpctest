from __future__ import annotations
import os, re, json, time, argparse, platform, shutil, subprocess
from mpi4py import MPI

def read_text(path: str) -> str:
    with open(path, "r") as f:
        return f.read()

def parse_meminfo() -> dict:
    # /proc/meminfo values are in kB
    mem = {}
    try:
        txt = read_text("/proc/meminfo")
        for line in txt.splitlines():
            m = re.match(r"^(\w+):\s+(\d+)\s+kB$", line)
            if m:
                mem[m.group(1)] = int(m.group(2)) * 1024
    except Exception:
        pass
    # Common keys: MemTotal, MemAvailable, Buffers, Cached, SwapTotal, SwapFree
    return mem

def cpu_model() -> str:
    try:
        txt = read_text("/proc/cpuinfo")
        for line in txt.splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"

def mount_table() -> list[dict]:
    mounts = []
    try:
        txt = read_text("/proc/mounts")
        for line in txt.splitlines():
            parts = line.split()
            if len(parts) >= 3:
                src, mnt, fstype = parts[0], parts[1], parts[2]
                mounts.append({"src": src, "mnt": mnt, "fstype": fstype})
    except Exception:
        pass
    return mounts

def fs_type_for_path(path: str, mounts: list[dict]) -> str:
    # Determine fstype by longest matching mountpoint prefix
    path = os.path.abspath(path)
    best = None
    for m in mounts:
        mnt = m["mnt"]
        if path == mnt or path.startswith(mnt.rstrip("/") + "/"):
            if best is None or len(mnt) > len(best["mnt"]):
                best = m
    return best["fstype"] if best else "unknown"

def disk_usage(path: str) -> dict:
    # total, used, free in bytes
    try:
        du = shutil.disk_usage(path)
        return {"total": du.total, "used": du.used, "free": du.free}
    except Exception as e:
        return {"error": str(e)}

def run_cmd(cmd: list[str], timeout: int = 5) -> dict:
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           text=True, timeout=timeout, check=False)
        return {"rc": p.returncode, "out": p.stdout.strip(), "err": p.stderr.strip()}
    except FileNotFoundError:
        return {"rc": 127, "out": "", "err": "command not found"}
    except Exception as e:
        return {"rc": 1, "out": "", "err": str(e)}

def slurm_env_subset() -> dict:
    keys = [
        "SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_CLUSTER_NAME",
        "SLURM_NNODES", "SLURM_NTASKS", "SLURM_TASKS_PER_NODE",
        "SLURM_JOB_NUM_NODES", "SLURM_NODELIST", "SLURM_SUBMIT_DIR",
        "SLURM_CPUS_ON_NODE", "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU",
        "SLURM_MPI_TYPE",
    ]
    out = {}
    for k in keys:
        if k in os.environ:
            out[k] = os.environ[k]
    return out

def bytes_gib(x: float) -> float:
    return float(x) / (1024.0**3)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", nargs="*", default=[],
                    help="Paths to probe for filesystem type + free space (e.g. Lustre scratch, /tmp).")
    ap.add_argument("--json-out", default="",
                    help="Write full probe output to this JSON file (rank0).")
    ap.add_argument("--include-lustre-details", action="store_true",
                    help="Try running 'lfs df' and 'lfs getstripe' (if available) for probed paths.")
    args = ap.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.rank
    size = comm.size

    # Per-node communicator
    shm = comm.Split_type(MPI.COMM_TYPE_SHARED, key=rank)
    local_rank = shm.rank
    is_node_root = (local_rank == 0)

    host = platform.node()
    mounts = mount_table()
    mem = parse_meminfo()

    record = {
        "hostname": host,
        "rank": rank,
        "local_rank": local_rank,
        "world_size": size,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "uname": " ".join(platform.uname()),
        "python": platform.python_version(),
        "mpi": {
            "mpi4py": getattr(MPI, "__version__", "unknown"),
            "vendor": MPI.get_vendor(),
            "library_version": MPI.Get_library_version().strip(),
        },
        "cpu": {
            "model": cpu_model(),
            "logical_cores": os.cpu_count() or -1,
        },
        "memory_bytes": {
            "MemTotal": mem.get("MemTotal", None),
            "MemAvailable": mem.get("MemAvailable", None),
            "SwapTotal": mem.get("SwapTotal", None),
            "SwapFree": mem.get("SwapFree", None),
        },
        "slurm": slurm_env_subset(),
        "paths": [],
        "lustre_mounts": [],
    }

    # Detect lustre mounts
    lustre = [m for m in mounts if m.get("fstype") == "lustre"]
    record["lustre_mounts"] = lustre

    for p in args.paths:
        p_abs = os.path.abspath(p)
        entry = {"path": p_abs}
        entry["exists"] = os.path.exists(p_abs)
        # probe nearest existing ancestor for disk_usage
        probe = p_abs
        while probe and not os.path.exists(probe):
            parent = os.path.dirname(probe)
            if parent == probe:
                break
            probe = parent

        entry["probe_root"] = probe if os.path.exists(probe) else None
        entry["fstype"] = fs_type_for_path(probe if entry["probe_root"] else p_abs, mounts)

        if entry["probe_root"]:
            entry["disk_usage_bytes"] = disk_usage(entry["probe_root"])

        if args.include_lustre_details and entry.get("fstype") == "lustre" and entry["probe_root"]:
            entry["lfs_df"] = run_cmd(["lfs", "df", "-h", entry["probe_root"]], timeout=8)
            # stripe info is only meaningful for an existing file/dir on lustre
            entry["lfs_getstripe"] = run_cmd(["lfs", "getstripe", entry["probe_root"]], timeout=8)

        record["paths"].append(entry)

    # Reduce to one record per node (node root only)
    node_record = record if is_node_root else None
    node_records = comm.gather(node_record, root=0)

    if rank == 0:
        nodes = [r for r in node_records if r is not None]
        # Print compact summary
        print("=== HPC / MPI Machine Probe ===")
        print(f"world_size={size}  nodes_detected={len(nodes)}")
        if nodes and nodes[0].get("slurm"):
            print(f"SLURM_JOB_ID={nodes[0]['slurm'].get('SLURM_JOB_ID','')}"
                  f"  SLURM_NODELIST={nodes[0]['slurm'].get('SLURM_NODELIST','')}")
        print("")

        for r in nodes:
            mt = r["memory_bytes"]["MemTotal"]
            ma = r["memory_bytes"]["MemAvailable"]
            mt_s = f"{bytes_gib(mt):.1f} GiB" if mt else "n/a"
            ma_s = f"{bytes_gib(ma):.1f} GiB" if ma else "n/a"
            print(f"- {r['hostname']}: cores={r['cpu']['logical_cores']}  "
                  f"RAM(total/avail)={mt_s}/{ma_s}")
            # show probed paths
            for p in r["paths"]:
                fstype = p.get("fstype", "unknown")
                du = p.get("disk_usage_bytes", {})
                if "total" in du:
                    print(f"    {p['path']}  fstype={fstype}  "
                          f"free={bytes_gib(du['free']):.1f}GiB / total={bytes_gib(du['total']):.1f}GiB")
                else:
                    print(f"    {p['path']}  fstype={fstype}  disk_usage=unavailable")
            # lustre mounts (first few)
            if r["lustre_mounts"]:
                mnts = ", ".join(sorted({m["mnt"] for m in r["lustre_mounts"]})[:5])
                print(f"    lustre_mounts: {mnts}")
        print("")

        if args.json_out:
            out = {
                "summary": {"world_size": size, "nodes_detected": len(nodes)},
                "nodes": nodes,
            }
            with open(args.json_out, "w") as f:
                json.dump(out, f, indent=2)
            print(f"Wrote JSON: {args.json_out}")

if __name__ == "__main__":
    main()
