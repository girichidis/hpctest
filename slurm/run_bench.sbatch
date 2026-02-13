#!/bin/bash
#SBATCH -J io-mpi-bench
#SBATCH -N 2
#SBATCH --ntasks-per-node=32
#SBATCH -t 00:20:00
#SBATCH -o out.%j.txt
#SBATCH -e err.%j.txt

# Optional: memory per node (adjust if needed)
# SBATCH --mem=0   # use full node memory

module purge
module load mpi 2>/dev/null || true

# Use srun (recommended for Slurm+MPI)
# If your cluster needs explicit MPI type, uncomment:
# SRUN="srun --mpi=pmix"
SRUN="srun"

echo "============================================"
echo " SLURM JOB INFO"
echo "============================================"
echo "JOB ID:        $SLURM_JOB_ID"
echo "NODELIST:      $SLURM_NODELIST"
echo "NNODES:        $SLURM_NNODES"
echo "NTASKS:        $SLURM_NTASKS"
echo "TASKS/NODE:    $SLURM_TASKS_PER_NODE"
echo "SUBMIT DIR:    $SLURM_SUBMIT_DIR"
echo "============================================"
echo ""

# ------------------------------------------------------------
# 1) MACHINE PROBE
# ------------------------------------------------------------

echo "=== MACHINE PROBE ==="

# Adjust this to your Lustre scratch/work path
LUSTRE_PATH=/path/on/lustre

$SRUN -n $SLURM_NTASKS python -m mpi4py bench/probe_machine.py \
  --paths $LUSTRE_PATH /tmp \
  --json-out probe_${SLURM_JOB_ID}.json \
  --include-lustre-details

echo ""
echo "Machine probe finished."
echo ""

# ------------------------------------------------------------
# 2) IO TESTS (Lustre)
# ------------------------------------------------------------

echo "=== Test A: each rank reads same Lustre file ==="

$SRUN -n $SLURM_NTASKS python -m mpi4py bench/io_read.py \
  --path ${LUSTRE_PATH}/bigfile.bin \
  --same-file \
  --block-mb 256 \
  --iters 8

echo ""
echo "=== Test B: root reads + MPI_Bcast ==="

$SRUN -n $SLURM_NTASKS python -m mpi4py bench/io_bcast.py \
  --path ${LUSTRE_PATH}/bigfile.bin \
  --chunk-mb 256 \
  --iters 8

echo ""
echo "=== MPI Pingpong: same node ==="

# With 32 tasks per node:
# ranks 0 and 1 are typically on same node
$SRUN -n $SLURM_NTASKS python -m mpi4py bench/mpi_pingpong.py \
  --peer-a 0 --peer-b 1 \
  --msg-kb 1024 \
  --iters 200

echo ""
echo "=== MPI Pingpong: cross node ==="

# rank 0 and rank 32 are typically on different nodes
$SRUN -n $SLURM_NTASKS python -m mpi4py bench/mpi_pingpong.py \
  --peer-a 0 --peer-b 32 \
  --msg-kb 1024 \
  --iters 200

echo ""
echo "All benchmarks finished."
