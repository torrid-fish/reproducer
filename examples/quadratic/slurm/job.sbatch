#!/bin/bash
# Reference rx SLURM template (what `rx init --launcher slurm` scaffolds).
# COMMIT this file. Edit ONLY the two user zones below; rx owns the rest.
#
# rx assembles the real submission script at `rx run` time:
#   * keeps your #SBATCH resource block (vary it per branch = a hypothesis);
#   * injects --output/--error/--job-name (log -> the run dir), the rx contract
#     (RX_RUN_DIR / RX_ARTIFACTS_DIR + the WANDB_* env that wires this run into
#     wandb), a `cd` into the run's worktree, the uv env build (with --uv), and
#     the fixed run command;
#   * stages rx_wandb into the run dir so `import rx_wandb` works on the node.
# The repo must be on a filesystem the compute nodes can see (a shared/parallel
# FS, not /tmp); rx preflights this and fails with a clear message otherwise.

# === 1) Resource block: edit freely; this IS the committed hypothesis. ========
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

# === 2) Environment setup (optional) ==========================================
# Lines between the markers run on the compute node BEFORE the run command,
# after rx exports the RX_* contract and cd's into the worktree.
# rx:env-setup
# module load cuda/12.4
# rx:end-env-setup
