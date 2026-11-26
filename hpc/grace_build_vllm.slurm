#!/bin/bash
## TAMU Grace: build the vLLM container on a compute node's local disk (fast, no scratch file quota).
#SBATCH --job-name=build-vllm
#SBATCH --account=132698975325
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=/scratch/user/rahin1301/build_%j.log

module load WebProxy                               # compute nodes have no direct internet
S=/scratch/user/rahin1301
export SINGULARITY_CACHEDIR=$S/apptainer_cache
export SINGULARITY_TMPDIR=${TMPDIR:-/tmp}
echo "NODE: $(hostname)  TMP: $SINGULARITY_TMPDIR"; df -h $SINGULARITY_TMPDIR
cd $S && singularity pull --force vllm.sif docker://vllm/vllm-openai:latest
ls -lh $S/vllm.sif
