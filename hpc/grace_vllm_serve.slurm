#!/bin/bash
## TAMU Grace: serve Qwen3-8B (OpenAI-compatible API on port 8000) from the vLLM container.
#SBATCH --job-name=vllm-qwen
#SBATCH --account=132698975325
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=02:00:00
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=/scratch/user/rahin1301/vllm_%j.log

S=/scratch/user/rahin1301
export HF_HOME=$S/hf_cache HF_HUB_OFFLINE=1
export XDG_CACHE_HOME=$S/.cache VLLM_CACHE_ROOT=$S/.cache/vllm
echo "NODE: $(hostname)"
singularity exec --nv --bind $S $S/vllm.sif \
  vllm serve Qwen/Qwen3-8B --host 0.0.0.0 --port 8000 \
  --max-model-len 8192 --gpu-memory-utilization 0.9
