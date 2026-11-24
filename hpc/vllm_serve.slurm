#!/bin/bash
## TAMU HPC (Grace/ACES): serve Qwen3-8B with an OpenAI-compatible API for enrichment + judging.
## Check your cluster's partition/GPU names and account with your HPC docs; values below are examples.
#SBATCH --job-name=vllm-qwen
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=gpu
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --output=vllm_%j.log

module load CUDA   # or your cluster's equivalent
source ~/venvs/vllm/bin/activate      # one-time: python -m venv ~/venvs/vllm && pip install vllm
echo "node: $(hostname)"              # use this as LLM_BASE_URL=http://<node>:8000/v1
vllm serve Qwen/Qwen3-8B --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.9
