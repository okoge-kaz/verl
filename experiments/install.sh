#!/bin/sh
#PBS -q rt_HF
#PBS -N install
#PBS -l select=1
#PBS -l walltime=1:00:00
#PBS -j oe
#PBS -koed
#PBS -o outputs/install/

cd $PBS_O_WORKDIR
mkdir -p outputs/install

source /etc/profile.d/modules.sh
module use /home/acf15649kv/modules/modulefiles

module load cuda/12.8
module load cudnn/9.10.2
module load nccl/2.27.5-cuda12.9
module load hpcx/2.20

uv venv
source .venv/bin/activate

uv pip install --upgrade pip setuptools wheel

export MAX_JOBS=32
export TORCH_CUDA_ARCH_LIST="9.0"
# https://en.wikipedia.org/wiki/CUDA#GPUs_supported

# Inference frameworks
uv pip install sglang[all]==0.5.2 \
  torch-memory-saver \
  vllm==0.11.0

uv pip install "transformers[hf_xet]>=4.51.0" accelerate datasets peft hf-transfer \
  "numpy<2.0.0" "pyarrow>=15.0.0" pandas "tensordict>=0.8.0,<=0.10.0,!=0.9.0" torchdata \
  ray[default] codetiming hydra-core pylatexenc qwen-vl-utils wandb dill pybind11 liger-kernel mathruler \
  pytest py-spy pre-commit ruff tensorboard

uv pip install "nvidia-ml-py>=12.560.30" "fastapi[standard]>=0.115.0" "optree>=0.13.0" "pydantic>=2.9" "grpcio>=1.62.1"

# flash attention
pip install flash-attn==2.8.1 --no-build-isolation

# Megatron-Core
pip install "onnxscript==0.3.1"
NVTE_FRAMEWORK=pytorch pip install --no-deps git+https://github.com/NVIDIA/TransformerEngine.git@v2.6
pip install --no-deps git+https://github.com/NVIDIA/Megatron-LM.git@core_v0.13.1

# fix opencv
pip install opencv-python
pip install opencv-fixer && \
    python -c "from opencv_fixer import AutoFix; AutoFix()"

# for megatron-core
pip install nvidia-cudnn-cu12==9.10.2.21

uv pip install git+https://github.com/ISEEKYAN/mbridge
uv pip install nvidia-ml-py
uv pip install --no-deps -e .

# apex
# https://github.com/NVIDIA/apex?tab=readme-ov-file#using-environment-variables-recommended
APEX_CPP_EXT=1 APEX_CUDA_EXT=1 pip install -v --no-build-isolation .
