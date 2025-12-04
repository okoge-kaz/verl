#!/bin/sh
#PBS -q rt_HF
#PBS -N rl_qwen3_8b
#PBS -l select=1
#PBS -l walltime=1:00:00
#PBS -j oe
#PBS -koed
#PBS -o outputs/qwen3_8b/

cd $PBS_O_WORKDIR
mkdir -p outputs/install

source /etc/profile.d/modules.sh
module use /home/acf15649kv/modules/modulefiles

module load cuda/12.8
module load cudnn/9.10.2
module load nccl/2.27.5-cuda12.9
module load hpcx/2.20

set -e

cleanup() {
  echo "Cleaning up Ray processes..."
  ray stop
  kill $(jobs -p) 2>/dev/null || true
}
trap cleanup EXIT SIGTERM

source .venv/bin/activate

JOB_ID=$(echo $PBS_JOBID | cut -d. -f1)
export MASTER_ADDR=$(/usr/sbin/ip a show dev bond0 | grep 'inet ' | awk '{ print $2 }' | cut -d "/" -f 1)
export MASTER_PORT=$((10000 + ($JOB_ID % 50000)))

echo "MASTER_ADDR=${MASTER_ADDR}"

# hostfile
export NUM_GPU_PER_NODE=8
NODE_TYPE="h200"

NODEFILE=$PBS_NODEFILE
NODE_COUNT=$(sort -u $NODEFILE | wc -l)
NUM_NODES=$NODE_COUNT
NUM_GPUS=$((${NUM_NODES} * ${NUM_GPU_PER_NODE}))

mkdir -p ./hostfile
HOSTFILE_NAME=./hostfile/hostfile_${JOB_ID}
sort -u "$PBS_NODEFILE" | while read -r line; do
  echo "${line} slots=${NUM_GPU_PER_NODE}"
done >"$HOSTFILE_NAME"

# Environment Variables
export NCCL_DEBUG=TRACE
export GPU_MAX_HW_QUEUES=2
export TORCH_NCCL_HIGH_PRIORITY=1
export NCCL_CHECKS_DISABLE=1
# export NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_8,mlx5_9
export NCCL_IB_GID_INDEX=3
export NCCL_CROSS_NIC=0
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_PROTO=Simple
export RCCL_MSCCL_ENABLE=0
export TOKENIZERS_PARALLELISM=false
export HSA_NO_SCRATCH_RECLAIM=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# Ray setup
mapfile -t NODES < <(sort -u "$PBS_NODEFILE")
HEAD_NODE=${NODES[0]}
WORKER_NODES=("${NODES[@]:1}")

export CONTROL_IFNAME="bond0"
export MASTER_ADDR=$(ip -4 addr show $CONTROL_IFNAME | grep -oP '(?<=inet\s)\d+(\.\d+){3}' | head -n 1)
export HEAD_IP=$MASTER_ADDR
PORT=6379
echo "Head Node: $HEAD_NODE ($HEAD_IP)"
echo "Worker Nodes: ${WORKER_NODES[*]}"

export GLOO_SOCKET_IFNAME=$CONTROL_IFNAME
export NCCL_SOCKET_IFNAME="bond0"
export NCCL_IB_HCA="^mlx5_ibn"
# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export CACHE_ROOT="/groups/gch51639/fujii/cache"
mkdir -p $CACHE_ROOT/torch_extensions
mkdir -p $CACHE_ROOT/nvte_cache
mkdir -p $CACHE_ROOT/triton_cache
export TORCH_EXTENSIONS_DIR="$CACHE_ROOT/torch_extensions"
export NVTE_CACHE_PATH="$CACHE_ROOT/nvte_cache"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton_cache"
export NVTE_FRAMEWORK_LOGGING=1
export RAY_DEDUP_LOGS=1
export TORCH_CUDA_ARCH_LIST="9.0"

# Ray starting Head Node
echo "Starting Ray Head on $HEAD_NODE..."
ray start --head \
  --node-ip-address=$HEAD_IP \
  --port=$PORT \
  --dashboard-port=8266 \
  --num-cpus=192 \
  --num-gpus=$NUM_GPU_PER_NODE \
  --disable-usage-stats \
  --block &

sleep 10  # waiting for head node launch

# Ray starting Worker Nodes
echo "Starting Ray Workers via mpirun..."
WORKER_CMD="
if [ \"\$(hostname)\" != \"$HEAD_NODE\" ]; then
  ray start --address=$HEAD_IP:$PORT --num-gpus=$NUM_GPU_PER_NODE --num-cpus=192 --disable-usage-stats --block &
else
  echo \"I am Head ($HEAD_NODE), skipping worker start.\";
fi
"
mpirun -np ${#NODES[@]} \
  --map-by ppr:1:node \
  -x PATH \
  -x LD_LIBRARY_PATH \
  -x NCCL_SOCKET_IFNAME \
  -x GLOO_SOCKET_IFNAME \
  -x NCCL_IB_HCA \
  -x NCCL_DEBUG \
  -x TORCH_EXTENSIONS_DIR \
  -x NVTE_CACHE_PATH \
  -x TRITON_CACHE_DIR \
  -x NVTE_FRAMEWORK_LOGGING \
  -x RAY_DEDUP_LOGS \
  bash -c "$WORKER_CMD" &

sleep 15  # waiting for worker nodes

python -c '
import ray
try:
    ray.init(address="auto")
    print("\n=== Ray Cluster Status ===")
    print(f"Number of nodes: {len(ray.nodes())}")
    for node in ray.nodes():
        print("Node: {}, Status: {}".format(node["NodeManagerHostname"], node["Alive"]))
    ray.shutdown()
    print("Ray initialization successful!")
except Exception as e:
    print(f"Ray initialization failed: {str(e)}")
'

# Job Launch
export RAY_ADDRESS="$HEAD_IP:$PORT"
echo "Running training script with RAY_ADDRESS=$RAY_ADDRESS"

project_name='DAPO-Qwen3-30b-MATH'
exp_name='DAPO-Qwen3-30b-MATH-megatron'

adv_estimator=grpo

use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=False
kl_loss_coef=0.0

clip_ratio_low=0.2
clip_ratio_high=0.28
max_prompt_length=$((1024 * 2))
max_response_length=$((1024 * 8))
enable_overlong_buffer=True
overlong_buffer_len=$((1024 * 4))
overlong_penalty_factor=1.0

loss_agg_mode="token-mean"

train_prompt_bsz=512
n_resp_per_prompt=16
train_prompt_mini_bsz=128
train_ppo_micro_batch_size_per_gpu=2
infer_ppo_micro_batch_size_per_gpu=2

# Paths
MODEL_PATH=Qwen/Qwen3-8B

RAY_DATA_HOME="/groups/gch51639/fujii/datasets/verl"
TRAIN_FILE=$RAY_DATA_HOME/math/gsm8k/train.parquet
TEST_FILE=$RAY_DATA_HOME/math/gsm8k/test.parquet

python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$TRAIN_FILE \
    data.val_files=$TEST_FILE \
    data.train_batch_size=1024 \
    data.max_prompt_length=512 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name='verl_grpo_example_gsm8k' \
    trainer.experiment_name='qwen3_8b_function_rm' \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=5 \
    trainer.total_epochs=15 $@

# Clean
ray stop
kill $(jobs -p)
