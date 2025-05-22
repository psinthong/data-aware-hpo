#!/bin/bash
#SBATCH -p gpu                          # Specify partition [Compute/Memory/GPU]
#SBATCH -N 2 -c 16                      # Specify number of nodes and processors per task
#SBATCH --ntasks-per-node=1		        # Specify number of tasks per node
#SBATCH --gpus=4		                # Specify total number of GPUs
#SBATCH -t 00:10:00                    # Specify maximum time limit (hour: minute: second)
#SBATCH -A lt200238                     # Specify project name
#SBATCH -J RayTune                      # Specify job name



module load Mamba/23.11.0-0
conda activate dlrm

#export MASTER_PORT=$(expr 10000 + $(echo -n $SLURM_JOBID | tail -c 4))
#echo "MASTER_PORT="$MASTER_PORT

#export WORLD_SIZE=8   # should be obtained from $(($SLURM_NNODES * $SLURM_NTASKS_PER_NODE))
#echo "WORLD_SIZE="$WORLD_SIZE

#export WORLD_SIZE=$(($SLURM_NNODES * $SLURM_NTASKS_PER_NODE))
#echo "WORLD_SIZE="$WORLD_SIZE

#master_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
#export MASTER_ADDR=$master_addr
#echo "MASTER_ADDR="$MASTER_ADDR

#export NCCL_DEBUG=WARN
#echo "NCCL_DEBUG"$NCCL_DEBUG

echo "Python:" $(which python)
python - <<EOF
import ray
print("Ray version:", ray.__version__)
EOF


nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
nodes_array=($nodes)

head_node=${nodes_array[0]}
#head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address)
# if we detect a space character in the head node IP, we'll
# convert it to an ipv4 address. This step is optional.
#if [[ "$head_node_ip" == *" "* ]]; then
#IFS=' ' read -ra ADDR <<<"$head_node_ip"
#if [[ ${#ADDR[0]} -gt 16 ]]; then
#  head_node_ip=${ADDR[1]}
#else
#  head_node_ip=${ADDR[0]}
#fi
#echo "IPV6 address detected. We split the IPV4 address as $head_node_ip"
#fi
# __doc_head_address_end__

# __doc_head_ray_start__
port=6379
ip_head=$head_node:$port
export ip_head
echo "IP Head: $ip_head"

echo "Starting HEAD at $head_node"
srun ray start --head --node-ip-address="$head_node" --port=$port \
    --num-cpus=8  --num-gpus=2 --block &
# __doc_head_ray_end__

# __doc_worker_ray_start__
# optional, though may be useful in certain versions of Ray < 1.0.
sleep 10

# number of nodes other than the head node
worker_num=$((SLURM_JOB_NUM_NODES - 1))

for ((i = 1; i <= worker_num; i++)); do
    node_i=${nodes_array[$i]}
    echo "Starting WORKER $i at $node_i"
    srun ray start --address "$ip_head" \
        --num-cpus=8 --num-gpus=2  --block &
    sleep 5
done


srun python ray_tune_pytorch.py
