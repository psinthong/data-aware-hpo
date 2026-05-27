#!/bin/bash
#SBATCH -p gpu                          # Specify partition [Compute/Memory/GPU]
#SBATCH -c 16                      # Specify number of nodes and processors per task
#SBATCH --ntasks-per-node=1		        # Specify number of tasks per node
#SBATCH --gpus=5                        # Specify number of gpus per node
#SBATCH -t 00:10:00                    # Specify maximum time limit (hour: minute: second)
#SBATCH -A xxxxxx                     # Specify project name
#SBATCH -J RayTune                      # Specify job name


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

module load Mamba/23.11.0-0
conda activate ray_stable

export HEAD_NODE=$(hostname) # store head node's address
export RAY_PORT=34567 # choose a port to start Ray on the head node

nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
nodes_array=($nodes)
head_node=${nodes_array[0]}

echo "Head node: $head_node"

echo -e "

    Jupyter server is running on: $(hostname)
    Job starts at: $(date)

    Copy/Paste the following command into your local terminal
    --------------------------------------------------------------------
    ssh -L 8265:$head_node:8265 $USER@lanta.nstda.or.th
    --------------------------------------------------------------------
    "


# Launch single-node ray cluster as a background process: only node is the head node!
ray start --head --dashboard-host=$head_node --node-ip-address=$HEAD_NODE --port=$RAY_PORT --num-cpus=2 --block &
sleep 20

# Launch worker nodes on all the other nodes allocated by the job ##
srun "$SCRIPT_DIR/launchWorkers.sh" &
ray_cluster_pid=$!

python "$SCRIPT_DIR/ray_tune_pytorch.py"

## Shut down Ray worker nodes after the Python script exits ##
kill $ray_cluster_pid
