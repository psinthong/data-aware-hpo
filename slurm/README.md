# Ray Tune on slurm

This directory contains the standalone slurm example for running distributed hyperparameter tuning with Ray Tune. The setup consists of a head node that orchestrates tuning and worker nodes that execute training trials.

## Files

- [`head.sh`](head.sh): main slurm submission script. It sets up the Ray head node.
- [`launchWorkers.sh`](launchWorkers.sh): worker launcher used by `srun` to connect other allocated nodes to the Ray head.
- [`ray_tune_pytorch.py`](ray_tune_pytorch.py): CIFAR-10/FakeData Ray Tune example.
- [`test_raytune.py`](test_raytune.py): small Ray cluster visibility check.

## Detailed Configuration: head.sh

The `head.sh` script is the entry point for the slurm job. Key parts:

```bash
#!/bin/bash
#SBATCH -p gpu
#SBATCH -c 16
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=5
#SBATCH -t 00:10:00
#SBATCH -A xxxxx
#SBATCH -J RayTune

module load Mamba/23.11.0-0
conda activate ray_stable

export HEAD_NODE=$(hostname)
export RAY_PORT=34567

nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
nodes_array=($nodes)
head_node=${nodes_array[0]}

ray start --head --dashboard-host=$head_node --node-ip-address=$HEAD_NODE --port=$RAY_PORT --num-cpus=2 --block &
sleep 20

srun "$SCRIPT_DIR/launchWorkers.sh" &
ray_cluster_pid=$!

python "$SCRIPT_DIR/ray_tune_pytorch.py"

kill $ray_cluster_pid
```

Explanation:

1. `SBATCH` directives tell slurm how to allocate resources.
2. `HEAD_NODE` and `RAY_PORT` define how the Ray workers connect to the head node.
3. `ray start --head` initializes the Ray head process on the first allocated node.
4. `srun "$SCRIPT_DIR/launchWorkers.sh"` starts Ray worker processes on the allocated nodes.
5. `python "$SCRIPT_DIR/ray_tune_pytorch.py"` connects to the Ray cluster and runs tuning.

## Detailed Configuration: launchWorkers.sh

`launchWorkers.sh` is executed by `srun` on each allocated node.

```bash
#!/bin/bash

module load Mamba/23.11.0-0
conda activate ray_stable

if [[ "$SLURM_PROCID" -eq "0" ]]; then
        echo "Ray head node already started..."
        sleep 20
else
        ray start --address "${HEAD_NODE}:${RAY_PORT}" --num-cpus=2 --block
        sleep 20
        echo "ray worker started!"
fi
```

If `SLURM_PROCID` is `0`, the process is on the head node and does nothing because the head has already started. Other processes start Ray workers and connect to `${HEAD_NODE}:${RAY_PORT}`.

## How to Run

From the repository root:

```bash
sbatch slurm/head.sh
```

Or from this directory:

```bash
cd slurm
sbatch head.sh
```

## Ray Dashboard

`head.sh` prints an SSH tunnel command in the slurm output:

```bash
ssh -L 8265:<head-node-hostname>:8265 $USER@lanta.nstda.or.th
```

After opening the tunnel, view the dashboard at:

```text
http://localhost:8265
```

## Results

Example Ray Dashboard:

![Ray Tune on slurm Result](../image/slurm_raytune/-16c.png)
