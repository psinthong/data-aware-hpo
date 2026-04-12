#!/bin/bash
#SBATCH -p gpu                         # Specify partition [Compute/Memory/GPU]
#SBATCH -c 64                    # Specify number of nodes and processors per task
#SBATCH --ntasks-per-node=1		        # Specify number of tasks per node
#SBATCH --gpus=4                    # Specify number of gpus per node
#SBATCH -t 24:00:00                    # Specify maximum time limit (hour: minute: second)
#SBATCH -A lt200238                     # Specify project name
#SBATCH -J xxxxxxx                      # Specify job name


module load Mamba/23.11.0-0
conda activate ray_stable
cd "$SLURM_SUBMIT_DIR"
python -c "import sys, numpy; print(sys.executable); print('numpy', numpy.__version__)"

export HEAD_NODE=$(hostname) # store head node's address
export RAY_PORT=34567 # choose a port to start Ray on the head node

nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
nodes_array=($nodes)
head_node=${nodes_array[0]}



export CUDA_VISIBLE_DEVICES=0,1,2,3
rm -rf /tmp/dave
export RAY_TMPDIR=/tmp/dave

echo "Head node: $head_node"

echo -e "

    Jupyter server is running on: $(hostname)
    Job starts at: $(date)

    Copy/Paste the following command into your local terminal
    --------------------------------------------------------------------
    ssh -L 8265:$head_node:8265 $USER@lanta.nstda.or.th -i id_rsa
    --------------------------------------------------------------------

    Open a browser on your local machine with the following address
    --------------------------------------------------------------------
    http://localhost:${port}/?token=XXXXXXXX (see your token below)
    --------------------------------------------------------------------
    "


# Launch single-node ray cluster as a background process: only node is the head node!
ray start --head --dashboard-host=$head_node --node-ip-address=$HEAD_NODE --port=$RAY_PORT --num-cpus=50 --block &
sleep 20

# Launch worker nodes on all the other nodes allocated by the job ##
srun launchWorkers.sh &
ray_cluster_pid=$!





# model = chronos2
# model="dlinear"
# model="patchtst"
# model="tide"
# model="timesfm"
model="chronos2"

# dataSize=1
# dataSize=5
# dataSize=10
# dataSize=20
dataSize=1

# max_concurrent=1
# max_concurrent=2
# max_concurrent=4
max_concurrent=1


echo "Running experiment for model: $model"
echo "Using data size: $dataSize GB"
echo "Max concurrent trials: $max_concurrent"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "output file: results-gpu/n1/${model}/max_concurrent_${max_concurrent}/${model}_${dataSize}GB_results-log.csv"

python run_experiment.py \
    --model $model \
    --data /project/lt200238-tsfm/Daveza/dataset/synthetic_traffic_${dataSize}gb.csv \
    --model_config configs/${model}_experiment/example_model_config.json \
    --tune_config configs/${model}_experiment/example_tune_config.json \
    --max_concurrent $max_concurrent \
    --log_sys_usage \
    --output_file results-gpu/n1/${model}/max_concurrent_${max_concurrent}/${model}_${dataSize}GB_results-log.csv
## Shut down Ray worker nodes after the Python script exits ##
kill $ray_cluster_pid



python run_experiment.py \
    --model dlinear_gluonts \
    --data dataset/ETT-small/ETTh1.csv \
    --model_config configs/dlinear_gluonts_experiment/example_model_config.json \
    --tune_config configs/dlinear_gluonts_experiment/example_tune_config.json \
    --max_concurrent 2 \
    --log_sys_usage \
    --output_file temp/results-test/dlinear_gluonts_local_cpu.csv