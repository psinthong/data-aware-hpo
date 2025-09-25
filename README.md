# Ray Tune Experiments on Slurm

This repository contains scripts and examples for running distributed hyperparameter tuning with Ray Tune on a Slurm-managed cluster. It also includes a custom Ray Tune search algorithm, `OrderByParamSearch`, which allows sorting trials by a specific hyperparameter.

## Prerequisites

Before running the experiments, ensure you have the necessary Python packages installed. You can install them using the provided `requirements.txt` file:

```bash
pip install -r requirements.txt
```

## 1. Running Ray Tune on Slurm

This section explains how to configure and run a Ray Tune job on a Slurm cluster for distributed training. The setup consists of a head node that orchestrates the tuning and multiple worker nodes that execute the training trials.

### File Descriptions

- **`head.sh`**: The main submission script for Slurm. It's responsible for setting up the environment for the head node of the Ray cluster.
- **`launchWorkers.sh`**: A helper script that is executed on all other allocated nodes to start Ray worker processes and connect them to the head node.
- **`ray_tune_pytorch.py`**: The core Python script that defines the PyTorch model, the training logic, and the Ray Tune experiment configuration.

### Detailed Configuration: `head.sh`

The `head.sh` script is the entry point for the Slurm job. Let's break down its key components:

```bash
#!/bin/bash
#SBATCH -p gpu                          # 1. Specify the partition (queue) to run the job on.
#SBATCH -c 16                           # 2. Request 16 CPUs per task.
#SBATCH --ntasks-per-node=1             # 3. Run one task on each allocated node.
#SBATCH --gpus=5                        # 4. Request 5 GPUs per node.
#SBATCH -t 00:10:00                     # 5. Set a maximum wall-clock time limit of 10 minutes.
#SBATCH -A lt200238                     # 6. Specify the project account for resource allocation.
#SBATCH -J RayTune                      # 7. Set the name of the job to "RayTune".

# Load necessary modules and activate the conda environment
module load Mamba/23.11.0-0
conda activate dlrm

# Set up Ray head node environment variables
export HEAD_NODE=$(hostname) # Get the hostname of the current node, which will be the head.
export RAY_PORT=34567        # Choose a specific port for the Ray head.

# Get the list of all nodes allocated to the job
nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
nodes_array=($nodes)
head_node=${nodes_array[0]}

echo "Head node: $head_node"

# ... (SSH tunneling instructions for Ray Dashboard) ...

# Start the Ray head node in the background
ray start --head --dashboard-host=$head_node --node-ip-address=$HEAD_NODE --port=$RAY_PORT --num-cpus=2 --block &
sleep 20

# Launch worker nodes on all other allocated nodes using srun
srun launchWorkers.sh &
ray_cluster_pid=$!

# Run the main Python script for hyperparameter tuning
python ray_tune_pytorch.py

# Clean up and shut down the Ray cluster after the script finishes
kill $ray_cluster_pid
```

**Explanation:**
1.  The script begins with `SBATCH` directives that tell Slurm how to allocate resources.
2.  It then sets environment variables (`HEAD_NODE`, `RAY_PORT`) that are crucial for the Ray cluster to communicate. `HEAD_NODE` stores the address of the master node.
3.  `ray start --head` initializes the Ray head process on the first allocated node.
4.  `srun launchWorkers.sh` executes the worker script on the other nodes in the allocation. `srun` is a Slurm command to run parallel jobs.
5.  Finally, it runs the `ray_tune_pytorch.py` script, which connects to the now-established Ray cluster and starts the tuning process.

### Detailed Configuration: `launchWorkers.sh`

This script is simple but essential for creating the distributed cluster. It's executed by `srun` from the `head.sh` script on each allocated node.

```bash
#!/bin/bash

module load Mamba/23.11.0-0
conda activate dlrm

# The SLURM_PROCID environment variable is used to differentiate nodes.
# The process with ID 0 is the one running on the head node.
if [[ "$SLURM_PROCID" -eq "0" ]]; then
        echo "Ray head node already started..."
        sleep 20
else
        # For all other nodes, start a Ray worker process.
        # It connects to the head node using the environment variables set in head.sh.
        ray start --address "${HEAD_NODE}:${RAY_PORT}" --num-cpus=2 --block
        sleep 20
        echo "ray worker started!"
fi
```

**Explanation:**
- The script checks the `SLURM_PROCID`. If it's `0`, it means the script is running on the head node, so it does nothing.
- For any other `SLURM_PROCID`, it executes `ray start` without the `--head` flag, which tells Ray to start a worker process and connect to the head node at the address specified by `${HEAD_NODE}:${RAY_PORT}`.

### How to Run

1.  **Submit the Job**: Submit the `head.sh` script to the Slurm scheduler.
    ```bash
    sbatch head.sh
    ```
2.  **Access the Ray Dashboard**: The `head.sh` script will print an SSH command to your Slurm output file (e.g., `slurm-xxxx.out`). This command creates an SSH tunnel that allows you to access the Ray Dashboard from your local machine.
    ```
    Copy/Paste the following command into your local terminal 
    --------------------------------------------------------------------
    ssh -L 8265:<head-node-hostname>:8265 $USER@lanta.nstda.or.th
    --------------------------------------------------------------------
    ```
    Run this command on your local machine and then navigate to `http://localhost:8265` in your web browser to view the dashboard.

### Results

Here is an example of the Ray Dashboard showing the cluster resources and running tasks:
![Ray Tune on Slurm Result](image/slurm_raytune/-16c.png)

## 2. `OrderByParamSearch` - Custom Search Algorithm

This project includes a custom Ray Tune search algorithm, `OrderByParamSearch`, designed to execute trials in a specific, pre-defined order based on a hyperparameter's value.

### How It Works

The `OrderByParamSearch` algorithm (defined in `search_alg_order.py`) extends Ray Tune's `BasicVariantGenerator`. Instead of suggesting trials randomly or with a complex optimization strategy, it performs the following steps:
1.  **Generate All Configurations**: At the start of the experiment, it generates all possible trial configurations from the search space.
2.  **Sort Configurations**: It then sorts these configurations based on the value of a specified hyperparameter (e.g., `batch_size`, `lr`). The sorting can be ascending or descending.
3.  **Queue and Suggest**: The sorted trials are added to a queue. The algorithm then suggests them one by one as resources become available, ensuring they run in the desired order.

This is particularly useful when you want to prioritize trials, for instance, by running experiments with smaller models or smaller batch sizes first to get quick feedback before moving on to more resource-intensive trials.

### Usage and Configuration

The algorithm is instantiated and passed to the `tune.Tuner` in the `ray_tune_pytorch.py` script. Here’s how to configure it:

```python
from search_alg_order import OrderByParamSearch

# ...

search_alg = OrderByParamSearch(
    key_path="batch_size",
    ascending=True,
    max_concurrent=0
)

tuner = tune.Tuner(
    # ...
    tune_config=tune.TuneConfig(
        search_alg=search_alg,
        # ...
    ),
)
results = tuner.fit()
```

**Configuration Parameters:**

`OrderByParamSearch` accepts the following parameters:

-   `key_path` (str): This specifies the name of the hyperparameter in your search space that you want to sort the trials by. In the example, `key_path="batch_size"` means the trials will be ordered based on the `batch_size` value.
-   `ascending` (bool): This determines the sorting direction.
    -   If `True`, trials will be sorted in ascending order (e.g., from the smallest `batch_size` to the largest).
    -   If `False`, trials will be sorted in descending order.
-   `max_concurrent` (int): This parameter controls how many trials can run simultaneously.
    -   If set to a positive integer (e.g., `4`), the algorithm will only allow up to that many trials to be active at once.
    -   If set to `0`, there is no limit. The algorithm will suggest as many trials as Ray Tune can run, effectively utilizing all available cluster resources. This is the recommended setting for maximizing throughput.

### Results

The following images show the results of two experiments, demonstrating how `OrderByParamSearch` controls the trial execution order.

1.  **Ascending Order**: Trials are sorted by `batch_size` in ascending order. The experiment starts with the smallest `batch_size`.
    ![Ascending Order Result](image/raytune_seach_alg_order/1.png)

2.  **Descending Order**: Trials are sorted by `batch_size` in descending order. The experiment starts with the largest `batch_size`.
    ![Descending Order Result](image/raytune_seach_alg_order/2.png)

As shown in the graphs, the order of trial execution directly follows the configuration of the `OrderByParamSearch` algorithm, proving its effectiveness in controlling the experiment flow.
