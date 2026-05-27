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
