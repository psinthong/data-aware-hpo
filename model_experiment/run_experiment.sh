python run_experiment.py \
    --model $model \
    --data /project/lt200238-tsfm/Daveza/dataset/synthetic_traffic_${dataSize}gb.csv \
    --model_config configs/${model}_experiment/example_model_config.json \
    --tune_config configs/${model}_experiment/example_tune_config.json \
    --max_concurrent $max_concurrent \
    --log_sys_usage \
    --time \
    --output_file