#!/bin/bash

INPUT_FILE=$1
OUTPUT_FILE=$2

for attempt in {1..5}; do
    if [ -f "${OUTPUT_FILE}" ]; then
        echo "File ${OUTPUT_FILE} exists. Moving to next index."
        break
    else
        echo "Attempt ${attempt}/20: File ${OUTPUT_FILE} does not exist."
        
        srun -p raise --gres=gpu:4 --quotatype=spot apptainer exec --nv --bind /share:/share,/mnt:/mnt /mnt/dhwfile/raise/user/wangxiaoyang/apptainer-image/vllm-cu128.sif python FailRateScorer.py --input_file ${INPUT_FILE} --output_file ${OUTPUT_FILE} --model /mnt/dhwfile/raise/user/zhuyun/Qwen3-30B-A3B-Instruct-2507
        
        sleep 5
        
        if [ -f "${OUTPUT_FILE}" ]; then
            echo "Training completed successfully."
            break
        fi
    fi
done