#!/bin/bash

#/mnt/dhwfile/doc_parse/models/qwen2.5-vl/Qwen2.5-VL-72B-Instruct

INPUT_FILE=$1
OUTPUT_FILE=$2
CHUNKS=$3
INDEX=$4

for attempt in {1..20}; do
    if [ -f "${OUTPUT_FILE}" ]; then
        echo "File ${OUTPUT_FILE} exists. Moving to next index."
        break
    else
        echo "Attempt ${attempt}/20: File ${OUTPUT_FILE} does not exist."
        echo "Running training for index ${INDEX}..."
        
        srun -p raise --gres=gpu:4 --quotatype=spot apptainer exec --nv --bind /share:/share,/mnt:/mnt /mnt/dhwfile/raise/user/wangxiaoyang/apptainer-image/vllm-cu128.sif python Rollout.py --input_file ${INPUT_FILE} --output_file ${OUTPUT_FILE} --chunks ${CHUNKS} --index ${INDEX} --model_path /mnt/dhwfile/raise/user/zhuyun/Qwen3-VL-4B-Instruct --tensor_parallel_size 1 --metrics_sample_size 4
        
        sleep 5
        
        if [ -f "${OUTPUT_FILE}" ]; then
            echo "Training completed successfully for index ${INDEX}."
            break
        fi
    fi
done

echo "Job completed for index ${INDEX}"