#!/bin/bash

FILE=$1
CHUNKS=$2

INPUT_DIR=./rollout_results/$FILE
OUTPUT_DIR=./verify_results/$FILE

for INDEX in $(seq 0 $((CHUNKS-1))); do
    INPUT_FILE="${INPUT_DIR}/${INDEX}.json"
    OUTPUT_FILE="${OUTPUT_DIR}/${INDEX}.json"
    bash single_verify1.sh $INPUT_FILE $OUTPUT_FILE &
    sleep 1
done


# for INDEX in $(seq 0 $((CHUNKS-1))); do