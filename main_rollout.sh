#!/bin/bash

FILE=$1
CHUNKS=$2

# INPUT_FILE=/mnt/dhwfile/raise/dcvlr/mixed_data_for_failscore/$FILE.jsonl
# OUTPUT_DIR=/mnt/dhwfile/raise/dcvlr/mixed_data_for_failscore/FailScore/rollout/test/$FILE

INPUT_FILE=./processed_jsonl/$FILE.jsonl
OUTPUT_DIR=./rollout_results/$FILE

for INDEX in $(seq 0 $((CHUNKS-1))); do
    OUTPUT_FILE="${OUTPUT_DIR}/${INDEX}.json"
    bash single_rollout1.sh $INPUT_FILE $OUTPUT_FILE $CHUNKS $INDEX &
    sleep 1
done