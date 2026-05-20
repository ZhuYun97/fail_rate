import json
import argparse
import math
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from tqdm import tqdm
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

try:
    from .qwen_vl_utils import process_vision_info
except ImportError:  # Standalone script execution fallback
    from qwen_vl_utils import process_vision_info
import os


def _count_jsonl_records(file_path: str) -> int:
    count = 0
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def _read_jsonl_chunk(
    file_path: str,
    start: int,
    end: int,
) -> List[Dict[str, Any]]:
    data: List[Dict[str, Any]] = []
    with open(file_path, 'r', encoding='utf-8') as f:
        current = 0
        for line in f:
            if current >= end:
                break
            line = line.strip()
            if not line:
                continue
            if start <= current < end:
                data.append(json.loads(line))
            current += 1
    return data


def _read_all_jsonl(file_path: str) -> List[Dict[str, Any]]:
    data: List[Dict[str, Any]] = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def _compute_chunk_bounds(
    total_records: int,
    chunks: int,
    index: int,
) -> Optional[Tuple[int, int]]:
    if total_records == 0:
        return None

    chunk_size = math.ceil(total_records / chunks)
    if chunk_size == 0:
        return None

    start = index * chunk_size
    if start >= total_records:
        return None

    end = min(start + chunk_size, total_records)
    return start, end


def _load_parquet_dataset(
    file_path: str,
    chunks: Optional[int] = None,
    index: Optional[int] = None,
) -> List[Dict[str, Any]]:
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        load_dataset = None

    if load_dataset is not None:
        dataset = load_dataset("parquet", data_files=file_path, split="train")
        total_records = len(dataset)

        if chunks and chunks > 0 and index is not None and index >= 0:
            bounds = _compute_chunk_bounds(total_records, chunks, index)
            if bounds is None:
                return []
            start, end = bounds
            dataset = dataset.select(range(start, end))

        return dataset.to_list()

    try:
        import pandas as pd  # type: ignore
    except ImportError as pandas_exc:
        raise RuntimeError(
            "Loading Parquet files requires the `datasets` or `pandas` package."
        ) from pandas_exc

    dataframe = pd.read_parquet(file_path)
    total_records = len(dataframe)

    if chunks and chunks > 0 and index is not None and index >= 0:
        bounds = _compute_chunk_bounds(total_records, chunks, index)
        if bounds is None:
            return []
        start, end = bounds
        dataframe = dataframe.iloc[start:end]

    return dataframe.to_dict(orient="records")


def load_dataset(
    file_path: str,
    chunks: Optional[int] = None,
    index: Optional[int] = None,
) -> List[Dict[str, Any]]:
    file_path_str = str(file_path)
    suffix = Path(file_path_str).suffix.lower()

    if suffix == ".parquet":
        return _load_parquet_dataset(file_path_str, chunks=chunks, index=index)

    with open(file_path_str, 'r', encoding='utf-8') as f:
        # Detect format without loading the whole file
        first_char = None
        while True:
            pos = f.tell()
            char = f.read(1)
            if not char:
                return []
            if char.isspace():
                continue
            first_char = char
            f.seek(pos)
            break

        if first_char == '[':
            data = json.load(f)
            if isinstance(data, dict):
                return [data]
            return data

    # JSONL fallback
    if chunks and chunks > 0 and index is not None and index >= 0:
        total_records = _count_jsonl_records(file_path_str)
        bounds = _compute_chunk_bounds(total_records, chunks, index)
        if bounds is None:
            return []
        start, end = bounds
        return _read_jsonl_chunk(file_path_str, start, end)

    return _read_all_jsonl(file_path_str)

def save_json(data: List[Dict[str, Any]], file_path: str, indent: Optional[int] = 2):
    dir_name = os.path.dirname(file_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)

    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)

def prepare_messages(question: str, image_path: Optional[str] = None) -> List[Dict]:
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Please solve the following problem step by step."}
    ]
    
    content = []
    
    if image_path:
        content.append({
                "type": "image",
                "image": image_path,
                "min_pixels": 4 * 28 * 28,
                "max_pixels": 4096 * 28 * 28,
        })
    # content.append({"type": "text", "text": f'Solve the following problem step by step. The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n{question}\n\nRemember to put your answer on its own line after "Answer:".',})
    content.append({"type": "text", "text": f'{question}\n You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The reasoning process MUST BE enclosed within tags. The final answer MUST BE put in <answer>final answer here</answer>.'})
    # content.append({"type": "text", "text": question})
    
    messages.append({
        "role": "user",
        "content": content
    })
    
    return messages

def extract_sharegpt_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    # Typical ShareGPT format exposes a list of conversations [{from, value}, ...]
    conversations = entry.get("conversations") or entry.get("messages")
    if not isinstance(conversations, list):
        return entry

    question_parts: List[str] = []
    image_path: Optional[str] = None

    for turn in conversations:
        speaker = turn.get("from") or turn.get("role")
        value = turn.get("value") or turn.get("content")

        if speaker in {"human", "user"}:
            if isinstance(value, str):
                question_parts.append(value)
            elif isinstance(value, list):
                for segment in value:
                    if isinstance(segment, dict):
                        if segment.get("type") == "text" and segment.get("text"):
                            question_parts.append(segment["text"])
                        if segment.get("type") == "image" and not image_path:
                            image_path = segment.get("image_url") or segment.get("image")
        elif speaker in {"system"} and isinstance(value, str):
            question_parts.insert(0, value)

        if image_path:
            break

    if not image_path:
        images = entry.get("images")
        if isinstance(images, list) and images:
            image_path = images[0]

    question = "\n\n".join(question_parts).strip()

    new_entry = dict(entry)
    if question:
        new_entry["question"] = question
    if image_path:
        new_entry["image_path"] = image_path

    return new_entry


def normalize_dataset(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized = []
    for entry in data:
        normalized.append(extract_sharegpt_entry(entry))
    return normalized


def prepare_batch_inputs(
    batch_data: List[Dict[str, Any]], 
    processor: AutoProcessor
) -> Tuple[List[Dict], List[int]]:
    llm_inputs_list = []
    new_data = []

    for item in batch_data:
        try:
            question = item.get('question', '')
            image_path = item.get('image_path', None)

            messages = prepare_messages(question, image_path)

            prompt = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            image_inputs, video_inputs, video_kwargs = process_vision_info(
                messages,
                return_video_kwargs=True
            )

            mm_data = {}
            if image_inputs is not None:
                mm_data["image"] = image_inputs
            if video_inputs is not None:
                mm_data["video"] = video_inputs

            llm_inputs = {
                "prompt": prompt,
                "multi_modal_data": mm_data,
                "mm_processor_kwargs": video_kwargs,
            }

            llm_inputs_list.append(llm_inputs)
            new_data.append(item)
        except Exception:
            continue

    return new_data, llm_inputs_list

def batch_rollout(
    data: List[Dict[str, Any]],
    processor: AutoProcessor,
    llm: LLM,
    sampling_params: SamplingParams,
    sample_size: int = 5
) -> List[Dict[str, Any]]:
    sampling_params_multi = SamplingParams(
        temperature=sampling_params.temperature,
        top_p=sampling_params.top_p,
        max_tokens=sampling_params.max_tokens,
        n=sample_size,
    )
        
    data, llm_inputs_list = prepare_batch_inputs(data, processor)
        
    outputs = llm.generate(llm_inputs_list, sampling_params=sampling_params_multi)
            
    for output_idx, output in enumerate(outputs):            
        rollouts = []
        for sample_idx, sample_output in enumerate(output.outputs):
            rollouts.append({
                'response': sample_output.text,
                'sample_id': sample_idx,
                })
                
        data[output_idx]['rollout'] = rollouts
    
    return data

def main():
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--input_file', type=str, default='math.jsonl')
    parser.add_argument('--output_file', type=str, default='math.jsonl')
    
    parser.add_argument('--model_path', type=str, default='/mnt/dhwfile/liuzheng/petrelfs/DCVLR/VLMEvalKit/models/qwen2.5vl-7b')
    parser.add_argument('--tensor_parallel_size', type=int, default=1)
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.9)
    
    parser.add_argument('--metrics_sample_size', type=int, default=5)
    parser.add_argument('--generation_size', type=int, default=8192)
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--top_p', type=float, default=0.95)
    
    parser.add_argument('--chunks', type=int, default=1024)
    parser.add_argument('--index', type=int, default=0)
    
    args = parser.parse_args()
    
    raw_data = load_dataset(
        args.input_file,
        chunks=args.chunks,
        index=args.index,
    )
    data = normalize_dataset(raw_data)

    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 10, "video": 10},
    )
    
    processor = AutoProcessor.from_pretrained(args.model_path)
    
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.generation_size,
    )
    
    data = batch_rollout(
        data,
        processor,
        llm,
        sampling_params,
        sample_size=args.metrics_sample_size
    )
    
    save_json(data, args.output_file)

if __name__ == "__main__":
    main()
    
    
    
# Qwen2.5VL 7B Rollout: 1000 sample * 5 rollouts: 20min  20k ~ 400min (4卡) 
# Qwen3 8B Thinking FailRate: 1000 sample 90min: 30min  20k ~ 1800min (4卡)