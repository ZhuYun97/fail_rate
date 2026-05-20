import argparse
import json
import os
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, TextIO


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read a JSONL or JSON file, compute the mean of 'score' values in each record's 'rollout' "
            "array, and append it as 'fail_score' to the original record."
        )
    )
    parser.add_argument("input", help="Absolute path to input JSONL or JSON file")
    parser.add_argument(
        "output",
        help=(
            "Absolute path to write output JSONL or JSON with appended 'fail_score' for each record"
        ),
    )
    parser.add_argument(
        "--encoding",
        default="utf-8",
        help="File encoding (default: utf-8)",
    )
    parser.add_argument(
        "--drop_rollout",
        action="store_true",
        help="If set, remove the 'rollout' field from the output records",
    )
    parser.add_argument(
        "--skip_when_missing",
        action="store_true",
        help=(
            "If set, skip writing records where 'rollout' is missing or contains no valid scores. "
            "By default such records are written with fail_score=null."
        ),
    )
    return parser.parse_args()


def iter_jsonl_lines(file_obj: Iterable[str]) -> Iterable[str]:
    for line in file_obj:
        if line.strip():
            yield line

def to_float_maybe(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def compute_average_score(rollout: Any) -> Optional[float]:
    if not isinstance(rollout, list):
        return None
    scores: List[float] = []
    for obj in rollout:
        if isinstance(obj, dict) and "score" in obj:
            score_value = to_float_maybe(obj.get("score"))
            if score_value is not None:
                scores.append(score_value)
    if not scores:
        return None
    return sum(scores) / len(scores)


class ProcessingCounters:
    def __init__(self) -> None:
        self.total = 0
        self.written = 0
        self.missing = 0
        self.errors = 0


def _indent_json_text(text: str, prefix: str) -> str:
    lines = text.splitlines()
    if not lines:
        return prefix.rstrip()
    return "\n".join(f"{prefix}{line}" for line in lines)


def _write_json_key_value(file_obj: TextIO, key: str, value: Any, base_indent: str) -> None:
    key_text = json.dumps(key, ensure_ascii=False)
    value_text = json.dumps(value, ensure_ascii=False, indent=2)
    lines = value_text.splitlines()
    if not lines:
        file_obj.write(f"{base_indent}{key_text}: null")
        return
    file_obj.write(f"{base_indent}{key_text}: {lines[0]}")
    for line in lines[1:]:
        file_obj.write(f"\n{base_indent}{line}")


class StreamingJsonArrayWriter:
    def __init__(self, file_obj: TextIO, item_indent: str) -> None:
        self._file = file_obj
        self._item_indent = item_indent
        self._first = True

    def write(self, obj: Dict[str, Any]) -> None:
        serialized = json.dumps(obj, ensure_ascii=False, indent=2)
        indented = _indent_json_text(serialized, self._item_indent)
        if self._first:
            self._file.write(indented)
            self._first = False
        else:
            self._file.write(",\n")
            self._file.write(indented)

    def finish(self) -> None:
        if not self._first:
            self._file.write("\n")


class JsonStreamReader:
    def __init__(self, file_obj: TextIO, chunk_size: int = 1024 * 1024) -> None:
        self._file = file_obj
        self._chunk_size = chunk_size
        self._buffer = ""
        self._pos = 0
        self._decoder = json.JSONDecoder()
        self._eof = False

    def _read_more(self) -> None:
        if self._eof:
            return
        remainder = self._buffer[self._pos :]
        chunk = self._file.read(self._chunk_size)
        if chunk:
            self._buffer = remainder + chunk
            self._pos = 0
        else:
            self._buffer = remainder
            self._pos = 0
            self._eof = True

    def _current_char(self) -> str:
        while True:
            if self._pos < len(self._buffer):
                return self._buffer[self._pos]
            if self._eof:
                return ""
            self._read_more()

    def skip_whitespace(self) -> None:
        while True:
            while self._pos < len(self._buffer) and self._buffer[self._pos].isspace():
                self._pos += 1
            if self._pos < len(self._buffer) or self._eof:
                return
            self._read_more()

    def consume_char(self, expected: str) -> None:
        self.skip_whitespace()
        ch = self._current_char()
        if ch != expected:
            raise ValueError(f"Expected '{expected}' while parsing JSON stream")
        self._pos += 1

    def read_value(self) -> Any:
        self.skip_whitespace()
        while True:
            try:
                value, idx = self._decoder.raw_decode(self._buffer, self._pos)
            except json.JSONDecodeError as exc:
                if self._eof:
                    raise ValueError("Unexpected end of JSON input while decoding value") from exc
                self._read_more()
                continue
            self._pos = idx
            return value

    def iter_array(self) -> Iterable[Any]:
        self.consume_char("[")
        first = True
        while True:
            self.skip_whitespace()
            ch = self._current_char()
            if ch == "":
                raise ValueError("Unexpected end of JSON array")
            if ch == "]":
                self._pos += 1
                break
            if not first:
                if ch != ",":
                    raise ValueError("Expected ',' between array elements")
                self._pos += 1
                self.skip_whitespace()
            value = self.read_value()
            yield value
            first = False

    def iter_object_keys(self) -> Iterable[str]:
        self.consume_char("{")
        first = True
        while True:
            self.skip_whitespace()
            ch = self._current_char()
            if ch == "":
                raise ValueError("Unexpected end of JSON object")
            if ch == "}":
                self._pos += 1
                break
            if not first:
                if ch != ",":
                    raise ValueError("Expected ',' between object items")
                self._pos += 1
                self.skip_whitespace()
            key = self.read_value()
            if not isinstance(key, str):
                raise ValueError("JSON object keys must be strings")
            self.skip_whitespace()
            if self._current_char() != ":":
                raise ValueError("Expected ':' after object key")
            self._pos += 1
            yield key
            first = False


def _process_record(
    obj: Any,
    counters: ProcessingCounters,
    drop_rollout: bool,
    skip_when_missing: bool,
    writer: Callable[[Dict[str, Any]], None],
) -> None:
    counters.total += 1
    if not isinstance(obj, dict):
        counters.errors += 1
        return

    avg_score = compute_average_score(obj.get("rollout"))
    if avg_score is None:
        counters.missing += 1
        if skip_when_missing:
            return

    output_obj = dict(obj)
    if drop_rollout and "rollout" in output_obj:
        del output_obj["rollout"]
    output_obj["fail_score"] = avg_score

    writer(output_obj)
    counters.written += 1


def _process_json_array_stream(
    reader: JsonStreamReader,
    counters: ProcessingCounters,
    drop_rollout: bool,
    skip_when_missing: bool,
    writer: Callable[[Dict[str, Any]], None],
) -> None:
    for obj in reader.iter_array():
        _process_record(obj, counters, drop_rollout, skip_when_missing, writer)


def _process_json_array_sequence(
    reader: JsonStreamReader,
    counters: ProcessingCounters,
    drop_rollout: bool,
    skip_when_missing: bool,
    writer: Callable[[Dict[str, Any]], None],
) -> None:
    while True:
        _process_json_array_stream(
            reader, counters, drop_rollout, skip_when_missing, writer
        )
        reader.skip_whitespace()
        next_char = reader._current_char()
        if next_char == "[":
            continue
        if next_char == "":
            break
        raise ValueError(
            "Unexpected content after JSON array. Expected another array or end of input."
        )


def process_json_input(
    input_path: str,
    output_path: str,
    output_ext: str,
    encoding: str,
    drop_rollout: bool,
    skip_when_missing: bool,
    counters: ProcessingCounters,
) -> int:
    with open(input_path, "r", encoding=encoding) as fin:
        reader = JsonStreamReader(fin)
        reader.skip_whitespace()
        first_char = reader._current_char()

        if first_char == "[":
            if output_ext == ".jsonl":
                with open(output_path, "w", encoding=encoding) as fout:

                    def writer(obj: Dict[str, Any]) -> None:
                        json.dump(obj, fout, ensure_ascii=False)
                        fout.write("\n")

                    _process_json_array_sequence(
                        reader, counters, drop_rollout, skip_when_missing, writer
                    )
                return 0

            with open(output_path, "w", encoding=encoding) as fout:
                fout.write("[\n")
                array_writer = StreamingJsonArrayWriter(fout, "  ")

                def writer(obj: Dict[str, Any]) -> None:
                    array_writer.write(obj)

                _process_json_array_sequence(
                    reader, counters, drop_rollout, skip_when_missing, writer
                )
                array_writer.finish()
                fout.write("]\n")
            return 0

        if first_char == "{":
            if output_ext == ".jsonl":
                print(
                    "Cannot write dict-based JSON structure (with metadata) as JSONL output.",
                    file=sys.stderr,
                )
                return 1

            with open(output_path, "w", encoding=encoding) as fout:
                fout.write("{\n")
                fields_written = 0
                data_seen = False

                for key in reader.iter_object_keys():
                    if key == "data":
                        data_seen = True
                        if fields_written > 0:
                            fout.write(",\n")
                        fout.write('  "data": [\n')
                        array_writer = StreamingJsonArrayWriter(fout, "    ")

                        def writer(obj: Dict[str, Any]) -> None:
                            array_writer.write(obj)

                        _process_json_array_stream(
                            reader, counters, drop_rollout, skip_when_missing, writer
                        )
                        array_writer.finish()
                        fout.write("  ]")
                        fields_written += 1
                    else:
                        value = reader.read_value()
                        if fields_written > 0:
                            fout.write(",\n")
                        _write_json_key_value(fout, key, value, "  ")
                        fields_written += 1

                if not data_seen:
                    raise ValueError(
                        "Expected 'data' key containing a list when root JSON object is a dict."
                    )

                fout.write("\n}\n")
            return 0

    raise ValueError(
        "Unsupported JSON structure: expected list or dict containing 'data'."
    )

def main() -> int:
    args = parse_arguments()
    input_path: str = args.input
    output_path: str = args.output
    encoding: str = args.encoding
    drop_rollout: bool = args.drop_rollout
    skip_when_missing: bool = args.skip_when_missing

    counters = ProcessingCounters()

    try:
        input_ext = os.path.splitext(input_path)[1].lower()
        output_ext = os.path.splitext(output_path)[1].lower()

        if input_ext == ".jsonl":
            with open(input_path, "r", encoding=encoding) as fin, open(
                output_path, "w", encoding=encoding
            ) as fout:
                for line in iter_jsonl_lines(fin):
                    counters.total += 1
                    try:
                        obj: Dict[str, Any] = json.loads(line)
                    except json.JSONDecodeError:
                        counters.errors += 1
                        continue

                    if not isinstance(obj, dict):
                        counters.errors += 1
                        continue

                    avg_score = compute_average_score(obj.get("rollout"))
                    if avg_score is None:
                        counters.missing += 1
                        if skip_when_missing:
                            continue

                    obj["fail_score"] = avg_score
                    if drop_rollout and "rollout" in obj:
                        del obj["rollout"]

                    json.dump(obj, fout, ensure_ascii=False)
                    fout.write("\n")
                    counters.written += 1

        elif input_ext == ".json":
            try:
                status = process_json_input(
                    input_path,
                    output_path,
                    output_ext,
                    encoding,
                    drop_rollout,
                    skip_when_missing,
                    counters,
                )
            except ValueError as exc:
                print(str(exc), file=sys.stderr)
                return 1
            if status != 0:
                return status

        else:
            print(
                f"Unsupported input file extension '{input_ext}'. Expected '.jsonl' or '.json'.",
                file=sys.stderr,
            )
            return 1
    except FileNotFoundError as exc:
        print(f"File not found: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"I/O error: {exc}", file=sys.stderr)
        return 2

    print(
        (
            f"Done. input_records={counters.total} written={counters.written} "
            f"missing_or_empty_rollout={counters.missing} json_decode_errors={counters.errors}"
        ),
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


