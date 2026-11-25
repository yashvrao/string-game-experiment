"""Strict JSON decoding and experiment artifact writers."""
import json
from pathlib import Path


def strict_json(raw):
    def reject_constant(value):
        raise ValueError(f"Non-finite JSON constant: {value}")
    def unique_pairs(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"Duplicate JSON key: {key}")
            obj[key] = value
        return obj
    obj = json.loads(raw, parse_constant=reject_constant, object_pairs_hook=unique_pairs)
    if not isinstance(obj, dict):
        raise ValueError("Response must be a JSON object")
    return obj


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def jsonl_writer(stream, extra=None):
    def emit(row):
        stream.write(json.dumps({**(extra or {}), **row}, allow_nan=False)+"\n")
        stream.flush()
    return emit
