import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List


QUESTION_KEYS = ("task", "question", "problem", "Problem", "prompt")
SOLUTION_KEYS = ("step", "solution", "Solution", "rationale", "explanation")
ANSWER_KEYS = ("answer", "Answer", "target", "final_answer")
ID_KEYS = ("id", "ID", "problem_id")
YEAR_KEYS = ("year", "Year")
URL_KEYS = ("url", "URL", "source")


def _first_present(record: Dict[str, Any], keys: Iterable[str], default: Any = "") -> Any:
    for key in keys:
        if key in record and record[key] is not None:
            return record[key]
    return default


def _read_records(path: Path) -> List[Dict[str, Any]]:
    if path.suffix.lower() == ".parquet":
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError("Reading parquet AIME files requires pandas.") from exc
        return pd.read_parquet(path).to_dict(orient="records")

    with path.open("r", encoding="utf-8") as file:
        text = file.read().strip()

    if not text:
        return []

    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("data", "train", "test", "validation"):
            value = data.get(key)
            if isinstance(value, list):
                return value
    raise ValueError(f"Unsupported AIME data format in {path}")


def normalize_aime_answer(answer: Any) -> str:
    """Return the canonical AIME answer string, preserving leading zeros."""
    text = str(answer).strip()
    if not text:
        return ""

    boxed = _extract_boxed_content(text)
    if boxed:
        text = boxed

    matches = re.findall(r"-?\d+", text.replace(",", ""))
    if not matches:
        return text
    return matches[-1]


def aime_get_predict(pred_str: Any) -> str:
    """Extract an AIME-style integer answer from a model response."""
    if isinstance(pred_str, list):
        text = pred_str[0] if pred_str else ""
    else:
        text = pred_str
    text = str(text).split("A: ", 1)[-1]
    prediction = normalize_aime_answer(text)
    return prediction if prediction else "0"


def aime_is_correct(predicted: Any, target: Any) -> bool:
    """Compare AIME answers numerically so 025 and 25 match."""
    try:
        return int(normalize_aime_answer(predicted)) == int(normalize_aime_answer(target))
    except Exception:
        return False


def _extract_boxed_content(text: str) -> str:
    marker = "\\boxed"
    if marker not in text and "boxed" not in text:
        return ""

    remainder = text.split(marker, 1)[-1] if marker in text else text.split("boxed", 1)[-1]
    remainder = remainder.lstrip()
    if not remainder:
        return ""
    if remainder[0] != "{":
        return remainder.split("$", 1)[0].strip()

    depth = 0
    buffer = []
    for char in remainder[1:]:
        if char == "{":
            depth += 1
            buffer.append(char)
        elif char == "}":
            if depth == 0:
                break
            depth -= 1
            buffer.append(char)
        else:
            buffer.append(char)
    return "".join(buffer).strip()


def aime_data_process(dataset: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Normalize common AIME JSON/JSONL schemas into KVCOMM runner records."""
    normalized = []
    for index, record in enumerate(dataset):
        problem = str(_first_present(record, QUESTION_KEYS)).strip()
        if not problem:
            raise ValueError(f"AIME record {index} has no problem/question field: {record}")

        answer = normalize_aime_answer(_first_present(record, ANSWER_KEYS))
        if not answer:
            raise ValueError(f"AIME record {index} has no answer field: {record}")

        item = {
            "task": problem,
            "step": str(_first_present(record, SOLUTION_KEYS)).strip(),
            "answer": answer,
        }

        problem_id = _first_present(record, ID_KEYS, default="")
        year = _first_present(record, YEAR_KEYS, default="")
        url = _first_present(record, URL_KEYS, default="")
        if problem_id != "":
            item["id"] = str(problem_id)
        if year != "":
            item["year"] = str(year)
        if url != "":
            item["url"] = str(url)

        normalized.append(item)
    return normalized


def write_jsonl(records: List[Dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Normalize AIME data for KVCOMM.")
    parser.add_argument("--input", required=True, type=Path, help="Raw AIME JSON or JSONL file.")
    parser.add_argument(
        "--output",
        default=Path("datasets/aime/aime.jsonl"),
        type=Path,
        help="Normalized JSONL output path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = _read_records(args.input)
    normalized = aime_data_process(records)
    write_jsonl(normalized, args.output)
    print(f"Wrote {len(normalized)} normalized AIME records to {args.output}")


if __name__ == "__main__":
    main()
