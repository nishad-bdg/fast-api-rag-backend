"""Reads the CSVs written by `evaluation.run_eval`."""

import csv
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[2] / "evaluation" / "results"


def read_results(directory: Path) -> dict[str, list[dict]]:
    """Raises FileNotFoundError if the evaluation has not been run."""
    files = {"retrieval": "retrieval.csv", "answers": "answers.csv", "questions": "answers_detail.csv"}
    results = {}
    for key, name in files.items():
        with open(directory / name, newline="", encoding="utf-8") as file:
            # an empty cell means "no value"
            results[key] = [{k: v if v != "" else None for k, v in row.items()}
                            for row in csv.DictReader(file)]
    return results
