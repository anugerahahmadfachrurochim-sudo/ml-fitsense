import json
from pathlib import Path


def save_prediction_log(path: Path, prediction: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(prediction) + "\n")
