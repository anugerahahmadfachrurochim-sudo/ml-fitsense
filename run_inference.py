import argparse
import json
from pathlib import Path
from src.inference import ActivityPredictor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="models")
    parser.add_argument("--activity", required=True)
    args = parser.parse_args()
    activity = json.loads(args.activity)
    result = ActivityPredictor(Path(args.models)).predict(activity)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
