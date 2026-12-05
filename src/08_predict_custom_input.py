"""Run a saved disease classifier on manual_inputs/<disease>.json."""
from pathlib import Path
import argparse
import json
import sys

try:
    from src.model_service import CONFIG, ROOT, predict_record
except ModuleNotFoundError:
    # Direct execution sets sys.path to src/, so add the project root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.model_service import CONFIG, ROOT, predict_record

MANUAL_INPUTS = ROOT / "manual_inputs"


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict from one editable JSON feature record")
    parser.add_argument("disease", choices=CONFIG, help="anemia, diabetes, liver, or kidney")
    parser.add_argument("--input", help="optional JSON path; defaults to manual_inputs/<disease>.json")
    args = parser.parse_args()

    path = Path(args.input) if args.input else MANUAL_INPUTS / f"{args.disease}.json"
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        print(f"Input JSON not found: {path}", file=sys.stderr)
        return 2

    try:
        with path.open(encoding="utf-8") as handle:
            values = json.load(handle)
        result = predict_record(args.disease, values)
    except (json.JSONDecodeError, ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"تعذر إجراء التوقع: {exc}", file=sys.stderr)
        return 2

    print(f"Disease model: {args.disease}")
    print(f"Model output: {result['predicted_label_ar']}")
    print(
        "Score for the positive dataset label: "
        f"{result['positive_class_score']:.4f} (not a calibrated medical risk)"
    )
    if result["imputed_fields"]:
        print("Fields imputed from training: " + ", ".join(result["imputed_fields"]))
    if result["outside_training_range_fields"]:
        print("Outside observed training range: " + ", ".join(result["outside_training_range_fields"]))
    print("This is a dataset-model experiment, not a diagnosis or medical recommendation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
