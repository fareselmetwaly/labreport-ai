# Manual model testing

The four JSON files in this folder are editable test inputs, one per disease. Their starting values come from medians/modes calculated from the training split, only to provide a convenient example. They are not real patient cases or clinical recommendations.

1. Open the JSON file for the disease in a text editor, such as `diabetes.json`.
2. Change the values while keeping the exact field names and valid value types. For categories, use levels present in the training data (for example `Female`, `Male`, or a known `smoking_history` value).
3. Save the file and run the project command from the project root:

```bash
python3 src/08_predict_custom_input.py diabetes
```

Replace `diabetes` with `anemia`, `liver`, or `kidney` to use a different file. To use another JSON path:

```bash
python3 src/08_predict_custom_input.py diabetes --input path/to/my_diabetes.json
```

Set an unknown/missing value to `null` in JSON. The script creates the missing-value flag and fills it using a median/mode from that disease's training split, then sends the transformed row to the saved model. Unknown category values produce a warning because the encoder did not learn them in training.

The output is the model's class according to the dataset labels. The score is not a calibrated medical risk. Editing arbitrary numbers only demonstrates how the model responds; it cannot establish whether the answer is medically correct. To check correctness, compare against a known labeled record or use the aggregate test metrics, and do not use this demo for diagnosis.
