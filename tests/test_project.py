import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.model_service import CONFIG, ROOT, load_model, load_training_data, predict_record

RAW_FILES = {
    "anemia": ("data/raw/الامراض/انيميا/anemia.csv", "Result"),
    "diabetes": ("data/raw/الامراض/سكر/diabetes_prediction_dataset.csv", "diabetes"),
    "liver": ("data/raw/الامراض/كبد/indian_liver_patient.csv", "Dataset"),
    "kidney": ("data/raw/الامراض/كلي/kidney_disease.csv", "classification"),
}


class ProjectWorkflowTests(unittest.TestCase):
    def test_raw_rows_are_preserved_across_train_and_test(self):
        for disease, (raw_path, target) in RAW_FILES.items():
            with self.subTest(disease=disease):
                raw = pd.read_csv(ROOT / raw_path)
                train = pd.read_csv(ROOT / "data" / "splits" / disease / "train.csv")
                test = pd.read_csv(ROOT / "data" / "splits" / disease / "test.csv")
                processed_train = pd.read_csv(ROOT / "data" / "processed" / disease / "train_imputed.csv")
                processed_test = pd.read_csv(ROOT / "data" / "processed" / disease / "test_imputed.csv")
                self.assertEqual(len(raw), len(train) + len(test))
                self.assertEqual(len(train), len(processed_train))
                self.assertEqual(len(test), len(processed_test))
                self.assertIn(target, processed_train.columns)
                self.assertIn(target, processed_test.columns)

    def test_identical_feature_rows_do_not_cross_splits(self):
        for disease, cfg in CONFIG.items():
            with self.subTest(disease=disease):
                features = cfg["features"]
                train = pd.read_csv(ROOT / "data" / "splits" / disease / "train.csv")[features]
                test = pd.read_csv(ROOT / "data" / "splits" / disease / "test.csv")[features]
                train_hashes = set(pd.util.hash_pandas_object(train, index=False).tolist())
                test_hashes = set(pd.util.hash_pandas_object(test, index=False).tolist())
                self.assertEqual(train_hashes.intersection(test_hashes), set())

    def test_processed_features_have_no_missing_values(self):
        for disease, cfg in CONFIG.items():
            with self.subTest(disease=disease):
                for split in ["train_imputed.csv", "test_imputed.csv"]:
                    frame = pd.read_csv(ROOT / "data" / "processed" / disease / split)
                    features = cfg["features"] + [f"{column}__was_missing" for column in cfg["features"]]
                    self.assertEqual(int(frame[features].isna().sum().sum()), 0)
                    self.assertEqual(int(frame[cfg["target"]].isna().sum()), 0)

    def test_imputation_values_match_training_statistics_only(self):
        parameters = pd.read_csv(ROOT / "reports" / "imputation_parameters.csv")
        for row in parameters.itertuples(index=False):
            if row.imputation_strategy == "no_missing_in_splits":
                continue
            with self.subTest(disease=row.dataset, feature=row.feature):
                train = pd.read_csv(ROOT / "data" / "splits" / row.dataset / "train.csv")
                if row.imputation_strategy == "median_from_train":
                    expected = train[row.feature].median()
                elif row.imputation_strategy == "most_frequent_from_train":
                    expected = train[row.feature].mode(dropna=True).iloc[0]
                else:
                    self.fail(f"Unexpected imputation strategy: {row.imputation_strategy}")
                observed = row.value_learned_from_training
                if isinstance(expected, (int, float, np.number)):
                    self.assertAlmostEqual(float(observed), float(expected), places=8)
                else:
                    self.assertEqual(str(observed), str(expected))

    def test_anemia_target_dependency_is_reported_as_a_caveat(self):
        report_path = ROOT / "reports" / "anemia_label_dependency_audit.csv"
        self.assertTrue(report_path.is_file(), "Run src/09_audit_anemia_label.py before testing")
        audit = pd.read_csv(report_path)
        self.assertEqual(len(audit), 2)
        self.assertTrue(audit["positive_max_below_negative_min"].all())
        self.assertTrue((audit["gender_hemoglobin_pairs_with_conflicting_labels"] == 0).all())

    def test_evaluation_metrics_cover_all_datasets_and_models(self):
        metrics = pd.read_csv(ROOT / "reports" / "model_evaluation_metrics.csv")
        self.assertEqual(set(metrics["dataset"]), set(CONFIG))
        self.assertEqual(len(metrics), 8)
        for disease in CONFIG:
            rows = metrics[metrics["dataset"] == disease]
            self.assertEqual(set(rows["model"]), {"Majority-class baseline", "XGBoost"})
            for column in ["accuracy", "balanced_accuracy", "precision_positive", "recall_sensitivity_positive", "specificity_negative", "f1_positive", "roc_auc", "pr_auc_average_precision"]:
                self.assertTrue(rows[column].between(0, 1).all(), f"{disease}.{column} outside [0,1]")

    def test_saved_models_run_on_all_heldout_sets(self):
        for disease, cfg in CONFIG.items():
            with self.subTest(disease=disease):
                model = load_model(disease)
                frame = pd.read_csv(ROOT / "data" / "processed" / disease / "test_imputed.csv")
                model_features = cfg["features"] + [f"{column}__was_missing" for column in cfg["features"]]
                predictions = model.predict(frame[model_features])
                self.assertEqual(len(predictions), len(frame))
                self.assertTrue(set(np.unique(predictions)).issubset({0, 1}))

    def test_manual_examples_produce_valid_outputs_for_each_model(self):
        for disease, cfg in CONFIG.items():
            with self.subTest(disease=disease):
                values = json.loads((ROOT / "manual_inputs" / f"{disease}.json").read_text(encoding="utf-8"))
                result = predict_record(disease, values)
                self.assertIn(result["predicted_class"], (0, 1))
                self.assertIn(result["predicted_label_ar"], cfg["labels"].values())
                self.assertTrue(0 <= result["positive_class_score"] <= 1)

    def test_bad_or_incomplete_user_inputs_are_rejected_clearly(self):
        base = json.loads((ROOT / "manual_inputs" / "diabetes.json").read_text(encoding="utf-8"))
        with self.assertRaisesRegex(ValueError, "حقول ناقصة"):
            predict_record("diabetes", {key: value for key, value in base.items() if key != "age"})
        with self.assertRaisesRegex(ValueError, "حقول غير متوقعة"):
            predict_record("diabetes", {**base, "unknown_column": 1})
        with self.assertRaisesRegex(ValueError, "يجب أن يحتوي على رقم"):
            predict_record("diabetes", {**base, "age": "ليس رقمًا"})
        with self.assertRaisesRegex(ValueError, "فئات التدريب"):
            predict_record("diabetes", {**base, "gender": "unknown-gender"})
        with self.assertRaisesRegex(ValueError, "يقبل 0 أو 1"):
            predict_record("diabetes", {**base, "hypertension": 2})

    def test_missing_manual_value_uses_training_stat_and_reports_it(self):
        base = json.loads((ROOT / "manual_inputs" / "kidney.json").read_text(encoding="utf-8"))
        result = predict_record("kidney", {**base, "age": None})
        self.assertIn("age", result["imputed_fields"])
        self.assertTrue(np.isfinite(result["positive_class_score"]))

    def test_ui_builds_with_four_tabs(self):
        import app
        config = app.demo.get_config_file()
        tab_labels = [
            component.get("props", {}).get("label")
            for component in config.get("components", [])
            if component.get("type") == "tabitem"
        ]
        self.assertTrue({"الأنيميا", "السكري", "الكبد", "الكلى"}.issubset(set(tab_labels)))

    def test_ui_result_explains_prediction_and_rejects_invalid_input(self):
        import app
        defaults = json.loads((ROOT / "manual_inputs" / "diabetes.json").read_text(encoding="utf-8"))
        message, details = app._format_result("diabetes", defaults)
        self.assertIn("توقع الموديل", message)
        self.assertIn("ليست احتمالًا طبيًا معايرًا", message)
        self.assertIsInstance(details, dict)

        invalid = {**defaults, "age": "نص غير رقمي"}
        error_message, error_details = app._format_result("diabetes", invalid)
        self.assertIn("تعذّر إكمال التوقع", error_message)
        self.assertIsNone(error_details)


if __name__ == "__main__":
    unittest.main(verbosity=2)
