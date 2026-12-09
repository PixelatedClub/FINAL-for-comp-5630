"""Artificial unit fixtures for graph validation, not experimental measurements."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location("plot_results", Path(__file__).resolve().parents[1] / "tools" / "plot_results.py")
plot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plot)


def predictions():
    return [
        {"id": "test-a", "truth": "pour", "baseline_prediction": "take", "prediction": "pour"},
        {"id": "test-b", "truth": "pour", "baseline_prediction": "pour", "prediction": "take"},
        {"id": "test-c", "truth": "take", "baseline_prediction": "take", "prediction": "take"},
    ]


def metric(correct, total):
    return {"correct": correct, "n": total, "rate": correct / total if total else None}


def human_result(people=1):
    return {"schema_version": 1, "primary_completed_people": people, "primary_configuration": "test-only",
            "primary_pooled": {
                "label_only": {"n": 6 * people, "final_accuracy": metric(2 * people, 6 * people), "correction": metric(people, 3 * people)},
                "explanation": {"n": 6 * people, "final_accuracy": metric(3 * people, 6 * people), "correction": metric(2 * people, 3 * people)},
            }}


class PlotResultsTests(unittest.TestCase):
    def test_counts_come_from_labels_and_preserve_absent_class(self):
        value = plot.model_counts(predictions())
        self.assertEqual(value["methods"]["Short"]["overall"], (2, 3))
        self.assertEqual(value["methods"]["Rich"]["recall"], [(1, 2), (0, 0), (1, 1)])
        self.assertEqual((value["majority_label"], value["majority"]), ("pour", (2, 3)))

    def test_invalid_prediction_records_are_rejected(self):
        for rows in ([], [predictions()[0], predictions()[0]], [{"id": "test-a", "truth": "pour"}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                plot.model_counts(rows)

    def test_human_numerators_denominators_and_rates_must_agree(self):
        result = human_result()
        result["primary_pooled"]["label_only"]["final_accuracy"]["rate"] = 0.9
        with self.assertRaises(ValueError):
            plot.human_counts(result)
        result = human_result()
        result["primary_pooled"]["explanation"]["correction"] = metric(1, 2)
        with self.assertRaises(ValueError):
            plot.human_counts(result)
        result = human_result()
        result["primary_pooled"]["label_only"]["final_accuracy"]["correct"] = True
        with self.assertRaises(ValueError):
            plot.human_counts(result)

    def test_human_graph_uses_primary_only(self):
        result = human_result()
        result["completed_people"] = 100
        result["descriptive_by_configuration_all_saved_rows"] = {"ignored": "not a primary result"}
        self.assertEqual(plot.human_counts(result)["people"], 1)
        self.assertEqual(plot.human_counts(result)["series"][1][1], [(3, 6), (2, 3)])

    def test_empty_primary_group_is_skipped_without_creating_graphs(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            data = base / "test-human.json"
            data.write_text(json.dumps(human_result(0)))
            paths, messages = plot.generate(human_results=data, output_dir=base / "graphs")
            self.assertEqual(paths, [])
            self.assertIn("no complete participants", messages[0])
            self.assertFalse((base / "graphs").exists())

    def test_invalid_second_input_writes_no_partial_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base / "predictions.json").write_text(json.dumps(predictions()))
            (base / "human.json").write_text("{}")
            with self.assertRaises(ValueError):
                plot.generate(base / "predictions.json", base / "human.json", base / "graphs")
            self.assertFalse((base / "graphs").exists())

    def test_vector_outputs_are_generated_from_fixtures(self):
        try:
            import reportlab  # noqa: F401
        except ImportError:
            self.skipTest("Install requirements-graphs.txt to exercise PDF/SVG rendering.")
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base / "predictions.json").write_text(json.dumps(predictions()))
            (base / "human.json").write_text(json.dumps(human_result()))
            paths, messages = plot.generate(base / "predictions.json", base / "human.json", base / "graphs")
            self.assertEqual(len(paths), 6)
            self.assertEqual(messages, [])
            for path in paths:
                self.assertGreater(path.stat().st_size, 100)
                if path.suffix == ".pdf":
                    self.assertTrue(path.read_bytes().startswith(b"%PDF"))
                else:
                    self.assertIn("<svg", path.read_text())


if __name__ == "__main__":
    unittest.main()
