"""Safety checks for the local-only setup helper.

All fixtures are temporary dummy inputs. They are not recordings or study results.
"""
import hashlib
import importlib.util
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import random
import tempfile
import unittest


SPEC = importlib.util.spec_from_file_location(
    "configure_study", Path(__file__).resolve().parents[1] / "tools" / "configure_study.py")
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)


def fixture(root):
    (root / "original").mkdir(parents=True)
    (root / "clips").mkdir()
    trials = []
    for i in range(12):
        identifier = f"clip{i + 1:03d}"
        payload = f"dummy test bytes {i}".encode()
        (root / "clips" / (identifier + ".avi")).write_bytes(payload)
        trials.append({"case": {"id": identifier, "truth": "pour",
                                "prediction": "pour" if i < 6 else "stir",
                                "clip_sha256": hashlib.sha256(payload).hexdigest()},
                       "condition_A": "explanation" if i % 2 == 0 else "label_only",
                       "condition_B": "label_only" if i % 2 == 0 else "explanation"})
    original = {"trials": trials, "labels": setup.LABELS, "prompts": [["dummy test prompt"]] * 3}
    manifest = {"schema_version": 1, **original,
                "participants": {f"P{i:02d}": {"role": "A" if i <= 10 else "B",
                                                "order": list(range(12)), "order_seed": i}
                                 for i in range(1, 21)}}
    write_manifests(root, original, manifest)
    return original, manifest


def write_manifests(root, original, manifest):
    payload = json.dumps(original).encode()
    (root / "original" / "trial_manifest.json").write_bytes(payload)
    manifest["original_manifest_sha256"] = hashlib.sha256(payload).hexdigest()
    (root / "followup_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class ConfigureStudyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.destination = self.root / "destination"
        self.original, self.manifest = fixture(self.source)

    def test_only_allowlisted_inputs_are_copied(self):
        (self.source / "responses").mkdir()
        (self.source / "responses" / "PRIVATE.txt").write_text("must stay local")
        (self.source / "session_events.jsonl").write_text("must stay local")
        (self.source / "analysis").mkdir()
        (self.source / "analysis" / "PRIVATE.txt").write_text("must stay local")
        self.assertEqual(setup.configure(self.source, self.destination), 14)
        expected = {"followup_manifest.json", "original/trial_manifest.json"}
        expected.update(f"clips/clip{i:03d}.avi" for i in range(1, 13))
        actual = {p.relative_to(self.destination).as_posix() for p in self.destination.rglob("*") if p.is_file()}
        self.assertEqual(actual, expected)
        for relative in expected:
            self.assertEqual((self.source / relative).read_bytes(), (self.destination / relative).read_bytes())

    def test_bad_clip_hash_writes_nothing(self):
        (self.source / "clips" / "clip012.avi").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Clip hash mismatch"):
            setup.configure(self.source, self.destination)
        self.assertFalse(self.destination.exists())

    def test_bad_original_hash_writes_nothing(self):
        (self.source / "original" / "trial_manifest.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "manifest hash mismatch"):
            setup.configure(self.source, self.destination)
        self.assertFalse(self.destination.exists())

    def test_path_traversal_is_rejected(self):
        self.original["trials"][0]["case"]["id"] = "../PRIVATE"
        write_manifests(self.source, self.original, self.manifest)
        with self.assertRaisesRegex(ValueError, "Clip IDs"):
            setup.configure(self.source, self.destination)
        self.assertFalse(self.destination.exists())

    def test_existing_response_data_is_not_touched(self):
        responses = self.destination / "responses"
        responses.mkdir(parents=True)
        marker = responses / "PRIVATE.txt"
        marker.write_text("preserve existing session")
        with self.assertRaisesRegex(ValueError, "already contains responses"):
            setup.configure(self.source, self.destination)
        self.assertEqual(marker.read_text(), "preserve existing session")
        self.assertFalse((self.destination / "followup_manifest.json").exists())

    def test_second_setup_refuses_to_overwrite(self):
        setup.configure(self.source, self.destination)
        before = (self.destination / "followup_manifest.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "already contains"):
            setup.configure(self.source, self.destination)
        self.assertEqual((self.destination / "followup_manifest.json").read_bytes(), before)

    def test_unbalanced_conditions_are_rejected(self):
        self.original["trials"][0]["condition_A"] = "label_only"
        self.original["trials"][0]["condition_B"] = "explanation"
        write_manifests(self.source, self.original, self.manifest)
        with self.assertRaisesRegex(ValueError, "three correct and three incorrect"):
            setup.configure(self.source, self.destination)
        self.assertFalse(self.destination.exists())

    def experiment_source(self):
        # Emulate prepare_trials.py output location, without real video or responses.
        (self.source / "trial_manifest.json").write_bytes(
            (self.source / "original" / "trial_manifest.json").read_bytes())
        return self.source

    def test_experiment_allocations_are_balanced_and_reproducible(self):
        experiment = self.experiment_source()
        setup.configure(experiment, self.destination, from_experiment=True)
        output = json.loads((self.destination / "followup_manifest.json").read_text())
        self.assertEqual(output["assignment_seed"], 56302026)
        self.assertEqual(output["participant_capacity"], 20)
        allocations = output["participants"]
        self.assertEqual(setup.Counter(p["role"] for p in allocations.values()), {"A": 10, "B": 10})
        self.assertEqual(len({tuple(p["order"]) for p in allocations.values()}), 20)
        roles = ["A"] * 10 + ["B"] * 10
        random.Random(56302026).shuffle(roles)
        for index in range(1, 21):
            participant = allocations[f"P{index:02d}"]
            expected_order = list(range(12))
            random.Random(56310000 + index).shuffle(expected_order)
            self.assertEqual(participant, {"role": roles[index - 1],
                                          "order_seed": 56310000 + index,
                                          "order": expected_order})
        other = self.root / "second_destination"
        setup.configure(experiment, other, from_experiment=True)
        second = json.loads((other / "followup_manifest.json").read_text())
        self.assertEqual(output["participants"], second["participants"])
        self.assertEqual(output["trials"], self.original["trials"])
        # A generated study must pass the same validator as an imported kit.
        self.assertEqual(len(setup.input_plan(self.destination)), 14)

    def test_experiment_does_not_import_other_outputs(self):
        experiment = self.experiment_source()
        (experiment / "predictions.json").write_text("private local output")
        (experiment / "metrics.json").write_text("private local output")
        (experiment / "responses").mkdir()
        (experiment / "responses" / "PRIVATE.txt").write_text("do not import")
        setup.configure(experiment, self.destination, from_experiment=True)
        expected = {"followup_manifest.json", "original/trial_manifest.json"}
        expected.update(f"clips/clip{i:03d}.avi" for i in range(1, 13))
        actual = {p.relative_to(self.destination).as_posix() for p in self.destination.rglob("*") if p.is_file()}
        self.assertEqual(actual, expected)

    def test_experiment_hash_mismatch_creates_no_destination(self):
        experiment = self.experiment_source()
        (experiment / "clips" / "clip001.avi").write_bytes(b"incorrect bytes")
        with self.assertRaisesRegex(ValueError, "Clip hash mismatch"):
            setup.configure(experiment, self.destination, from_experiment=True)
        self.assertFalse(self.destination.exists())

    def test_cli_requires_exactly_one_source_mode(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as missing:
            setup.main([])
        self.assertEqual(missing.exception.code, 2)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as both:
            setup.main(["--from-study", str(self.source), "--from-experiment", str(self.source)])
        self.assertEqual(both.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
