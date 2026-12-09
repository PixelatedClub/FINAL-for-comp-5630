"""Import the classroom tool's required local inputs, without participant data.

Reuse a local classroom kit with --from-study PATH, or initialize from the
outputs of experiment/prepare_trials.py with --from-experiment PATH.
This command never imports responses, event logs, or analysis outputs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import sys


REPOSITORY = Path(__file__).resolve().parents[1]
LABELS = ["pour", "stir", "take"]
CONDITIONS = {"label_only", "explanation"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    if isinstance(path, bytes):
        return hashlib.sha256(path).hexdigest()
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def local_file(root, relative):
    path = root / relative
    require(path.resolve().is_relative_to(root), f"Input escapes the study folder: {relative}")
    require(path.is_file(), f"Required input is missing: {relative}")
    return path


def input_plan(source):
    """Validate all inputs before returning an explicit file allowlist."""
    source = Path(source).resolve()
    manifest_path = local_file(source, "followup_manifest.json")
    original_path = local_file(source, "original/trial_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    original = json.loads(original_path.read_text(encoding="utf-8-sig"))
    return validated_plan(source, manifest, original, original_path, manifest_path)


def experiment_plan(source):
    """Build a fresh allocation manifest from actual local inference outputs."""
    source = Path(source).resolve()
    original_path = local_file(source, "trial_manifest.json")
    original = json.loads(original_path.read_text(encoding="utf-8-sig"))
    roles = ["A"] * 10 + ["B"] * 10
    random.Random(56302026).shuffle(roles)
    participants = {}
    for index, role in enumerate(roles, 1):
        order_seed = 56310000 + index
        order = list(range(12))
        random.Random(order_seed).shuffle(order)
        participants[f"P{index:02d}"] = {"role": role, "order_seed": order_seed, "order": order}
    manifest = {
        "schema_version": 1,
        "study": "COMP5630 classroom study prepared from local experiment outputs",
        "created_date_local": date.today().isoformat(),
        "participant_capacity": 20,
        "assignment_seed": 56302026,
        "original_manifest_sha256": digest(original_path),
        "participants": participants,
        "trials": original["trials"],
        "labels": original["labels"],
        "prompts": original["prompts"],
    }
    payload = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    return validated_plan(source, manifest, original, original_path, payload)


def validated_plan(source, manifest, original, original_path, manifest_input):
    """Shared validation for copied and newly allocated study manifests."""
    require(manifest.get("schema_version") == 1, "Unsupported manifest schema version.")
    require(digest(original_path) == manifest.get("original_manifest_sha256"),
            "Original manifest hash mismatch.")
    for key in ("trials", "labels", "prompts"):
        require(key in manifest and manifest[key] == original.get(key),
                f"Original and classroom manifests disagree on {key}.")
    require(manifest["labels"] == LABELS, "Expected pour, stir, and take labels.")
    trials = manifest["trials"]
    require(isinstance(trials, list) and len(trials) == 12, "Expected exactly 12 trials.")
    identifiers = set()
    correct = 0
    plan = [("followup_manifest.json", manifest_input, digest(manifest_input)),
            ("original/trial_manifest.json", original_path, digest(original_path))]
    for trial in trials:
        case = trial["case"]
        identifier = case["id"]
        require(isinstance(identifier, str) and re.fullmatch(r"clip[0-9]{3}", identifier),
                "Clip IDs must be clip followed by three digits.")
        require(identifier not in identifiers, f"Duplicate clip ID: {identifier}")
        identifiers.add(identifier)
        require(case["truth"] in LABELS and case["prediction"] in LABELS,
                f"Invalid action label for {identifier}.")
        correct += case["truth"] == case["prediction"]
        require({trial["condition_A"], trial["condition_B"]} == CONDITIONS,
                f"Non-complementary conditions for {identifier}.")
        relative = f"clips/{identifier}.avi"
        path = local_file(source, relative)
        checksum = digest(path)
        require(checksum == case.get("clip_sha256"), f"Clip hash mismatch: {identifier}")
        plan.append((relative, path, checksum))
    require(correct == 6, "Expected six correct and six incorrect model predictions.")
    people = manifest["participants"]
    require(isinstance(people, dict) and set(people) == {f"P{i:02d}" for i in range(1, 21)},
            "Expected exactly P01 through P20.")
    require(Counter(person["role"] for person in people.values()) == {"A": 10, "B": 10},
            "Expected ten A schedules and ten B schedules.")
    for participant, person in people.items():
        order = person["order"]
        require(isinstance(order, list) and all(type(i) is int for i in order)
                and sorted(order) == list(range(12)), f"Invalid trial order for {participant}.")
        require(type(person.get("order_seed")) is int, f"Missing order seed for {participant}.")
        for condition in CONDITIONS:
            chosen = [trial for trial in trials if trial["condition_" + person["role"]] == condition]
            require(len(chosen) == 6 and sum(t["case"]["truth"] == t["case"]["prediction"] for t in chosen) == 3,
                    f"Each condition must have three correct and three incorrect predictions: {participant}.")
    return plan


def configure(source, destination=REPOSITORY, *, from_experiment=False):
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    require(source != destination, "Source and destination must be different folders.")
    plan = experiment_plan(source) if from_experiment else input_plan(source)
    # Refuse to initialize over a study that has already been configured or used.
    protected = ["followup_manifest.json", "original/trial_manifest.json", "clips",
                 "responses", "session_events.jsonl", ".session.lock", "analysis"]
    for relative in protected:
        path = destination / relative
        require(not path.exists() and not path.is_symlink(),
                f"Destination already contains {relative}; use a fresh checkout.")
    for relative, _, _ in plan:
        require((destination / relative).resolve().is_relative_to(destination),
                f"Destination path escapes the tool folder: {relative}")
    created_files = []
    created_dirs = []
    try:
        for directory in (destination, destination / "original", destination / "clips"):
            if not directory.exists():
                directory.mkdir(parents=True)
                created_dirs.append(directory)
        for relative, source_path, expected in plan:
            target = destination / relative
            # Exclusive creation prevents replacement even if another process races us.
            with target.open("xb") as output:
                created_files.append(target)
                if isinstance(source_path, bytes):
                    output.write(source_path)
                else:
                    with source_path.open("rb") as input_stream:
                        shutil.copyfileobj(input_stream, output)
            require(digest(target) == expected, f"Input changed while copying: {relative}")
    except Exception:
        for path in reversed(created_files):
            path.unlink(missing_ok=True)
        for directory in reversed(created_dirs):
            try:
                directory.rmdir()
            except OSError:
                pass
        raise
    return len(plan)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--from-study", type=Path,
                        help="Existing local classroom kit; participant responses are not imported")
    inputs.add_argument("--from-experiment", type=Path,
                        help="Local experiment folder containing trial_manifest.json and clips/")
    parser.add_argument("--destination", type=Path, default=REPOSITORY,
                        help="Fresh tool checkout (default: the directory containing classroom_app.py)")
    args = parser.parse_args(argv)
    try:
        count = configure(args.from_experiment or args.from_study, args.destination,
                          from_experiment=args.from_experiment is not None)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Setup failed: {error}", file=sys.stderr)
        return 1
    print(f"Imported {count} verified input files into {args.destination.resolve()}.")
    print("No participant responses, event logs, or analysis results were imported.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
