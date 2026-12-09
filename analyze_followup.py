"""Validate and summarize the separate classroom follow-up using saved responses.

No dependencies beyond Python's standard library. Missing responses stay missing.
Run: python analyze_followup.py [--study-dir PATH]
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

CONDITIONS = ("label_only", "explanation")
JUDGMENTS = {"correct", "incorrect", "uncertain"}
PRIMARY_VERSION = "classroom_v2"
PRIMARY_PLAYBACK_RATE = 3.0


def require(test, message):
    if not test:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configuration(row):
    return f"{row['interface_version']}@{row['playback_rate']:g}x"


def summarize(rows):
    result = {}
    homogeneous = len({configuration(r) for r in rows}) <= 1
    for condition in CONDITIONS:
        group = [r for r in rows if r["condition"] == condition]
        wrong = [r for r in group if r["model_error"]]
        right = [r for r in group if not r["model_error"]]
        metric = lambda count, n: {"correct": count, "n": n,
                                   "rate": count / n if n else None}
        result[condition] = {
            "n": len(group),
            "correction": metric(sum(r["final_correct"] for r in wrong), len(wrong)),
            "error_detection": metric(sum(r["judgment"] == "incorrect" for r in wrong), len(wrong)),
            "correct_acceptance": metric(sum(r["judgment"] == "correct" for r in right), len(right)),
            "final_accuracy": metric(sum(r["final_correct"] for r in group), len(group)),
            "median_seconds": statistics.median(r["seconds"] for r in group) if group and homogeneous else None,
            "timing_status": "within one interface and playback configuration" if homogeneous else "suppressed because rows mix interface versions or playback rates",
        }
    return result


def analyze(study_dir):
    manifest_path = study_dir / "followup_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    manifest_hash = sha256(manifest_path)
    require(manifest.get("schema_version") == 1, "Unsupported manifest schema_version")
    original_hash = manifest.get("original_manifest_sha256")
    require(isinstance(original_hash, str) and len(original_hash) == 64
            and all(c in "0123456789abcdef" for c in original_hash),
            "Invalid original_manifest_sha256")
    participants = manifest.get("participants", {})
    expected_people = {f"P{i:02d}" for i in range(1, 21)}
    require(set(participants) == expected_people, "Manifest must define P01 through P20")
    labels = manifest.get("labels", [])
    require(labels == ["pour", "stir", "take"], "Unexpected action labels")
    trials = manifest.get("trials", [])
    require(len(trials) == 12, "Manifest must contain 12 trials")
    cases = {}
    for trial in trials:
        case = trial["case"]
        case_id = case["id"]
        require(isinstance(case_id, str) and case_id not in cases, "Duplicate or invalid case ID")
        require(case["truth"] in labels and case["prediction"] in labels,
                f"Invalid truth or prediction for {case_id}")
        require({trial["condition_A"], trial["condition_B"]} == set(CONDITIONS),
                f"Conditions must be complementary for {case_id}")
        cases[case_id] = trial
    role_counts = Counter()
    for participant, allocation in participants.items():
        role = allocation.get("role")
        require(role in {"A", "B"}, f"Invalid role for {participant}")
        role_counts[role] += 1
        order = allocation.get("order")
        require(isinstance(order, list) and all(type(x) is int for x in order)
                and sorted(order) == list(range(12)), f"Invalid order for {participant}")
        require(type(allocation.get("order_seed")) is int, f"Invalid order_seed for {participant}")
        for condition in CONDITIONS:
            chosen = [t for t in trials if t["condition_" + role] == condition]
            require(len(chosen) == 6 and sum(t["case"]["truth"] != t["case"]["prediction"] for t in chosen) == 3,
                    f"Role {role} must have six trials and three model errors per condition")
    require(role_counts == {"A": 10, "B": 10}, "Expected ten participants in each counterbalance role")

    responses_dir = study_dir / "responses"
    if responses_dir.exists():
        require(not responses_dir.is_symlink(), "responses must be a regular directory")
        for path in responses_dir.glob("*.jsonl"):
            require(path.stem in participants, f"Unknown response file: {path.name}")
    completed, partial, absent, rows_by_person = [], [], [], {}
    for participant in sorted(participants):
        allocation = participants[participant]
        path = responses_dir / f"{participant}.jsonl"
        answers = []
        if path.exists():
            for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
                if line.strip():
                    try:
                        answers.append(json.loads(line))
                    except json.JSONDecodeError as error:
                        raise ValueError(f"{path.name}, line {number}: invalid JSON") from error
        seen, rows = set(), []
        for answer in answers:
            require(isinstance(answer, dict), f"Invalid record in {path.name}")
            case_id = answer.get("case_id")
            require(case_id in cases and case_id not in seen, f"Unknown or duplicate case in {path.name}: {case_id}")
            seen.add(case_id)
            require(answer.get("participant") == participant, f"Participant mismatch in {path.name}")
            require(answer.get("manifest_sha256") == manifest_hash, f"Manifest hash mismatch in {path.name}")
            if "original_manifest_sha256" in answer:
                require(answer["original_manifest_sha256"] == original_hash,
                        f"Original manifest hash mismatch in {path.name}")
            trial = cases[case_id]
            require(answer.get("condition") == trial["condition_" + allocation["role"]],
                    f"Condition mismatch for {participant}/{case_id}")
            require(answer.get("judgment") in JUDGMENTS, f"Invalid judgment for {participant}/{case_id}")
            require(answer.get("final_label") in labels + ["cannot tell"],
                    f"Invalid final label for {participant}/{case_id}")
            seconds = answer.get("seconds")
            require(type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0,
                    f"Invalid seconds for {participant}/{case_id}")
            require(type(answer.get("replays")) is int and answer["replays"] >= 0,
                    f"Invalid replay count for {participant}/{case_id}")
            has_version = "interface_version" in answer
            has_rate = "playback_rate" in answer
            require(has_version == has_rate, f"Incomplete interface metadata for {participant}/{case_id}")
            version = answer.get("interface_version", "classroom_v1")
            rate = answer.get("playback_rate", 1.0)
            require(isinstance(version, str) and version and len(version) <= 80
                    and all(c.isalnum() or c in "_.-" for c in version),
                    f"Invalid interface version for {participant}/{case_id}")
            require(type(rate) in (int, float) and math.isfinite(rate) and rate > 0,
                    f"Invalid playback rate for {participant}/{case_id}")
            for diagnostic in ("first_playback_seconds", "nominal_clip_seconds"):
                if diagnostic in answer:
                    value = answer[diagnostic]
                    require(type(value) in (int, float) and math.isfinite(value) and value > 0,
                            f"Invalid {diagnostic} for {participant}/{case_id}")
            stamp = answer.get("utc")
            require(isinstance(stamp, str), f"Missing UTC timestamp for {participant}/{case_id}")
            parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            require(parsed.tzinfo is not None, f"Timezone missing for {participant}/{case_id}")
            case = trial["case"]
            rows.append(dict(answer, truth=case["truth"], prediction=case["prediction"],
                             interface_version=version, playback_rate=float(rate), legacy_interface_metadata=not has_version,
                             model_error=case["truth"] != case["prediction"],
                             final_correct=answer["final_label"] == case["truth"]))
        expected_order = [trials[i]["case"]["id"] for i in allocation["order"]]
        require([r["case_id"] for r in rows] == expected_order[:len(rows)],
                f"Saved trial order does not match assigned order for {participant}")
        rows_by_person[participant] = rows
        (completed if len(rows) == 12 else partial if rows else absent).append(participant)

    configurations = {p: sorted({configuration(r) for r in rows}) for p, rows in rows_by_person.items()}
    primary_configuration = f"{PRIMARY_VERSION}@{PRIMARY_PLAYBACK_RATE:g}x"
    eligible = [p for p in completed if configurations[p] == [primary_configuration]]
    mixed = [p for p in participants if len(configurations[p]) > 1]
    complete_summaries = {p: {"role": participants[p]["role"], "configurations": configurations[p],
                             "primary_eligible": p in eligible, "conditions": summarize(rows_by_person[p])}
                          for p in completed}
    differences = {}
    for participant, value in complete_summaries.items():
        if participant not in eligible:
            continue
        conds = value["conditions"]
        a, b = conds["label_only"], conds["explanation"]
        differences[participant] = {
            key + "_rate_difference": b[key]["rate"] - a[key]["rate"]
            for key in ("correction", "error_detection", "correct_acceptance", "final_accuracy")}
    difference_summary = {}
    if differences:
        for key in next(iter(differences.values())):
            values = [v[key] for v in differences.values()]
            difference_summary[key] = {"participants": len(values), "mean": statistics.mean(values),
                                       "median": statistics.median(values), "min": min(values), "max": max(values)}
    result = {
        "schema_version": 1,
        "manifest_sha256": manifest_hash,
        "original_manifest_sha256": original_hash,
        "planned_people": 20,
        "assigned_role_counts": dict(role_counts),
        "completed_people": len(completed),
        "completed_role_counts": dict(Counter(participants[p]["role"] for p in completed)),
        "primary_configuration": primary_configuration,
        "primary_completed_people": len(eligible),
        "primary_participants": eligible,
        "primary_role_counts": dict(Counter(participants[p]["role"] for p in eligible)),
        "mixed_configuration_participants": mixed,
        "complete_participants_excluded_from_primary": [p for p in completed if p not in eligible],
        "record_configuration_counts": dict(Counter(configuration(r) for rows in rows_by_person.values() for r in rows)),
        "legacy_records_missing_version_fields": sum(r["legacy_interface_metadata"] for rows in rows_by_person.values() for r in rows),
        "complete_participants": complete_summaries,
        "primary_pooled": summarize([r for p in eligible for r in rows_by_person[p]]),
        "descriptive_by_configuration_all_saved_rows": {
            key: {"participants": sorted(p for p, rows in rows_by_person.items() if any(configuration(r) == key for r in rows)),
                  "conditions": summarize([r for rows in rows_by_person.values() for r in rows if configuration(r) == key])}
            for key in sorted({configuration(r) for rows in rows_by_person.values() for r in rows})},
        "within_person_difference_direction": "explanation minus label_only for accuracy and correction rates only; timing is diagnostic",
        "within_person_differences": differences,
        "descriptive_difference_summary": difference_summary,
        "incomplete_participants": {p: {"role": participants[p]["role"], "saved_trials": len(rows_by_person[p]),
                                        "missing_trials": 12 - len(rows_by_person[p]),
                                        "configurations": configurations[p],
                                        "partial_conditions": summarize(rows_by_person[p])} for p in partial},
        "participants_without_responses": absent,
        "all_planned_sessions_complete": len(completed) == 20,
        "interpretation": [
            "Descriptive classroom follow-up only. No significance test or population-level efficacy claim is made.",
            "Primary pooled summaries and within-person differences require all 12 responses from classroom_v2 at fixed 3x playback.",
            "Complete legacy or mixed-configuration participants are retained descriptively and excluded from the primary comparison.",
            "Records lacking both interface_version and playback_rate are labeled classroom_v1 at 1x; no saved response is rewritten.",
            "Configuration-specific summaries may include incomplete sessions and are descriptive only. Timing is never pooled across configurations or compared across versions.",
            "Incomplete sessions are listed separately. No responses are invented or imputed.",
            "The original joint author session is excluded entirely.",
            "The fixed stimulus set deliberately includes six correct and six incorrect model predictions.",
            "Each participant sees different clips across conditions; interpretation must consider counterbalance role and stimulus difficulty.",
            "Timing includes viewing and replay and does not by itself prove an explanation benefit.",
        ],
    }
    return result


def readable(result):
    lines = ["COMP 5630 classroom follow-up descriptive results", "",
             f"Complete participants: {result['completed_people']}/20",
             f"Completed role counts: {result['completed_role_counts']}",
             f"Primary eligible participants ({result['primary_configuration']} only): {result['primary_completed_people']}",
             f"Primary role counts: {result['primary_role_counts']}",
             f"Mixed-configuration participants: {', '.join(result['mixed_configuration_participants']) or 'None'}",
             f"Legacy rows missing interface metadata: {result['legacy_records_missing_version_fields']}",
             f"Saved record configurations: {result['record_configuration_counts']}",
             f"Partial participants: {len(result['incomplete_participants'])}",
             f"No saved responses: {len(result['participants_without_responses'])}", "",
             "PRIMARY POOLED HOMOGENEOUS V2 3X COMPLETE PARTICIPANTS ONLY"]
    def fraction(value):
        return f"{value['correct']}/{value['n']}" if value["n"] else "No observations"
    for condition, summary in result["primary_pooled"].items():
        timing = f"{summary['median_seconds']:.2f} s" if summary["median_seconds"] is not None else "No observations"
        lines.extend([f"{condition}: {summary['n']} trials",
                      f"  Correction: {fraction(summary['correction'])}",
                      f"  Error detection: {fraction(summary['error_detection'])}",
                      f"  Correct acceptance: {fraction(summary['correct_acceptance'])}",
                      f"  Final accuracy: {fraction(summary['final_accuracy'])}",
                      f"  Diagnostic median response time: {timing}"])
    lines += ["", "WITHIN-PERSON DIFFERENCES", result["within_person_difference_direction"]]
    if not result["within_person_differences"]:
        lines.append("No complete participant pairs available.")
    for participant, values in result["within_person_differences"].items():
        lines.append(participant + ": " + "; ".join(f"{k}={v:.4f}" for k, v in values.items()))
    lines += ["", "CONFIGURATION SPECIFIC DESCRIPTIVE COUNTS INCLUDING PARTIAL SESSIONS"]
    for config, value in result["descriptive_by_configuration_all_saved_rows"].items():
        lines.append(f"{config}: participants {', '.join(value['participants'])}")
        for condition, summary in value["conditions"].items():
            lines.append(f"  {condition}: {summary['n']} trials; final accuracy {fraction(summary['final_accuracy'])}; correction {fraction(summary['correction'])}")
    lines.append("Complete participants excluded from primary: " + (", ".join(result["complete_participants_excluded_from_primary"]) or "None"))
    lines += ["", "INCOMPLETE SESSIONS"]
    for participant, value in result["incomplete_participants"].items():
        lines.append(f"{participant}: {value['saved_trials']}/12 saved; excluded from pooled primary summaries")
    if not result["incomplete_participants"]:
        lines.append("None")
    lines += ["No responses: " + (", ".join(result["participants_without_responses"]) or "None"),
              "", "INTERPRETATION"] + result["interpretation"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    try:
        result = analyze(args.study_dir.resolve())
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(f"Validation failed; no analysis output written: {error}", file=sys.stderr)
        return 1
    output = args.study_dir.resolve() / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    (output / "followup_results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "followup_results.txt").write_text(readable(result), encoding="utf-8")
    print(readable(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
