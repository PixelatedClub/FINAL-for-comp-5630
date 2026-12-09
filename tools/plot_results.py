"""New packaging utility: draw descriptive graphs from locally generated results.

No results are bundled or hardcoded. Output is vector PDF and SVG.
Examples:
  python tools/plot_results.py --predictions experiment/predictions.json
  python tools/plot_results.py --human-results analysis/followup_results.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

LABELS = ("pour", "stir", "take")
CONDITIONS = ("label_only", "explanation")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def model_counts(records):
    """Calculate correct/total pairs from prediction records, not saved rates."""
    require(isinstance(records, list) and records, "Predictions must be a nonempty list.")
    seen = set()
    for row in records:
        require(isinstance(row, dict), "Every prediction must be an object.")
        case_id = row.get("id")
        require(isinstance(case_id, str) and case_id and case_id not in seen,
                "Prediction IDs must be nonempty and unique.")
        seen.add(case_id)
        for field in ("truth", "baseline_prediction", "prediction"):
            require(row.get(field) in LABELS, f"Unknown or missing {field} for {case_id}.")
    totals = Counter(row["truth"] for row in records)
    results = {}
    for name, field in (("Short", "baseline_prediction"), ("Rich", "prediction")):
        results[name] = {
            "overall": (sum(row[field] == row["truth"] for row in records), len(records)),
            "recall": [(sum(row["truth"] == label and row[field] == label for row in records), totals[label])
                       for label in LABELS],
        }
    majority = max(LABELS, key=lambda label: totals[label])
    return {"methods": results, "majority_label": majority,
            "majority": (totals[majority], len(records))}


def metric_pair(metric, name):
    require(isinstance(metric, dict), f"Missing metric object: {name}.")
    correct, total = metric.get("correct"), metric.get("n")
    require(type(correct) is int and type(total) is int and 0 <= correct <= total,
            f"Invalid numerator or denominator: {name}.")
    require("rate" in metric, f"Missing rate: {name}.")
    rate = metric["rate"]
    if total == 0:
        require(rate is None, f"An empty metric must have a null rate: {name}.")
    else:
        require(type(rate) in (int, float) and math.isfinite(rate)
                and math.isclose(rate, correct / total, rel_tol=1e-9, abs_tol=1e-12),
                f"Rate disagrees with numerator/denominator: {name}.")
    return correct, total


def human_counts(result):
    """Read only the original analyzer's homogeneous primary summaries."""
    require(isinstance(result, dict) and result.get("schema_version") == 1,
            "Expected schema_version 1 from analyze_followup.py.")
    people = result.get("primary_completed_people")
    require(type(people) is int and people >= 0, "Invalid primary participant count.")
    configuration = result.get("primary_configuration")
    require(isinstance(configuration, str) and configuration, "Missing primary configuration.")
    pooled = result.get("primary_pooled")
    require(isinstance(pooled, dict), "Missing primary_pooled summaries.")
    series = []
    for condition in CONDITIONS:
        group = pooled.get(condition)
        require(isinstance(group, dict), f"Missing condition: {condition}.")
        accuracy = metric_pair(group.get("final_accuracy"), condition + "/final_accuracy")
        correction = metric_pair(group.get("correction"), condition + "/correction")
        require(type(group.get("n")) is int and group["n"] == accuracy[1] == 6 * people,
                f"Final-accuracy denominator does not match complete participants: {condition}.")
        require(correction[1] == 3 * people,
                f"Correction denominator does not match complete participants: {condition}.")
        series.append(("Label only" if condition == "label_only" else "Explanation", [accuracy, correction]))
    return {"people": people, "configuration": configuration, "series": series}


def draw_chart(title, categories, series, notes):
    """Draw exact count labels and a zero-based percentage axis."""
    from reportlab.graphics.shapes import Drawing, Line, Rect, String
    from reportlab.lib import colors

    width, height = 640, 370
    left, bottom, plot_width, plot_height = 62, 94, 550, 190
    drawing = Drawing(width, height)
    drawing.add(String(left, 343, title, fontName="Helvetica-Bold", fontSize=14))
    drawing.add(String(left, 320, "Percent (%)", fontName="Helvetica", fontSize=10))
    palette = [colors.HexColor("#9CA3AF"), colors.HexColor("#24476B"), colors.HexColor("#657D46")]
    legend_x = 320
    for index, (name, _) in enumerate(series):
        drawing.add(Rect(legend_x, 313, 10, 10, fillColor=palette[index], strokeColor=None))
        drawing.add(String(legend_x + 15, 314, name, fontName="Helvetica", fontSize=10))
        legend_x += 135
    for percentage in range(0, 101, 20):
        y = bottom + plot_height * percentage / 100
        drawing.add(Line(left, y, left + plot_width, y, strokeColor=colors.HexColor("#E0E0E0"), strokeWidth=0.5))
        drawing.add(String(left - 9, y - 3, str(percentage), textAnchor="end", fontName="Helvetica", fontSize=9))
    drawing.add(Line(left, bottom, left, bottom + plot_height, strokeColor=colors.black, strokeWidth=0.7))
    drawing.add(Line(left, bottom, left + plot_width, bottom, strokeColor=colors.black, strokeWidth=0.7))
    group_width = plot_width / len(categories)
    gap = 8
    bar_width = min(44, (group_width - 48 - gap * (len(series) - 1)) / len(series))
    for category_index, category in enumerate(categories):
        center = left + group_width * (category_index + 0.5)
        group_start = center - (bar_width * len(series) + gap * (len(series) - 1)) / 2
        drawing.add(String(center, bottom - 21, category, textAnchor="middle", fontName="Helvetica", fontSize=10))
        for series_index, (_, values) in enumerate(series):
            count, denominator = values[category_index]
            x = group_start + series_index * (bar_width + gap)
            if denominator == 0:
                drawing.add(String(x + bar_width / 2, bottom + 7, "N/A", textAnchor="middle", fontName="Helvetica", fontSize=9))
                continue
            bar_height = plot_height * count / denominator
            if bar_height:
                drawing.add(Rect(x, bottom, bar_width, bar_height, fillColor=palette[series_index],
                                 strokeColor=colors.HexColor("#333333"), strokeWidth=0.5))
            drawing.add(String(x + bar_width / 2, bottom + bar_height + 6,
                               f"{count}/{denominator}", textAnchor="middle", fontName="Helvetica", fontSize=9))
    for index, line in enumerate(notes):
        drawing.add(String(left, 43 - index * 13, line, fontName="Helvetica", fontSize=9))
    return drawing


def generate(predictions=None, human_results=None, output_dir=Path("graphs")):
    """Validate all supplied inputs before writing any figures."""
    require(predictions is not None or human_results is not None, "Provide at least one results file.")
    models = model_counts(json.loads(Path(predictions).read_text(encoding="utf-8-sig"))) if predictions else None
    humans = human_counts(json.loads(Path(human_results).read_text(encoding="utf-8-sig"))) if human_results else None
    jobs, messages = [], []
    if models:
        methods = models["methods"]
        jobs.append(("model_per_class_recall", "Model recall by annotated action", [x.title() for x in LABELS],
                     [(name, value["recall"]) for name, value in methods.items()],
                     ["Labels above bars are correct / total annotated clips in each class.",
                      "N/A means no clips for that class; it is not a zero recall measurement."]))
        jobs.append(("model_accuracy", "Model accuracy on the supplied clips", ["Short", "Rich", "Majority reference"],
                     [("Accuracy", [methods["Short"]["overall"], methods["Rich"]["overall"], models["majority"]])],
                     ["Labels above bars are correct / total clips. No independent test set is implied.",
                      f"Majority reference always predicts '{models['majority_label']}'; it is an arithmetic comparison."]))
    if humans:
        if humans["people"] == 0:
            messages.append("Human graph skipped: no complete participants in the primary configuration.")
        else:
            jobs.append(("human_primary_results", "Participant decisions: primary descriptive summary",
                         ["Final-label accuracy", "Correction of model errors"], humans["series"],
                         [f"Primary participants: {humans['people']} | Configuration: {humans['configuration']}",
                          "Labels are correct / opportunities. Repeated decisions are not independent participants.",
                          "Only the analyzer's primary group is plotted; no significance or causal claim is made."]))
    paths = []
    if jobs:
        from reportlab.graphics import renderPDF, renderSVG
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for stem, title, categories, series, notes in jobs:
            drawing = draw_chart(title, categories, series, notes)
            for suffix, render in (("pdf", renderPDF), ("svg", renderSVG)):
                path = output_dir / f"{stem}.{suffix}"
                render.drawToFile(drawing, str(path))
                paths.append(path)
    return paths, messages


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, help="Prediction records from experiment/run_experiment.py")
    parser.add_argument("--human-results", type=Path, help="followup_results.json from analyze_followup.py")
    parser.add_argument("--output-dir", type=Path, default=Path("graphs"))
    args = parser.parse_args(argv)
    if args.predictions is None and args.human_results is None:
        parser.error("provide --predictions and/or --human-results")
    try:
        paths, messages = generate(args.predictions, args.human_results, args.output_dir)
    except (ValueError, KeyError, TypeError, OSError, ImportError) as error:
        print(f"Graph generation failed: {error}", file=sys.stderr)
        return 1
    for message in messages:
        print(message)
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
