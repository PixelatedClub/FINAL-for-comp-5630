# COMP 5630: Explainable Video Activity Recognition

Source code for a frozen CLIP video-recognition experiment and the Windows participant-study tool used to compare a label-only interface with a score explanation.

This is a **code-only repository**. It includes inference, prompt definitions, dataset selection, clip extraction, trial preparation, participant assignment, the study application, analysis, graph generation, and reproduction instructions. It contains no collected responses, videos, model weights, prediction files, measured results, logs, or research reports. Inputs and outputs are created locally and excluded by `.gitignore`.

## Repository layout

| File | Purpose |
| --- | --- |
| `experiment/run_experiment.py` | Dataset download and selection, clip extraction, CLIP inference, scoring, and recognition metrics |
| `experiment/prepare_trials.py` | Selects and freezes balanced human-study trials from actual model predictions |
| `experiment/requirements.txt` | Original experiment dependency pins |
| `classroom_app.py` | Classroom GUI, playback, local saving, and session validation |
| `original/participant_app.py` | Original GUI module used by the classroom wrapper |
| `analyze_followup.py` | Validation and descriptive analysis of participant responses |
| `tools/configure_study.py` | Creates local participant assignments from an experiment or imports an existing local study kit |
| `tools/plot_results.py` | Draws graphs from locally generated prediction and analysis files |
| `requirements.txt` | Participant application dependencies |
| `requirements-graphs.txt` | Graph-generation dependency |
| `tests/` | Tests of the setup and graph helpers using artificial unit-test fixtures |

The original inference, trial-selection, GUI, and response-analysis scripts are preserved unchanged. The configuration helper, plotting helper, tests, and portable launchers were added to package the source for reuse.

## 1. Install

Use Windows and Python 3.13 with Tkinter for the full workflow. The GUI uses a Windows file lock to prevent simultaneous study sessions. Model inference uses the CPU; no GPU is required. Dependency pins record the original environment, and availability depends on your Python version and package index.

From the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r experiment\requirements.txt -r requirements-graphs.txt
```

For the participant application alone, install `requirements.txt` instead. Tkinter is supplied by the standard Windows Python installer.

## 2. Run CLIP inference and extract clips

```powershell
.\.venv\Scripts\python.exe experiment\run_experiment.py
```

This command downloads data and pretrained weights from Hugging Face, then performs inference. Downloads require an internet connection and local disk space; they are not part of the repository. Upstream availability and dataset terms still apply.

The implemented method:

- Uses [Breakfast Actions](https://huggingface.co/datasets/CVML-TueAI/Breakfast-Actions), revision `bb37af4aba4b599e221c5af291b1fc1f293fc774`.
- Restricts selection to subjects P03 through P08, camera `cam01`, and cereals, milk, and tea recordings.
- Maps `take_cup` and `take_bowl` to `take`, `pour_*` to `pour`, and `stir_*` to `stir`.
- Selects at most the first two eligible annotated segments per subject and class in sorted recording and temporal order, requiring at least 16 annotation-frame intervals.
- Loads frozen [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32), revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`.
- Samples four interior frames between 10% and 90% of each segment, normalizes image and text embeddings, and averages cosine similarity over frames and prompts.
- Compares one short prompt per action with three rich descriptions per action; there is no training or fine-tuning.

The `SHORT` and `RICH` constants at the top of `experiment/run_experiment.py` are the complete prompt definitions. Both are used in the same inference run. The rich condition changes wording and ensemble size together.

Generated files under `experiment/` include `selection.json`, `predictions.json`, `metrics.json`, `environment.json`, source videos in `raw/`, extracted segments in `clips/`, and pretrained files in `model/`. Predictions include frame indices, individual prompt scores, and clip checksums. The runner writes into its own directory; use a fresh checkout or back up prior local outputs before rerunning it.

This evaluates annotated, presegmented clips rather than temporal action localization or the full Breakfast benchmark. The encoder processes individual frames and averages their scores; it does not learn temporal order.

## 3. Prepare trials and participant assignments

```powershell
.\.venv\Scripts\python.exe experiment\prepare_trials.py
.\.venv\Scripts\python.exe tools\configure_study.py --from-experiment experiment
```

Trial preparation uses actual rich-prompt predictions from the evaluation set. It selects six correct and six incorrect cases when available, using seed `5630`, and freezes `experiment/trial_manifest.json`. It refuses to overwrite an existing trial manifest. If a new run does not provide enough correct or incorrect cases for the fixed 12-trial design, classroom configuration fails instead of inventing predictions.

The configuration helper creates 20 participant IDs and two complementary schedules, with ten IDs assigned to each schedule. Each participant receives six label-only and six explanation trials, including three correct and three incorrect model predictions per condition. The schedule reverses each clip's condition. Assignment uses seed `56302026`; presentation orders use a separate stored seed for each participant. These are planned assignments, not participant responses.

The helper verifies clip and manifest hashes and prepares these ignored local inputs:

```text
followup_manifest.json
original/trial_manifest.json
clips/<clip-id>.avi
```

If you already have the classroom-study kit, use this alternative instead:

```powershell
.\.venv\Scripts\python.exe tools\configure_study.py --from-study "C:\path\to\COMP5630_Classroom_Study"
```

Only required manifests and clips are imported. Responses, session events, and analysis outputs are never imported. Existing collection files and runtime inputs are protected against overwriting.

## 4. Run the participant application

```powershell
.\.venv\Scripts\python.exe classroom_app.py
```

Alternatively, double-click `start.cmd`. The GUI requires the setup above and uses the local `.venv`.

Use one participant at a time. The app shows a clip and its fixed model prediction, then asks whether the prediction is correct and which action occurred. Explanation trials also show candidate scores and their constituent prompt means. These are similarities and candidate descriptions, not calibrated probabilities or verified object detections.

This version uses fixed **3x playback**, with replay available. It saves answers locally after submission, resumes incomplete sessions, and prevents completed IDs from restarting. Participants receive task instructions and a statement that participation is voluntary and they may stop. Assign each person one ID; keep that ID when resuming. Keep ground-truth manifests and answer feedback away from participants during collection.

The app checks saved participant IDs, clip order, condition assignments, and manifest hashes before resuming. Responses go to `responses/`; session events go to `session_events.jsonl`. Do not edit or regenerate the manifests after collection begins. The GUI presents existing predictions; it does not perform inference or generate participant answers.

## 5. Analyze collected responses

```powershell
.\.venv\Scripts\python.exe analyze_followup.py
```

Alternatively, use `analyze.cmd`. The analyzer validates records and writes `analysis/followup_results.json` and a readable text summary. It computes final-label accuracy, correction of model errors, error detection, acceptance of correct predictions, participant differences, and configuration-specific summaries from available responses.

Missing responses stay missing. Incomplete sessions are listed separately. The original analyzer uses complete sessions from the updated interface for its primary group and reports other configurations separately; it does not automatically reproduce later report-specific pooling. Timing is diagnostic. The deliberately balanced correct/incorrect trial set is not an estimate of the model's natural accuracy. Participant decisions and repeated clips are correlated, so pooled trial counts are descriptive.

## 6. Generate graphs from local outputs

```powershell
.\.venv\Scripts\python.exe tools\plot_results.py --predictions experiment\predictions.json --output-dir graphs
.\.venv\Scripts\python.exe tools\plot_results.py --human-results analysis\followup_results.json --output-dir graphs
```

The plotting helper calculates charts from the supplied files. It does not embed the original experiment's measurements or fill in missing results. Generated graphs stay local and are excluded from version control.

## Verify the helpers

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests use temporary artificial fixtures to check validation and graph calculations. They are not participant responses or experimental results.

## Data boundaries

Keep videos, manifests, predictions, responses, weights, reports, graphs, and logs local. `.gitignore` excludes these artifacts; do not use `git add -f` to override those exclusions. Reproducing model outputs requires running inference; reproducing a human evaluation requires a new collection of real participant responses. No historical study results are included here.
