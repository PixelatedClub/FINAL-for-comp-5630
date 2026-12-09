"""New classroom wrapper; original/participant_app.py is preserved byte for byte.

No inference or answer generation. Uses the archived predictions and 12 frozen clips.
"""
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone
import tkinter as tk
from tkinter import ttk, messagebox

INTERFACE_VERSION = "classroom_v2"
PLAYBACK_RATE = 3.0

BASE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("preserved_participant_app", BASE / "original" / "participant_app.py")
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
original.B = BASE


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_manifest(base=BASE, verify_clips=True):
    base = Path(base)
    path = base / "followup_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    original_path = base / "original" / "trial_manifest.json"
    archived = json.loads(original_path.read_text(encoding="utf-8"))
    if digest(original_path) != manifest["original_manifest_sha256"]:
        raise ValueError("Original manifest hash mismatch. Do not continue.")
    for field in ("trials", "labels", "prompts"):
        if manifest[field] != archived[field]:
            raise ValueError(f"Archived {field} changed. Do not continue.")
    people = manifest["participants"]
    if sorted(people) != [f"P{i:02d}" for i in range(1, 21)]:
        raise ValueError("Expected exactly P01-P20.")
    if sorted(p["role"] for p in people.values()) != ["A"] * 10 + ["B"] * 10:
        raise ValueError("Expected ten participants per counterbalance role.")
    n = len(manifest["trials"])
    if n != 12 or len({t["case"]["id"] for t in manifest["trials"]}) != n:
        raise ValueError("Expected 12 distinct archived clips.")
    for pid, person in people.items():
        if sorted(person["order"]) != list(range(n)):
            raise ValueError(f"Invalid order for {pid}.")
        assigned = [t["condition_" + person["role"]] for t in manifest["trials"]]
        if assigned.count("explanation") != 6 or assigned.count("label_only") != 6:
            raise ValueError(f"Invalid condition allocation for {pid}.")
    if verify_clips:
        for trial in manifest["trials"]:
            case = trial["case"]
            if digest(base / "clips" / (case["id"] + ".avi")) != case["clip_sha256"]:
                raise ValueError(f"Clip hash mismatch: {case['id']}")
    return manifest, digest(path)


def read_responses(base, manifest, manifest_hash, pid):
    path = Path(base) / "responses" / f"{pid}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []
    person = manifest["participants"][pid]
    expected = [manifest["trials"][i] for i in person["order"]]
    if len(rows) > len(expected):
        raise ValueError(f"Too many responses for {pid}.")
    for row, trial in zip(rows, expected):
        if (row["participant"] != pid or row["manifest_sha256"] != manifest_hash
                or row["case_id"] != trial["case"]["id"]
                or row["condition"] != trial["condition_" + person["role"]]):
            raise ValueError(f"Saved response/order mismatch for {pid}; preserve files and investigate.")
        if row["judgment"] not in ("correct", "incorrect", "uncertain") or row["final_label"] not in (*manifest["labels"], "cannot tell"):
            raise ValueError(f"Invalid saved answer for {pid}.")
        if not isinstance(row["seconds"], (int, float)) or not math.isfinite(row["seconds"]) or row["seconds"] <= 0:
            raise ValueError(f"Invalid saved time for {pid}.")
    return rows


class ClassroomStudy(original.Study):
    def __init__(self, root, base=BASE):
        self.base = Path(base)
        original.B = self.base
        self.followup, self.manifest_hash = load_manifest(self.base)
        self.m = copy.deepcopy(self.followup)
        self.m["orders"] = {pid: p["order"] for pid, p in self.followup["participants"].items()}
        for trial in self.m["trials"]:
            for pid, person in self.followup["participants"].items():
                trial["condition_" + pid] = trial["condition_" + person["role"]]
        self.root = root
        root.title("COMP 5630 - Classroom activity study")
        root.geometry("1160x820")
        root.minsize(950, 720)
        self.cap = None
        self.after_id = None
        self.started = None
        self.p = None
        self.queue = []
        self.active = False
        self.frame = ttk.Frame(root, padding=20)
        self.frame.pack(fill="both", expand=True)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.home()

    def event(self, action):
        row = {"participant": self.p, "event": action,
               "utc": datetime.now(timezone.utc).isoformat(), "manifest_sha256": self.manifest_hash}
        with (self.base / "session_events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def home(self):
        self.clear()
        self.active = False
        self.started = None
        ttk.Label(self.frame, text="Activity interpretation study", font=("Segoe UI", 23, "bold")).pack(anchor="w", pady=10)
        instructions = """Watch 12 short kitchen-action clips and review a system prediction.
The system can be right or wrong. Some trials also show its score explanation.

For each clip, decide whether the prediction is correct and choose the action:
POUR: transfer contents from one container into another.
STIR: mix contents of a cup or bowl using a utensil.
TAKE: pick up a cup or bowl.
Choose CANNOT TELL when the clip is unclear.

Work independently. Do not discuss answers or open the experiment files.
Videos play at the same fixed 3x speed for everyone. You may replay after playback.
Complete each trial without interruptions; time is recorded.
No answer feedback is given. Participation is voluntary; you may stop at any time.
Answers remain on this computer. Do not take the study more than once.

Use only the participant ID assigned by the facilitator.
An interrupted participant resumes saved progress under the SAME ID."""
        ttk.Label(self.frame, text=instructions, font=("Segoe UI", 12), justify="left").pack(anchor="w", pady=10)
        counts = {pid: len(read_responses(self.base, self.followup, self.manifest_hash, pid)) for pid in self.followup["participants"]}
        available = [pid for pid, count in counts.items() if count < 12]
        completed = sum(count == 12 for count in counts.values())
        ttk.Label(self.frame, text=f"Completed sessions: {completed} of 20. Completed IDs cannot restart.", font=("Segoe UI", 11)).pack(anchor="w", pady=8)
        if not available:
            ttk.Label(self.frame, text="All sessions are saved. Please return control to the facilitator.", font=("Segoe UI", 15, "bold")).pack(anchor="w", pady=15)
            return
        self.person = tk.StringVar(value=available[0])
        ttk.Combobox(self.frame, textvariable=self.person, values=available, state="readonly", width=12).pack(anchor="w", pady=6)
        self.confirm = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.frame, text="This is my assigned ID. I have not completed the study under another ID.", variable=self.confirm).pack(anchor="w", pady=8)
        ttk.Button(self.frame, text="Start / resume my independent session", command=self.begin).pack(anchor="w", pady=10)

    def begin(self):
        if not self.confirm.get():
            messagebox.showinfo("Assigned ID", "Confirm your assigned ID before starting.")
            return
        self.p = self.person.get()
        if self.p not in self.followup["participants"]:
            raise ValueError("Unknown participant ID.")
        previous = read_responses(self.base, self.followup, self.manifest_hash, self.p)
        if len(previous) == 12:
            messagebox.showinfo("Already completed", "This ID already completed the study. Do not repeat it.")
            self.home()
            return
        (self.base / "responses").mkdir(exist_ok=True)
        self.file = self.base / "responses" / f"{self.p}.jsonl"
        self.done = {r["case_id"] for r in previous}
        self.queue = self.m["orders"][self.p][len(previous):]
        self.active = True
        self.event("resume" if previous else "start")
        self.next_trial()

    def next_trial(self):
        if self.queue:
            super().next_trial()
            scrollbar = ttk.Scrollbar(self.details.master, orient="vertical", command=self.details.yview)
            scrollbar.pack(side="right", fill="y")
            self.details.configure(yscrollcommand=scrollbar.set, height=13, font=("Segoe UI", 10))
            self.progress = ttk.Progressbar(self.frame, mode="determinate", maximum=self.case["duration"])
            self.progress.pack(after=self.status, fill="x", pady=(3, 0))
            for widget in self.frame.winfo_children():
                if isinstance(widget, ttk.Button) and widget.cget("text") == "Replay clip":
                    self.replay_button = widget
                    widget.configure(text="Replay at 3x", state="disabled")
                if isinstance(widget, ttk.Label) and str(widget.cget("text")).startswith("Participant "):
                    widget.configure(text=str(widget.cget("text")) + "  |  3x video", font=("Segoe UI", 14, "bold"))
            self.submit.configure(text="Finish session" if len(self.queue) == 1 else "Next clip")
            self.judgment.trace_add("write", self.update_submit_state)
            self.final.trace_add("write", self.update_submit_state)
            self.status.configure(text="Preparing clip at 3x speed...")
            return
        self.clear()
        self.active = False
        self.started = None
        self.event("complete")
        ttk.Label(self.frame, text="Session saved. Thank you.", font=("Segoe UI", 24, "bold")).pack(anchor="w", pady=20)
        ttk.Label(self.frame, text="Please return the computer to the facilitator.\nDo not discuss clips or answers with students who have not finished.", font=("Segoe UI", 14)).pack(anchor="w", pady=15)
        ttk.Button(self.frame, text="Facilitator: prepare the next participant", command=self.home).pack(anchor="w", pady=15)

    def clear(self):
        super().clear()
        self._photos = []
        self._prepared = False
        self._loading = False
        self._play_started = None
        self._last_displayed = -1
        self._last_status = 0.0
        self.first_playback_seconds = None
        self.frames_rendered_first_playback = 0

    def update_submit_state(self, *args):
        enabled = self.watched and bool(self.judgment.get()) and bool(self.final.get())
        self.submit.configure(state="normal" if enabled else "disabled")

    def _prepare_playback(self):
        self.after_id = None
        preparation_started = time.perf_counter()
        self.status.configure(text="Preparing clip at 3x speed...")
        self.root.update_idletasks()
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            thumbnail = original.Image.fromarray(original.cv2.cvtColor(frame, original.cv2.COLOR_BGR2RGB))
            thumbnail.thumbnail((480, 360))
            self._photos.append(original.ImageTk.PhotoImage(thumbnail))
        self.cap.release()
        self.cap = None
        if not self._photos:
            raise RuntimeError("No video frames could be decoded; no response saved.")
        self.preload_seconds = time.perf_counter() - preparation_started
        self.nominal_clip_seconds = len(self._photos) / self.case["fps"]
        self.progress.configure(maximum=self.nominal_clip_seconds)
        self._prepared = True
        self._loading = False
        self._start_playback()

    def _start_playback(self):
        if self.after_id:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        self._last_displayed = -1
        self._last_status = 0.0
        self._play_started = time.perf_counter()
        self.tick()

    def tick(self):
        # Original rendering calls this once; prepare before starting the timed clip.
        if not self._prepared:
            if not self._loading:
                self._loading = True
                self.after_id = self.root.after_idle(self._prepare_playback)
            return
        self.after_id = None
        now = time.perf_counter()
        elapsed = now - self._play_started
        frame_interval = 1.0 / (self.case["fps"] * PLAYBACK_RATE)
        duration = self.nominal_clip_seconds / PLAYBACK_RATE
        frame_index = min(len(self._photos) - 1, int(elapsed / frame_interval))
        if frame_index != self._last_displayed:
            self.photo = self._photos[frame_index]
            self.video.configure(image=self.photo)
            self._last_displayed = frame_index
            self.frame_count += 1
            if not self.watched:
                self.frames_rendered_first_playback += 1
            if self.started is None:
                self.started = now
        if elapsed >= duration:
            if not self.watched:
                self.first_playback_seconds = elapsed
            self.watched = True
            self.progress["value"] = self.nominal_clip_seconds
            self.replay_button.configure(state="normal")
            self.update_submit_state()
            self.status.configure(text="Clip finished. Select both answers, then Next. Replay is optional.")
            return
        if elapsed - self._last_status >= 0.10 or self._last_status == 0:
            video_seconds = min(self.nominal_clip_seconds, elapsed * PLAYBACK_RATE)
            self.progress["value"] = video_seconds
            self.status.configure(text=f"3x playback: {video_seconds:.1f} / {self.nominal_clip_seconds:.1f} video seconds")
            self._last_status = elapsed
        # Absolute frame deadlines avoid adding decode/UI time to every interval.
        deadline = self._play_started + (frame_index + 1) * frame_interval
        delay_ms = max(1, round((deadline - time.perf_counter()) * 1000))
        self.after_id = self.root.after(delay_ms, self.tick)

    def replay(self):
        if not self._prepared or not self.watched:
            return
        self.replays += 1
        self._start_playback()

    def save(self):
        if not self.judgment.get() or not self.final.get():
            messagebox.showinfo("Two answers needed", "Choose a judgment and a final action before continuing.")
            return
        if not self.watched or not self.active or self.case["id"] in self.done:
            return
        self.submit.configure(state="disabled")
        person = self.followup["participants"][self.p]
        answer = dict(participant=self.p, case_id=self.case["id"], condition=self.condition,
                      judgment=self.judgment.get(), final_label=self.final.get(),
                      seconds=time.perf_counter() - self.started, replays=self.replays,
                      utc=datetime.now(timezone.utc).isoformat(), manifest_sha256=self.manifest_hash,
                      original_manifest_sha256=self.followup["original_manifest_sha256"],
                      counterbalance_role=person["role"], order_seed=person["order_seed"],
                      trial_position=len(self.done) + 1,
                      interface_version=INTERFACE_VERSION, playback_rate=PLAYBACK_RATE,
                      first_playback_seconds=self.first_playback_seconds,
                      nominal_clip_seconds=self.nominal_clip_seconds,
                      frames_total=len(self._photos),
                      frames_rendered_first_playback=self.frames_rendered_first_playback,
                      preload_seconds=self.preload_seconds)
        with self.file.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(answer) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.done.add(self.case["id"])
        self.queue.pop(0)
        self.next_trial()

    def close(self):
        if self.active:
            if not messagebox.askyesno("Stop session?", "Saved answers are kept. The current unsaved trial will restart when this same ID resumes. Stop now?"):
                return
            self.event("interrupted")
        self.clear()
        self.root.destroy()


def main():
    # Windows advisory lock prevents two instances from writing the same IDs.
    import msvcrt
    lock_file = (BASE / ".session.lock").open("a+b")
    lock_file.seek(0, os.SEEK_END)
    if lock_file.tell() == 0:
        lock_file.write(b"1")
        lock_file.flush()
    lock_file.seek(0)
    try:
        msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        lock_file.close()
        raise SystemExit("The study is already open. Use the existing window.")
    try:
        root = tk.Tk()
        root.withdraw()
        app = ClassroomStudy(root)
        root.deiconify()
        root.mainloop()
    finally:
        lock_file.close()


if __name__ == "__main__":
    main()
