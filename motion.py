"""Piano note events, landmark tracks, and onset-window motion features.

Input CSV files use the columns declared below. Timestamps are seconds on the
same clock for both files. Landmark IDs are MediaPipe's zero-based indices.
Use blank coordinates for unavailable landmarks, including every missing frame
timestamp. A numeric key position uses units of white-key width measured from
the A0 key center. Blank key positions are derived from the corresponding MIDI
pitch. The two split columns store the recording and performer protocols.
"""

from __future__ import annotations

import csv
import gzip
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np


NOTE_COLUMNS = (
    "dataset", "recording_id", "performer_id", "split", "performer_split",
    "event_id", "onset_s", "offset_s", "midi_pitch", "key_position", "hand",
    "finger", "reference_fingers", "data_origin",
)
LANDMARK_COLUMNS = (
    "dataset", "recording_id", "hand", "timestamp_s", "landmark_id", "x", "y", "z",
)
SPLITS = {"train", "validation", "test"}
HANDS = ("left", "right")
FINGERS = set(range(1, 6))
TIP_IDS = np.array([4, 8, 12, 16, 20])
PALM_IDS = np.array([0, 5, 9, 13, 17])
TIP_PAIRS = np.array(list(combinations(TIP_IDS, 2)))
CHAINS = tuple((0, *(range(start, start + 4))) for start in (1, 5, 9, 13, 17))
ANGLE_TRIPLES = np.array([chain[i:i + 3] for chain in CHAINS for i in range(3)])
WHITE_PITCH_CLASSES = {0, 2, 4, 5, 7, 9, 11}
WHITE_KEYS = [pitch for pitch in range(21, 109) if pitch % 12 in WHITE_PITCH_CLASSES]
KEY_POSITIONS = np.interp(range(21, 109), WHITE_KEYS, range(len(WHITE_KEYS)))


@dataclass(frozen=True)
class NoteEvent:
    dataset: str
    recording_id: str
    performer_id: str
    split: str
    performer_split: str
    event_id: str
    onset_s: float
    offset_s: float
    midi_pitch: int | None
    key_position: float
    hand: str
    finger: int | None
    reference_fingers: tuple[int, ...]
    data_origin: str


@dataclass(frozen=True)
class MotionData:
    events: tuple[NoteEvent, ...]
    features: dict[str, np.ndarray]
    exclusions: tuple[tuple[str, str], ...]


def keyboard_position(pitch: int) -> float:
    """Map a standard 88-key piano MIDI pitch to its nominal horizontal center."""
    if not 21 <= pitch <= 108:
        raise ValueError(f"MIDI pitch {pitch} is outside the standard piano range")
    return float(KEY_POSITIONS[pitch - 21])


def _require_columns(reader: csv.DictReader, columns: tuple[str, ...], filename: Path) -> None:
    absent = set(columns) - set(reader.fieldnames or ())
    if absent:
        raise ValueError(f"{filename.name} is missing columns: {', '.join(sorted(absent))}")


def _load_notes(filename: Path) -> list[NoteEvent]:
    notes = []
    event_ids = set()
    recording_assignments = {}
    performer_assignments = {}
    origins = {}
    with filename.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        _require_columns(reader, NOTE_COLUMNS, filename)
        for line, row in enumerate(reader, 2):
            try:
                pitch = int(row["midi_pitch"]) if row["midi_pitch"] else None
                if pitch is not None and not 21 <= pitch <= 108:
                    raise ValueError("MIDI pitch is outside the standard piano range")
                key = float(row["key_position"]) if row["key_position"] else (
                    keyboard_position(pitch) if pitch is not None else np.nan
                )
                finger = int(row["finger"]) if row["finger"] else None
                references = tuple(sorted({int(value) for value in row["reference_fingers"].split("|") if value}))
                event = NoteEvent(
                    row["dataset"], row["recording_id"], row["performer_id"], row["split"],
                    row["performer_split"], row["event_id"],
                    float(row["onset_s"] or "nan"), float(row["offset_s"] or "nan"),
                    pitch, key, row["hand"].lower(), finger, references, row["data_origin"],
                )
                if not all((event.dataset, event.recording_id, event.performer_id, event.event_id)):
                    raise ValueError("dataset, recording ID, performer ID, and event ID are required")
                if event.event_id in event_ids:
                    raise ValueError(f"duplicate event ID {event.event_id}")
                if event.split not in SPLITS or event.performer_split not in SPLITS | {""}:
                    raise ValueError("split must be train, validation or test")
                if event.hand not in HANDS or (finger is not None and finger not in FINGERS):
                    raise ValueError("hand must be left or right, and finger must be 1 to 5")
                if not set(references) <= FINGERS:
                    raise ValueError("reference fingers must be 1 to 5, separated by |")
                if not event.data_origin.strip():
                    raise ValueError("data_origin is required")
                if origins.setdefault(event.dataset, event.data_origin) != event.data_origin:
                    raise ValueError("a dataset has inconsistent data-origin labels")
                recording = (event.dataset, event.recording_id)
                assignment = (event.performer_id, event.split)
                if recording_assignments.setdefault(recording, assignment) != assignment:
                    raise ValueError("recording changes performer or recording split")
                performer = (event.dataset, event.performer_id)
                if performer_assignments.setdefault(performer, event.performer_split) != event.performer_split:
                    raise ValueError("performer split changes within a performer")
            except (TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"{filename.name}:{line}: {exc}") from exc
            event_ids.add(event.event_id)
            notes.append(event)
    return notes


def _load_landmarks(filename: Path) -> dict:
    tracks = defaultdict(dict)
    file_open = gzip.open if filename.suffix == ".gz" else Path.open
    with file_open(filename, "rt", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        _require_columns(reader, LANDMARK_COLUMNS, filename)
        for line, row in enumerate(reader, 2):
            try:
                frame_time = float(row["timestamp_s"])
                point_id = int(row["landmark_id"])
                if not np.isfinite(frame_time) or not 0 <= point_id < 21:
                    raise ValueError("invalid timestamp or landmark ID")
                hand = row["hand"].lower()
                if hand not in HANDS or not row["dataset"] or not row["recording_id"]:
                    raise ValueError("dataset, recording ID and left/right hand are required")
                frames = tracks[(row["dataset"], row["recording_id"], hand)]
                if frame_time not in frames:
                    frames[frame_time] = (np.full((21, 3), np.nan), np.zeros(21, dtype=bool))
                points, seen = frames[frame_time]
                if seen[point_id]:
                    raise ValueError("duplicate landmark within frame")
                coordinates = [float(row[axis] or "nan") for axis in "xyz"]
                points[point_id] = coordinates
                seen[point_id] = True
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError(f"{filename.name}:{line}: {exc}") from exc
    result = {}
    for key, frames in tracks.items():
        times = np.array(sorted(frames))
        poses = np.stack([frames[time][0] for time in times])
        tolerance = np.median(np.diff(times)) / 2 if len(times) > 1 else 0.
        result[key] = (times, _interpolate_short_gaps(times, poses), tolerance)
    return result


def _interpolate_short_gaps(times: np.ndarray, poses: np.ndarray) -> np.ndarray:
    # Fill only short gaps bracketed by valid detections.
    missing = ~np.isfinite(poses).all(axis=(1, 2))
    gaps = np.flatnonzero(np.diff(np.r_[False, missing, False]))
    for start, end in gaps.reshape(-1, 2):
        if end - start <= 2 and start > 0 and end < len(poses):
            fractions = (times[start:end] - times[start - 1]) / (times[end] - times[start - 1])
            interpolated = poses[start - 1] + fractions[:, None, None] * (poses[end] - poses[start - 1])
            poses[start:end] = np.where(np.isfinite(poses[start:end]), poses[start:end], interpolated)
    return poses


def _motion_window(poses: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Center at the wrist and use the wrist-to-middle-MCP distance as the scale.
    relative = poses - poses[:, :1]
    scale = np.linalg.norm(relative[:, 9], axis=1)
    if np.any(scale <= np.finfo(float).eps):
        raise ValueError("degenerate_landmarks")
    normalized = relative / scale[:, None, None]

    # Use means and population standard deviations to describe the full window.
    a, b, c = ANGLE_TRIPLES.T
    arm_a = normalized[:, a] - normalized[:, b]
    arm_c = normalized[:, c] - normalized[:, b]
    norm_product = np.linalg.norm(arm_a, axis=2) * np.linalg.norm(arm_c, axis=2)
    if np.any(norm_product <= np.finfo(float).eps):
        raise ValueError("degenerate_landmarks")
    angles = np.arccos(np.clip(np.sum(arm_a * arm_c, axis=2) / norm_product, -1.0, 1.0))
    palm_center = normalized[:, PALM_IDS].mean(axis=1)
    tip_to_palm = np.linalg.norm(normalized[:, TIP_IDS] - palm_center[:, None], axis=2)
    first, second = TIP_PAIRS.T
    between_tips = np.linalg.norm(normalized[:, first] - normalized[:, second], axis=2)
    geometry = np.column_stack((angles, tip_to_palm, between_tips))

    # Velocity samples represent interval midpoints. Acceleration
    # uses their actual temporal spacing, preserving irregular sampling.
    velocity = np.diff(normalized, axis=0) / np.diff(times)[:, None, None]
    midpoints = (times[1:] + times[:-1]) / 2
    acceleration = np.diff(velocity, axis=0) / np.diff(midpoints)[:, None, None]
    g = np.r_[geometry.mean(axis=0), geometry.std(axis=0)]
    k = np.concatenate((velocity.mean(axis=0).ravel(), velocity.std(axis=0).ravel(),
                        acceleration.mean(axis=0).ravel(), acceleration.std(axis=0).ravel()))
    return g, k


def load_motion(directory: Path, window_s: float = 0.24) -> MotionData:
    """Read aligned MIDI events and frame tracks, then extract unscaled G/K/S."""
    if not np.isfinite(window_s) or window_s <= 0:
        raise ValueError("window_s must be positive and finite")
    directory = Path(directory)
    notes = _load_notes(directory / "note_events.csv")
    landmark_file = directory / "hand_landmarks.csv.gz"
    if not landmark_file.is_file():
        landmark_file = directory / "hand_landmarks.csv"
    tracks = _load_landmarks(landmark_file)
    accepted = []
    features = {"G": [], "K": [], "S": []}
    exclusions = []
    previous_key = {}
    notes.sort(key=lambda e: (e.dataset, e.recording_id,
                              e.onset_s if np.isfinite(e.onset_s) else np.inf,
                              e.key_position if np.isfinite(e.key_position) else np.inf, e.event_id))
    for event in notes:
        recording = (event.dataset, event.recording_id)
        track = tracks.get((*recording, event.hand))
        midi_valid = (event.midi_pitch is not None and np.isfinite(event.onset_s)
                      and 0 <= event.key_position <= 51)
        if midi_valid:
            span = abs(event.key_position - previous_key.get(recording, event.key_position))
            previous_key[recording] = event.key_position
        duration = event.offset_s - event.onset_s
        if not midi_valid or not np.isfinite(duration) or duration <= 0:
            exclusions.append((event.event_id, "missing_or_invalid_midi"))
            continue
        if event.finger is None:
            exclusions.append((event.event_id, "missing_finger_label"))
            continue
        if track is None:
            exclusions.append((event.event_id, "missing_hand_track"))
            continue
        times, poses, tolerance = track
        start_time = event.onset_s - window_s / 2
        end_time = event.onset_s + window_s / 2
        start, end = np.searchsorted(times, [start_time, end_time], side="left")
        if end - start < 5 or start_time < times[0] - tolerance or end_time > times[-1] + tolerance:
            exclusions.append((event.event_id, "unaligned_window"))
            continue
        if not np.isfinite(poses[start:end]).all():
            exclusions.append((event.event_id, "unfilled_landmark_gap"))
            continue
        try:
            geometry, kinematics = _motion_window(poses[start:end], times[start:end])
        except ValueError as exc:
            exclusions.append((event.event_id, str(exc)))
            continue
        semantics = [event.key_position, duration, event.midi_pitch,
                     int(event.hand == "left"), int(event.hand == "right"), span]
        accepted.append(event)
        for group, row in zip(("G", "K", "S"), (geometry, kinematics, semantics)):
            features[group].append(row)
    widths = {"G": 2 * (len(ANGLE_TRIPLES) + len(TIP_IDS) + len(TIP_PAIRS)), "K": 4 * 21 * 3, "S": 6}
    arrays = {group: np.asarray(rows, dtype=float).reshape((-1, widths[group])) for group, rows in features.items()}
    return MotionData(tuple(accepted), arrays, tuple(exclusions))

