"""Adapt a bounded, observed PianoVAM v1.2 subset to the PFMR input schema."""

import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from motion import LANDMARK_COLUMNS, NOTE_COLUMNS, TIP_IDS, keyboard_position
from settings import PIANOVAM_REVISION, PIANOVAM_URL


DATASET = "PianoVAM-v1.2-Prefix"
FPS = 60
WIDTH, HEIGHT = 1920, 1080
CORNER_NAMES = ("Point_LT", "Point_RT", "Point_RB", "Point_LB")
POSE_HAND = {"left": "Right", "right": "Left"}
ANNOTATION_HAND = {"L": "left", "R": "right"}
PUBLISHER_SPLITS = {"train": "train", "ext-train": "train", "valid": "validation", "test": "test"}
FRAME_HEADER = re.compile(r'(?:(?<=\{)|(?<=,))\s*"([0-9]+)"\s*:\s*(?=\{)')


def load_pose_prefix(path):
    text = path.read_text(encoding="utf-8")
    starts = list(FRAME_HEADER.finditer(text))
    if not starts:
        raise ValueError(f"{path.name} contains no complete frame header")
    decoder = json.JSONDecoder()
    frames = []
    for index, match in enumerate(starts):
        try:
            frame, _ = decoder.raw_decode(text, match.end())
        except json.JSONDecodeError:
            if index != len(starts) - 1:
                raise
            break
        if int(match.group(1)) != index or set(frame) != {"Left", "Right"}:
            raise ValueError(f"{path.name} has a malformed or missing frame {index}")
        frames.append(frame)
    return frames


def keyboard_map(record):
    corners = [tuple(map(float, record[name].split(","))) for name in CORNER_NAMES]
    keyboard_corners = [(0, 0), (52, 0), (52, 1), (0, 1)]
    rows, values = [], []
    for (x, y), (u, v) in zip(corners, keyboard_corners):
        rows.extend(([x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]))
        values.extend((u, v))
    return np.append(np.linalg.solve(rows, values), 1).reshape(3, 3)


def infer_event_hand(frames, onset, pitch, transform):
    """Choose the tracked hand nearest the MIDI key without consulting label files."""
    center = round(onset * FPS)
    start, stop = max(0, center - 2), min(len(frames), center + 3)
    key_x = keyboard_position(pitch) + 0.5
    key_depth = 1.0 if pitch % 12 in {0, 2, 4, 5, 7, 9, 11} else 0.65
    scores = []
    for hand, source_key in POSE_HAND.items():
        distance = []
        for frame in frames[start:stop]:
            if frame[source_key] is None:
                continue
            tips = np.asarray(frame[source_key], dtype=float)[TIP_IDS, :2]
            pixels = np.column_stack((tips * [WIDTH, HEIGHT], np.ones(len(tips))))
            mapped = pixels @ transform.T
            x, y = (mapped[:, :2] / mapped[:, 2, None]).T
            outside = np.maximum(0.0, np.maximum(-y, y - key_depth))
            distance.append(float(np.min((x - key_x) ** 2 + (3 * outside) ** 2)))
        if distance:
            scores.append((float(np.median(distance)), hand))
    return min(scores)[1] if scores else None


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_subset(source, output):
    metadata_path = source / "metadata.json"
    metadata = {
        row["record_time"]: row
        for row in json.loads(metadata_path.read_text(encoding="utf-8")).values()
    }
    performer_ids = {}
    entries = []
    counts = Counter()
    output.mkdir(parents=True, exist_ok=True)
    with (
        (output / "note_events.csv").open("w", encoding="utf-8", newline="") as note_stream,
        gzip.open(output / "hand_landmarks.csv.gz", "wt", encoding="utf-8", newline="") as pose_stream,
    ):
        note_writer = csv.writer(note_stream)
        pose_writer = csv.writer(pose_stream)
        note_writer.writerow((*NOTE_COLUMNS, "finger_label_source", "annotation_hand", "midi_velocity", "sound_offset_s"))
        pose_writer.writerow(LANDMARK_COLUMNS)
        for pose_path in sorted((source / "Handskeleton").glob("*.json")):
            recording = pose_path.stem
            record = metadata[recording]
            split = PUBLISHER_SPLITS[record["split"]]
            label_folder = "Fingering" if split == "train" else "Fingering_GT"
            label_source = "publisher_automatic_weak" if split == "train" else "publisher_manual"
            label_path = source / label_folder / f"{recording}.tsv"
            person = performer_ids.setdefault(record["P1_name"], f"PV-P{len(performer_ids)+1:02d}")
            frames = load_pose_prefix(pose_path)
            transform = keyboard_map(record)
            for frame_id, frame in enumerate(frames):
                for hand, source_key in POSE_HAND.items():
                    if frame[source_key] is None:
                        pose_writer.writerow((DATASET, recording, hand, f"{frame_id/FPS:.9f}", 0, "", "", ""))
                        continue
                    if len(frame[source_key]) != 21:
                        raise ValueError(f"{pose_path.name}: expected 21 landmarks")
                    for landmark_id, (x, y, z) in enumerate(frame[source_key]):
                        pose_writer.writerow((DATASET, recording, hand, f"{frame_id/FPS:.9f}", landmark_id, x, y * HEIGHT / WIDTH, z))
            n_events = 0
            n_labeled = 0
            n_unassigned = 0
            n_matching = 0
            with label_path.open(encoding="utf-8", newline="") as label_stream:
                for event_id, label in enumerate(csv.DictReader(label_stream, delimiter="\t"), 1):
                    onset = float(label["onset"])
                    if onset > (len(frames) - 1) / FPS:
                        continue
                    pitch = int(label["note"])
                    hand = infer_event_hand(frames, onset, pitch, transform)
                    if hand is None:
                        n_unassigned += 1
                        continue
                    annotation_hand = ANNOTATION_HAND.get(label["hand"], "")
                    finger = label["finger"] if label["finger"] in {"1", "2", "3", "4", "5"} else ""
                    n_events += 1
                    n_labeled += bool(finger)
                    n_matching += hand == annotation_hand
                    note_writer.writerow((
                        DATASET, recording, person, split, "", f"{recording}-{event_id:06d}",
                        label["onset"], label["key_offset"], pitch, keyboard_position(pitch), hand,
                        finger, "", "observed", label_source if finger else "unassigned",
                        annotation_hand, label["velocity"], label["frame_offset"],
                    ))
            counts[split] += n_labeled
            entries.append({
                "recording_id": recording, "performer_id": person, "publisher_split": record["split"],
                "analysis_split": split, "pose_file": f"Handskeleton/{pose_path.name}",
                "pose_byte_range_inclusive": [0, pose_path.stat().st_size - 1],
                "pose_prefix_sha256": file_sha256(pose_path), "complete_frames": len(frames),
                "last_frame_s": (len(frames) - 1) / FPS,
                "label_file": f"{label_folder}/{label_path.name}",
                "label_sha256": file_sha256(label_path), "finger_label_source": label_source,
                "notes_with_inferred_hand_before_motion_window_filter": n_events,
                "notes_with_scoring_label_before_motion_window_filter": n_labeled,
                "notes_without_a_hand_detection_near_onset": n_unassigned,
                "notes_with_inferred_hand_equal_to_annotation": n_matching,
                "source_keyboard_corners_px": {name: record[name] for name in CORNER_NAMES},
            })
    manifest = {
        "dataset": DATASET,
        "source": "PianoVAM v1.2 by Yonghyun Kim, Junhyung Park, Joonhyung Bae, Kirak Kim, Taegyun Kwon, Alexander Lerch and Juhan Nam",
        "source_url": PIANOVAM_URL,
        "source_snapshot": PIANOVAM_REVISION,
        "source_license": "Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International",
        "source_license_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "adapted_data_license": "CC BY-NC-SA 4.0 for this adapted PianoVAM data subset.",
        "source_metadata_sha256": file_sha256(metadata_path),
        "data_status": "Observed publisher subset, transformed for the PFMR input schema. Training fingers are publisher weak labels. Validation and test fingers are publisher manual annotations.",
        "selection": "The first two million bytes of the 11 pose recordings with publisher manual labels; events with onsets in the complete frame prefix. Publisher train and ext-train map to analysis train. Publisher valid and test are held out and use the manual label TSVs.",
        "pose_timestamp": "Zero-based frame number divided by the publisher frame rate of 60 fps. No estimated time shift.",
        "pose_coordinates": "Raw MediaPipe X and Z, Y rescaled by 1080/1920. Source handedness names exchanged for unmirrored overhead framing.",
        "note_columns": "Input hand is independently inferred around onset using the five fingertip positions and four keyboard calibration corners. Annotation hand is for inspection only. Offset is physical key release; sound offset is retained separately. Performer names replaced by consistent IDs.",
        "label_counts_before_motion_window_filter": dict(counts),
        "recordings": entries,
    }
    (output / "dataset_metadata.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(dict(build_subset(args.source, args.output)))
