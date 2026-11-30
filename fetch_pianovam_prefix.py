"""Download a bounded, release-pinned PianoVAM source subset."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
import argparse

from settings import PIANOVAM_RESOLVE_URL

RECORDINGS = (
    "2024-02-15_20-07-54",
    "2024-02-15_21-40-43",
    "2024-02-15_21-57-38",
    "2024-02-17_21-44-37",
    "2024-02-17_22-33-45",
    "2024-02-22_11-58-09",
    "2024-03-11_22-23-29",
    "2024-04-08_22-49-18",
    "2024-09-02_14-10-41",
    "2024-09-04_19-52-57",
    "2024-09-05_13-25-10",
)
MANUAL_HOLDOUTS = {
    "2024-02-15_20-07-54",
    "2024-02-17_21-44-37",
    "2024-09-02_14-10-41",
}


def fetch(output, item):
    """Read a capped response and keep complete local files for later runs."""
    remote, cap, partial = item
    target = output / remote
    if target.exists():
        size = target.stat().st_size
        if (partial and size == cap) or (not partial and 0 < size <= cap):
            return f"{remote}: cached {size:,} bytes"
    headers = {"User-Agent": "Python research data client"}
    if partial:
        headers["Range"] = f"bytes=0-{cap-1}"
    with urlopen(Request(f"{PIANOVAM_RESOLVE_URL}/{remote}", headers=headers), timeout=25) as response:
        if partial and (response.status != 206 or not response.headers.get("Content-Range", "").startswith("bytes 0-")):
            raise RuntimeError(f"{remote}: range was not honored")
        data = response.read(cap + 1)
        if not 0 < len(data) <= cap or (partial and len(data) != cap):
            raise RuntimeError(f"{remote}: unexpected response size {len(data)}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return f"{remote}: {len(data):,} bytes"


def fetch_subset(output):
    """Fetch the release files needed for the bounded recording experiment."""
    jobs = [("metadata.json", 100_000, False)]
    for rid in RECORDINGS:
        jobs.append((f"Handskeleton/{rid}.json", 2_000_000, True))
        labeling = "Fingering_GT" if rid in MANUAL_HOLDOUTS else "Fingering"
        jobs.append((f"{labeling}/{rid}.tsv", 500_000, False))
    failed = False
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(fetch, output, job) for job in jobs]
        for task, future in zip(jobs, futures):
            try:
                print(future.result(), flush=True)
            except Exception as exc:
                print(f"{task[0]}: {exc}", flush=True)
                failed = True
    if failed:
        raise RuntimeError("One or more PianoVAM files could not be fetched.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    fetch_subset(parser.parse_args().output)
