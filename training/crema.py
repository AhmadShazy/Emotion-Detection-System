"""Reproducible CREMA-D preparation using official human perception labels."""
import argparse
import csv
import hashlib
import io
import json
import re
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REVISION = "1658cd342dff90010aa843eaeebd53610a08b1dc"
REPOSITORY = "CheyneyComputerScience/CREMA-D"
LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad"]
VOTES = dict(zip("ADFHNS", LABELS))
SEED = 20261002
SENTENCES = {
    "IEO": "It's eleven o'clock", "TIE": "That is exactly what happened",
    "IOM": "I'm on my way to the meeting", "IWW": "I wonder what this is about",
    "TAI": "The airplane is almost full", "MTI": "Maybe tomorrow it will be cold",
    "IWL": "I would like a new alarm clock", "ITH": "I think I have a doctor's appointment",
    "DFA": "Don't forget a jacket", "ITS": "I think I've seen this before",
    "TSI": "The surface is slick", "WSI": "We'll stop in a couple of minutes",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


class DownloadIntegrityError(ValueError):
    """A completed response did not match the official file metadata."""


def download(url, path, expected_sha=None, expected_size=None, *, attempts=5):
    """Reuse verified files and retry interrupted bodies before atomic promotion."""
    if attempts < 1:
        raise ValueError("Download attempts must be positive")
    path = Path(path)
    if path.exists() and (expected_size is None or path.stat().st_size == expected_size):
        if expected_sha is None or digest(path) == expected_sha:
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(
        total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
    temporary = path.with_suffix(path.suffix + ".part")
    # Adapter retries cover opening the request/status codes, but not failures
    # raised later while iter_content consumes a streamed response body.
    retryable = (requests.exceptions.ChunkedEncodingError,
                 requests.exceptions.ContentDecodingError,
                 requests.exceptions.ConnectionError,
                 requests.exceptions.Timeout, DownloadIntegrityError)
    with session:
        for attempt in range(1, attempts + 1):
            try:
                with session.get(url, stream=True, timeout=(15, 120)) as response:
                    response.raise_for_status()
                    # Restart only this incomplete file; never append partial bytes.
                    with temporary.open("wb") as stream:
                        for chunk in response.iter_content(1024 * 1024):
                            stream.write(chunk)
                if expected_size is not None and temporary.stat().st_size != expected_size:
                    raise DownloadIntegrityError(f"Incomplete media download: {path.name}")
                if expected_sha is not None and digest(temporary) != expected_sha:
                    raise DownloadIntegrityError(f"Media checksum mismatch: {path.name}")
            except retryable as error:
                temporary.unlink(missing_ok=True)
                # Certificate errors require investigation, not repeated requests.
                if isinstance(error, requests.exceptions.SSLError):
                    raise
                if attempt == attempts:
                    raise RuntimeError(
                        f"Download failed for {path.name} after {attempts} attempts. "
                        "Rerun this stage to reuse verified files."
                    ) from error
                delay = min(2 ** attempt, 30)
                print(f"Retry {path.name}: {type(error).__name__}; "
                      f"attempt {attempt + 1}/{attempts} in {delay}s", flush=True)
                time.sleep(delay)
            else:
                temporary.replace(path)
                return


def actor_splits(actors):
    """Fixed identities, independent of labels or prediction quality."""
    actors = sorted(set(actors), key=lambda actor: hashlib.sha256(
        f"{SEED}:{actor}".encode()).hexdigest())
    if len(actors) != 91:
        raise ValueError(f"Expected 91 actors in official CREMA-D; got {len(actors)}")
    # Fusion sees actors whose recordings did not train either modality head.
    return {actor: ("train" if i < 49 else "fusion_train" if i < 61
                    else "validation" if i < 76 else "test")
            for i, actor in enumerate(actors)}


def parse_votes(value):
    codes = value.split(":")
    if not codes or any(code not in VOTES for code in codes):
        raise ValueError(f"Unrecognized reference vote: {value!r}")
    return [VOTES[code] for code in codes]


def build_rows(csv_text, per_actor=0):
    if per_actor < 0:
        raise ValueError("Clips per actor cannot be negative")
    raw = list(csv.DictReader(io.StringIO(csv_text)))
    if len(raw) != 7442 or len({row["FileName"] for row in raw}) != 7442:
        raise ValueError("Official metadata must contain 7,442 unique clips")
    splits = actor_splits(row["FileName"].split("_")[0] for row in raw)
    rows = []
    for row in raw:
        clip = row["FileName"]
        if not re.fullmatch(r"\d{4}_[A-Z]{3}_[A-Z]{3}_[A-Z]{2}", clip):
            raise ValueError(f"Unexpected clip identifier: {clip}")
        actor, sentence, acted, _ = clip.split("_")
        rows.append({"id": clip, "actor": actor, "split": splits[actor],
                     "acted_code": acted, "reference_text": SENTENCES[sentence],
                     "voice_gold": parse_votes(row["VoiceVote"]),
                     "face_gold": parse_votes(row["FaceVote"]),
                     "fusion_gold": parse_votes(row["MultiModalVote"])})
    if per_actor:
        if per_actor < 6 or per_actor % 6:
            raise ValueError("Pilot clips per actor must be a positive multiple of six")
        groups = defaultdict(list)
        for row in rows:
            groups[(row["actor"], row["acted_code"])].append(row)
        # Balanced by the requested performance, never by human agreement/model success.
        rows = [row for group in groups.values() for row in sorted(
            group, key=lambda row: hashlib.sha256(f'{SEED}:{row["id"]}'.encode()).hexdigest()
        )[:per_actor // 6]]
    return sorted(rows, key=lambda row: row["id"])


def prepare(root, per_actor=12):
    root = Path(root)
    archive = root / "official_metadata.zip"
    download(f"https://codeload.github.com/{REPOSITORY}/zip/{REVISION}", archive)
    with zipfile.ZipFile(archive) as source:
        prefix = f"CREMA-D-{REVISION}/"
        metadata = source.read(prefix + "processedResults/summaryTable.csv")
        rows = build_rows(metadata.decode("utf-8"), per_actor)
        for row in rows:
            for kind, folder, extension in [("audio", "AudioWAV", "wav"),
                                            ("video", "VideoFlash", "flv")]:
                name = f'{folder}/{row["id"]}.{extension}'
                pointer = source.read(prefix + name).decode("ascii")
                sha = re.search(r"oid sha256:([0-9a-f]{64})", pointer)
                size = re.search(r"size (\d+)", pointer)
                if not sha or not size:
                    raise ValueError(f"Invalid LFS pointer: {name}")
                row[kind] = {"path": name, "sha256": sha[1], "bytes": int(size[1])}
        (root / "LICENSE.txt").write_bytes(source.read(prefix + "LICENSE.txt"))
    manifest = {"dataset": "CREMA-D", "revision": REVISION, "seed": SEED,
                "summary_sha256": hashlib.sha256(metadata).hexdigest(),
                "archive_sha256": digest(archive), "per_actor": per_actor,
                "labels": LABELS, "rows": rows}
    save_json(root / "manifest.json", manifest)
    report = {"revision": REVISION, "clips": len(rows), "per_actor": per_actor,
              "splits": {}, "test_media_downloaded": False,
              "label_policy": "Unique perception majority for training/F1; ties retained for set accuracy"}
    for split in ["train", "fusion_train", "validation", "test"]:
        subset = [row for row in rows if row["split"] == split]
        report["splits"][split] = {"actors": sorted({row["actor"] for row in subset}),
            "clips": len(subset), "media_bytes": sum(row[k]["bytes"] for row in subset for k in ["audio", "video"]),
            "unique_labels": {modality: dict(Counter(row[modality + "_gold"][0]
                for row in subset if len(row[modality + "_gold"]) == 1))
                for modality in ["voice", "face", "fusion"]}}
    save_json(root / "split_report.json", report)
    print(json.dumps({"clips": len(rows), "splits": {k: {"actors": len(v["actors"]),
          "clips": v["clips"]} for k, v in report["splits"].items()}}, indent=2))
    return manifest


def fetch_media(root, manifest, splits, kinds=("audio", "video")):
    jobs = [(kind, row) for row in manifest["rows"] if row["split"] in splits
            for kind in kinds]
    def fetch(job):
        kind, row = job
        item = row[kind]
        download(f'https://media.githubusercontent.com/media/{REPOSITORY}/{REVISION}/{item["path"]}',
                 Path(root) / item["path"], item["sha256"], item["bytes"])
    print(f"Verifying/downloading {len(jobs)} audio/video files; splits={splits}", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, _ in enumerate(pool.map(fetch, jobs), 1):
            if i % 100 == 0 or i == len(jobs):
                print(f"Media {i}/{len(jobs)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/crema_pilot"))
    parser.add_argument("--per-actor", type=int, default=12, help="0 for full corpus; pilot is a multiple of 6")
    parser.add_argument("--download-media", action="store_true")
    parser.add_argument("--smoke-media", type=int, default=0, help="Download only the first N development clips for a local smoke check")
    parser.add_argument("--asr-media", type=int, default=0, help="Download N validation audio clips per actor for ASR comparison")
    args = parser.parse_args()
    manifest = prepare(args.root, args.per_actor)
    if args.download_media:
        fetch_media(args.root, manifest, ["train", "fusion_train", "validation"])
    elif args.smoke_media:
        subset = dict(manifest, rows=[row for row in manifest["rows"] if row["split"] != "test"][:args.smoke_media])
        fetch_media(args.root, subset, ["train", "fusion_train", "validation"])
    elif args.asr_media:
        groups = defaultdict(list)
        for row in manifest["rows"]:
            if row["split"] == "validation":
                groups[row["actor"]].append(row)
        rows = [row for group in groups.values() for row in sorted(group,
                key=lambda r: hashlib.sha256(f'ASR:{SEED}:{r["id"]}'.encode()).hexdigest())[:args.asr_media]]
        save_json(args.root / "asr_manifest.json", {"dataset_revision": REVISION,
            "manifest_sha256": digest(args.root / "manifest.json"), "rows": rows})
        fetch_media(args.root, dict(manifest, rows=rows), ["validation"], kinds=("audio",))


if __name__ == "__main__":
    main()
