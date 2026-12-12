"""Package the recorded accuracy work without staging or committing anything."""
import hashlib
import json
import os
import subprocess
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = [
    "data/colab_crema_full", "data/colab_crema_pilot", "data/crema_full",
    "data/crema_pilot", "data/crema_probe", "data/crema_regression_followup_v1",
    "data/crema_regression_followup_v2", "data/crema_nonlinear_screen_v1",
    "data/evaluation",
]
MODELS = ["external/speechbrain", "external/mediapipe", "external/whisper",
          "external/faster_whisper", "wav2vec2_checkpoints"]
CODE = ["src", "tests", "training", "scripts", "notebooks", "docs",
        "contract", "static", "templates", "frontend"]
EXCLUDED_PARTS = {".git", ".venv", ".venv_broken", "__pycache__", ".pytest_cache",
                  ".aws", ".codex", ".claude", "node_modules"}
PREFIX = "Emotion_Accuracy_Work_2026-10-10"
README = """# Central accuracy-work archive

Start with project/docs/PROJECT_WORK_HANDOVER_2026-10-10.md.
Then read project/docs/ACCURACY_PROGRESS.md and the full/follow-up/neural results.

Contents:
- project/: source snapshot, tests, notebooks, documentation, dataset metadata,
  feature caches, experiments, available public recordings, and local model assets.
- downloaded_results/: both original user-supplied results ZIPs. The pilot copy
  was recovered from the preserved project archive; its Downloads copy is absent.
- review/: fresh Git status, current commit/branch, and tracked working-tree diffs.
- INVENTORY.json: every payload file, category, byte count and SHA256.

Dataset coverage:
- The full Colab export has all 6,213 development feature records, including
  4,005 modality-training, 984 fusion-training and 1,224 validation clips.
- Full raw CREMA-D development audio/video stayed in Colab and is not all on this
  laptop. Available local pilot/probe recordings are included.
- The complete manifests, official metadata, licenses and pinned downloader are
  included for obtaining the remaining public media again.
- 1,229 final-test clips remain unevaluated. Manifest entries do not imply their
  audio/video is included in this ZIP.
- GoEmotions test references and saved predictions available locally are included.

Model coverage:
- Includes the local speech/face/Whisper/faster-whisper/wav2vec2 asset directories.
- Cache copies are kept at their original relative paths, even where duplicated.
- Assets outside the project, such as a separate Hugging Face text-model cache,
  are not included. Source identifiers and dependencies remain in the snapshot.

Research status:
Candidates are experimental. Sadness regressions remain unresolved.
No staging, commit, push, merge, deployment or activation was performed.
The handover report's earlier file-access failures are historical; the packaging
update and review/GIT_STATUS.txt record the refreshed snapshot.

Intentionally excluded:
Git internals, credentials/.env (except .env.example), virtual environments,
unrelated personal recordings/jobs/processed data, runtime caches and node_modules.
Tracked application/contract files are included for context; their pending diffs
are not all attributed to the accuracy work.

Extract this ZIP into a separate folder. Do not overwrite your working checkout.
The project snapshot does not include Git history or an installed environment.
"""

def git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True)
    return result.stdout

def allowed(path):
    relative = path.relative_to(ROOT)
    if any(part in EXCLUDED_PARTS for part in relative.parts):
        return False
    if path.name == ".env" or (path.name.startswith(".env.") and path.name != ".env.example"):
        return False
    if path.suffix in {".pyc", ".pyo"}:
        return False
    # Follow only project-local file links; never silently archive an outside target.
    if not path.resolve().is_relative_to(ROOT.resolve()):
        return False
    return path.is_file()

def main():
    sources = {}
    missing = []
    for raw in git("ls-files", "-z").decode("utf-8").split("\0"):
        if raw:
            path = ROOT / raw
            if allowed(path) and not raw.startswith("data/"):
                sources["project/" + path.relative_to(ROOT).as_posix()] = (path, "source_snapshot")
    for group, directories in [("source_snapshot", CODE), ("research_data", DATA), ("model_assets", MODELS)]:
        for directory in directories:
            base = ROOT / directory
            if not base.exists():
                if group != "source_snapshot":
                    missing.append(directory)
                continue
            for path in base.rglob("*"):
                if allowed(path):
                    sources["project/" + path.relative_to(ROOT).as_posix()] = (path, group)
    originals = {
        "emotion_accuracy_results.zip": ROOT / "data/colab_crema_pilot/original_colab_export.zip",
        "emotion_accuracy_full_results.zip": ROOT / "data/colab_crema_full/original_colab_export.zip",
    }
    for name, preserved in originals.items():
        if not preserved.is_file():
            raise FileNotFoundError(f"Required original export is missing: {preserved}")
        sources["downloaded_results/" + name] = (preserved, "original_download")
    required = [
        "project/docs/PROJECT_WORK_HANDOVER_2026-10-10.md",
        "project/docs/FULL_DATA_RESULTS.md",
        "project/docs/REGRESSION_FOLLOWUP_RESULTS.md",
        "project/docs/NONLINEAR_SCREEN_RESULTS.md",
        "project/data/crema_regression_followup_v2/candidate_heads.json",
        "project/data/crema_nonlinear_screen_v1/screen.json",
    ]
    for name in required:
        if name not in sources:
            raise FileNotFoundError("Required handover payload absent: " + name)
    extras = {
        "README_FIRST.md": README.encode("utf-8"),
        "review/GIT_STATUS.txt": git("status", "--short"),
        "review/UNSTAGED_TRACKED.patch": git("diff", "--binary"),
        "review/STAGED.patch": git("diff", "--cached", "--binary"),
        "review/HEAD.txt": git("rev-parse", "HEAD"),
        "review/BRANCH.txt": git("branch", "--show-current"),
    }
    destination = ROOT / (PREFIX + ".zip")
    counter = 1
    while destination.exists() or destination.with_suffix(".zip.partial").exists():
        destination = ROOT / (PREFIX + f"_{counter}.zip")
        counter += 1
    temporary = destination.with_suffix(".zip.partial")
    total_bytes = sum(path.stat().st_size for path, _ in sources.values())
    print(f"Packaging {len(sources)} files; payload {total_bytes / 1024**3:.2f} GiB", flush=True)
    entries = []
    previous_update = time.monotonic()
    completed_bytes = 0
    with zipfile.ZipFile(temporary, "x", allowZip64=True) as archive:
        for index, (name, (path, category)) in enumerate(sorted(sources.items()), 1):
            info = zipfile.ZipInfo.from_file(path, arcname=PREFIX + "/" + name)
            info.compress_type = zipfile.ZIP_STORED if category in {"model_assets", "original_download"} or path.suffix == ".zip" else zipfile.ZIP_DEFLATED
            digest = hashlib.sha256()
            size = 0
            with path.open("rb") as source, archive.open(info, "w", force_zip64=True) as target:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    target.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            entries.append({"path": name, "category": category, "bytes": size, "sha256": digest.hexdigest()})
            completed_bytes += size
            if time.monotonic() - previous_update > 15:
                print(f"Packed {index}/{len(sources)} files; {completed_bytes / 1024**3:.2f} GiB", flush=True)
                previous_update = time.monotonic()
        for name, contents in extras.items():
            archive.writestr(PREFIX + "/" + name, contents)
            entries.append({"path": name, "category": "handover_index", "bytes": len(contents),
                            "sha256": hashlib.sha256(contents).hexdigest()})
        inventory = {"archive_root": PREFIX, "prepared_date": "2026-10-10",
                     "files": entries, "missing_local_directories": missing,
                     "coverage_notes": ["Full raw Colab media unavailable locally; full development features included",
                                        "Final-test media not evaluated or claimed included",
                                        "External-to-project caches not included"],
                     "git_operations_performed": ["read-only status/diff/head/branch"],
                     "models_activated": False}
        inventory_bytes = json.dumps(inventory, indent=2).encode("utf-8")
        archive.writestr(PREFIX + "/INVENTORY.json", inventory_bytes)
    print("Verifying every archived payload against its SHA256 inventory...", flush=True)
    with zipfile.ZipFile(temporary) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or len(names) != len(entries) + 1:
            raise ValueError("Duplicate or unexpected archive members")
        previous_update = time.monotonic()
        for index, entry in enumerate(entries, 1):
            digest = hashlib.sha256()
            size = 0
            with archive.open(PREFIX + "/" + entry["path"]) as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
                    size += len(chunk)
            if digest.hexdigest() != entry["sha256"] or size != entry["bytes"]:
                raise ValueError("Archive verification mismatch: " + entry["path"])
            if time.monotonic() - previous_update > 15:
                print(f"Verified {index}/{len(entries)} payload files", flush=True)
                previous_update = time.monotonic()
        if archive.read(PREFIX + "/INVENTORY.json") != inventory_bytes:
            raise ValueError("Inventory differs")
    # The chosen destination is absent. Renaming a verified temporary archive
    # never deletes or overwrites an earlier package.
    temporary.rename(destination)
    digest = hashlib.sha256()
    with destination.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    checksum_path = destination.with_suffix(".zip.sha256")
    checksum_path.write_text(digest.hexdigest() + "  " + destination.name + "\n", encoding="utf-8")
    print(json.dumps({"archive": str(destination), "bytes": destination.stat().st_size,
                      "payload_files_verified": len(entries), "sha256": digest.hexdigest(),
                      "checksum_file": str(checksum_path)}, indent=2), flush=True)

if __name__ == "__main__":
    main()
