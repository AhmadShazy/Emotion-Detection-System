"""
scripts/voice_bakeoff.py
========================
Voice model bake-off on CREMA-D (FYP 2, model research of 19 Dec 2026).

Question: is there a voice model that beats today's voice stack
(SpeechBrain wav2vec2-IEMOCAP) on the same actors, under the same rules?

Candidates
----------
  speechbrain       today's model: 4-class output + 768-value embedding
  e2v_base          emotion2vec+ base  (~90M, 9 classes, MIT)
  e2v_large         emotion2vec+ large (~300M, 9 classes, MIT)
  sensevoice        SenseVoice-Small (ASR + 7-class emotion tag; zero-shot only)

Each candidate is scored two ways:
  * zero-shot - the model's own emotion output, mapped to our six CREMA-D labels
  * head      - the same small logistic head we already use (StandardScaler +
                balanced LogisticRegression) on the model's utterance embedding

Rules (unchanged from training/final_candidate.py, protocol v2)
-------------------------------------------------------------
  * Splits are the fixed actor splits of training/crema.py (49 train,
    12 fusion_train, 15 validation, 15 test actors).
  * Head settings (C) are chosen by actor-grouped 3-fold CV on TRAIN actors only.
  * Validation actors are scored once for the report and checked with screen_v2
    against today's served voice label (SpeechBrain 4-class) and against the
    SpeechBrain-embedding head. fusion_train actors are a second check.
  * The locked TEST actors are never downloaded or opened.

Steps
-----
  python scripts/voice_bakeoff.py prepare   --root DATA
  python scripts/voice_bakeoff.py fetch     --root DATA
  python scripts/voice_bakeoff.py extract   --root DATA --model e2v_base
  python scripts/voice_bakeoff.py score     --root DATA

Needs: torch, torchaudio, soundfile, scikit-learn, threadpoolctl, and for the
candidates `funasr` (emotion2vec+, SenseVoice) and `speechbrain`. Model weights
come from huggingface.co.
"""

import argparse
import hashlib
import json
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

# Allow "python scripts/voice_bakeoff.py" from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.crema import LABELS, REPOSITORY, REVISION, build_rows, download, save_json  # noqa: E402

SUMMARY_URL = (f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}"
               "/processedResults/summaryTable.csv")
MEDIA_URL = f"https://media.githubusercontent.com/media/{REPOSITORY}/{REVISION}/AudioWAV/{{}}.wav"
DEV_SPLITS = ("train", "fusion_train", "validation")   # "test" is never touched

MODELS = {
    "speechbrain": {"kind": "speechbrain"},
    "e2v_base": {"kind": "emotion2vec", "id": "emotion2vec/emotion2vec_plus_base"},
    "e2v_large": {"kind": "emotion2vec", "id": "emotion2vec/emotion2vec_plus_large"},
    "sensevoice": {"kind": "sensevoice", "id": "FunAudioLLM/SenseVoiceSmall"},
}

# Model output label -> our CREMA-D label. Anything not listed is ignored
# (e.g. emotion2vec "other"/"unknown", which have no CREMA-D counterpart).
LABEL_MAP = {
    "angry": "angry", "ang": "angry",
    "disgusted": "disgust", "disgust": "disgust",
    "fearful": "fear", "fear": "fear",
    "happy": "happy", "hap": "happy",
    "neutral": "neutral", "neu": "neutral",
    "sad": "sad",
}
SENSEVOICE_TAGS = {"<|ANGRY|>": "angry", "<|DISGUSTED|>": "disgust", "<|FEARFUL|>": "fear",
                   "<|HAPPY|>": "happy", "<|NEUTRAL|>": "neutral", "<|SAD|>": "sad"}


# ----------------------------------------------------------------------------- data
def prepare(root: Path) -> dict:
    """Write manifest.json: every non-test clip with its actor split and human labels."""
    root.mkdir(parents=True, exist_ok=True)
    summary = root / "summaryTable.csv"
    download(SUMMARY_URL, summary)
    raw = summary.read_bytes()
    rows = [row for row in build_rows(raw.decode("utf-8")) if row["split"] in DEV_SPLITS]
    manifest = {"dataset": "CREMA-D", "revision": REVISION,
                "summary_sha256": hashlib.sha256(raw).hexdigest(),
                "labels": LABELS, "splits": list(DEV_SPLITS),
                "rows": [{k: row[k] for k in ("id", "actor", "split", "voice_gold", "face_gold")} for row in rows]}
    save_json(root / "manifest.json", manifest)
    counts = {s: sum(r["split"] == s for r in manifest["rows"]) for s in DEV_SPLITS}
    print(json.dumps({"clips": len(rows), "per_split": counts}))
    return manifest


def load_manifest(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    if any(row["split"] not in DEV_SPLITS for row in manifest["rows"]):
        raise ValueError("Manifest contains locked test clips")
    return manifest


def fetch(root: Path) -> None:
    """Download the audio of every non-test clip (about 6,200 small WAV files)."""
    rows = load_manifest(root)["rows"]
    folder = root / "AudioWAV"
    folder.mkdir(exist_ok=True)

    def one(row):
        target = folder / f"{row['id']}.wav"
        if not target.exists():
            download(MEDIA_URL.format(row["id"]), target)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, _ in enumerate(pool.map(one, rows), 1):
            if i % 500 == 0 or i == len(rows):
                print(f"audio {i}/{len(rows)}", flush=True)


def read_audio(path: Path):
    """16 kHz mono float32 waveform as a 1-D torch tensor."""
    import soundfile as sf
    import torch
    import torchaudio
    audio, rate = sf.read(path, always_2d=True, dtype="float32")
    signal = torch.from_numpy(audio.mean(axis=1))
    if rate != 16000:
        signal = torchaudio.functional.resample(signal.unsqueeze(0), rate, 16000).squeeze(0)
    return signal


# ----------------------------------------------------------------------------- models
class SpeechBrainRunner:
    """Today's served voice model, loaded exactly as training/features.py does."""

    def __init__(self):
        from training.features import load_speech
        self.model = load_speech("cpu")
        self.model.eval()
        self.codes = None

    def __call__(self, path):
        import torch
        with torch.inference_mode():
            signal = read_audio(path).unsqueeze(0)
            embedding = self.model.encode_batch(signal)
            probs = self.model.hparams.softmax(self.model.mods.output_mlp(embedding)).flatten()
            if self.codes is None:
                indices = torch.arange(len(probs))
                self.codes = self.model.hparams.label_encoder.decode_torch(indices)
        scores = {LABEL_MAP[c]: float(p) for c, p in zip(self.codes, probs)}
        return embedding.flatten().numpy(), scores


class Emotion2VecRunner:
    """emotion2vec+ through FunASR: utterance embedding + 9-class scores in one pass."""

    def __init__(self, model_id):
        from funasr import AutoModel
        self.model = AutoModel(model=model_id, hub="hf", disable_update=True, device="cpu")

    def __call__(self, path):
        result = self.model.generate(str(path), granularity="utterance",
                                     extract_embedding=True)[0]
        scores = {}
        for label, score in zip(result["labels"], result["scores"]):
            # Labels look like "生气/angry"; keep the English part.
            name = label.split("/")[-1].strip().lower()
            if name in LABEL_MAP:
                scores[LABEL_MAP[name]] = float(score)
        return np.asarray(result["feats"], dtype=np.float32).reshape(-1), scores


class SenseVoiceRunner:
    """SenseVoice-Small: zero-shot emotion tag (and transcript), no embedding."""

    def __init__(self, model_id):
        from funasr import AutoModel
        self.model = AutoModel(model=model_id, hub="hf", disable_update=True, device="cpu")

    def __call__(self, path):
        # ban_emo_unk forces one of the 7 emotion tags instead of <|EMO_UNKNOWN|>.
        text = self.model.generate(str(path), language="en", use_itn=False,
                                   ban_emo_unk=True)[0]["text"]
        label = next((ours for tag, ours in SENSEVOICE_TAGS.items() if tag in text), None)
        scores = {label: 1.0} if label else {}
        return None, {"scores": scores, "raw": text}


def make_runner(name):
    spec = MODELS[name]
    if spec["kind"] == "speechbrain":
        return SpeechBrainRunner()
    if spec["kind"] == "emotion2vec":
        return Emotion2VecRunner(spec["id"])
    return SenseVoiceRunner(spec["id"])


def extract(root: Path, name: str, limit: int = 0) -> None:
    """Cache one .npz per clip: embedding (if any), zero-shot scores, seconds taken."""
    import torch
    torch.set_num_threads(4)
    rows = load_manifest(root)["rows"]
    if limit:
        rows = rows[:limit]
    cache = root / "features" / name
    cache.mkdir(parents=True, exist_ok=True)
    runner = make_runner(name)
    done = 0
    for i, row in enumerate(rows, 1):
        target = cache / f"{row['id']}.npz"
        if target.exists():
            continue
        started = time.perf_counter()
        embedding, scores = runner(root / "AudioWAV" / f"{row['id']}.wav")
        meta = {"scores": scores, "seconds": time.perf_counter() - started}
        temporary = target.with_suffix(".tmp")
        with temporary.open("wb") as stream:   # atomic: no half-written cache files
            np.savez(stream, embedding=embedding if embedding is not None else np.zeros(0),
                     meta=np.array(json.dumps(meta)))
        temporary.replace(target)
        done += 1
        if i % 200 == 0 or i == len(rows):
            print(f"{name}: {i}/{len(rows)} ({meta['seconds']:.2f}s last clip)", flush=True)
    print(f"{name}: extraction complete ({done} new clips)", flush=True)


# ----------------------------------------------------------------------------- scoring
def load_cache(root: Path, name: str, rows):
    x, zero_shot, seconds = [], [], []
    for row in rows:
        data = np.load(root / "features" / name / f"{row['id']}.npz")
        meta = json.loads(str(data["meta"]))
        x.append(data["embedding"])
        scores = meta["scores"].get("scores", meta["scores"]) if isinstance(meta["scores"], dict) else {}
        # Zero-shot label: best of the six CREMA-D labels the model can say.
        zero_shot.append(max(scores, key=scores.get) if scores else "abstain")
        seconds.append(meta["seconds"])
    x = np.stack(x) if x and x[0].size else None
    return x, zero_shot, float(np.median(seconds))


def score(root: Path, output: Path) -> dict:
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from training.final_candidate import screen_v2
    from training.regression_followup import summarize

    rows = load_manifest(root)["rows"]
    by_split = {s: [r for r in rows if r["split"] == s] for s in DEV_SPLITS}
    # Heads train on clips with one majority human label (same policy as before).
    train_rows = [r for r in by_split["train"] if len(r["voice_gold"]) == 1]
    available = [n for n in MODELS if (root / "features" / n).is_dir()
                 and len(list((root / "features" / n).glob("*.npz"))) == len(rows)]
    report = {"protocol": "v2 (training/final_candidate.py)", "revision": REVISION,
              "clips": {s: len(v) for s, v in by_split.items()}, "results": {}}

    def evaluate(predictions_by_split):
        return {s: summarize([r["voice_gold"] for r in by_split[s]], predictions_by_split[s])
                for s in ("validation", "fusion_train")}

    for name in available:
        entry = {}
        _, train_zs, sec = load_cache(root, name, train_rows)
        preds = {s: load_cache(root, name, by_split[s])[1] for s in ("validation", "fusion_train")}
        entry["zero_shot"] = evaluate(preds)
        entry["median_seconds_per_clip"] = sec
        x_train, _, _ = load_cache(root, name, train_rows)
        if x_train is not None:
            y = np.asarray([r["voice_gold"][0] for r in train_rows])
            actors = np.asarray([r["actor"] for r in train_rows])
            folds = list(GroupKFold(n_splits=3).split(x_train, y, groups=actors))
            trials = []
            for c in (0.01, 0.1, 1.0, 10.0):
                oof = np.empty(len(y), dtype=object)
                for tr, held in folds:
                    model = make_pipeline(StandardScaler(), LogisticRegression(
                        C=c, class_weight="balanced", max_iter=5000, random_state=20261002))
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ConvergenceWarning)
                        model.fit(x_train[tr], y[tr])
                    oof[held] = model.predict(x_train[held])
                cv = summarize([[v] for v in y], list(oof))
                trials.append({"C": c, "cv_macro_f1": cv["macro_f1_unique"]})
            best_c = max(trials, key=lambda t: t["cv_macro_f1"])["C"]
            model = make_pipeline(StandardScaler(), LogisticRegression(
                C=best_c, class_weight="balanced", max_iter=5000, random_state=20261002))
            model.fit(x_train, y)
            preds = {s: model.predict(load_cache(root, name, by_split[s])[0]).tolist()
                     for s in ("validation", "fusion_train")}
            entry["head"] = evaluate(preds)
            entry["head_cv"] = {"trials": trials, "selected_C": best_c}
        report["results"][name] = entry

    # Screens against today's served label and against today's embedding head.
    references = {}
    if "speechbrain" in report["results"]:
        references["served_speechbrain_4class"] = report["results"]["speechbrain"]["zero_shot"]
        if "head" in report["results"]["speechbrain"]:
            references["speechbrain_head"] = report["results"]["speechbrain"]["head"]
    for name, entry in report["results"].items():
        for mode in ("zero_shot", "head"):
            if mode not in entry:
                continue
            entry[mode + "_screens"] = {
                ref: {s: screen_v2(entry[mode][s], base[s]) for s in ("validation", "fusion_train")}
                for ref, base in references.items()}
    save_json(output, report)
    print_table(report)
    return report


def print_table(report):
    print(f"\n{'model':<12} {'mode':<10} {'val acc':>8} {'val F1':>7} {'sad rec':>8} "
          f"{'ft acc':>7} {'ft F1':>6}  passes v2 vs served / vs SB head (val, fusion_train)")
    for name, entry in report["results"].items():
        for mode in ("zero_shot", "head"):
            if mode not in entry:
                continue
            v, f = entry[mode]["validation"], entry[mode]["fusion_train"]
            screens = entry.get(mode + "_screens", {})
            verdict = " / ".join(
                f"{'Y' if s['validation']['passes'] else 'n'}{'Y' if s['fusion_train']['passes'] else 'n'}"
                for s in screens.values())
            print(f"{name:<12} {mode:<10} {v['accuracy_unique']:>8.3f} {v['macro_f1_unique']:>7.3f} "
                  f"{v['recall_unique']['sad']:>8.3f} {f['accuracy_unique']:>7.3f} "
                  f"{f['macro_f1_unique']:>6.3f}  {verdict}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["prepare", "fetch", "extract", "score"])
    parser.add_argument("--root", type=Path, default=Path("data/voice_bakeoff"))
    parser.add_argument("--model", choices=list(MODELS))
    parser.add_argument("--limit", type=int, default=0, help="extract: first N clips only (smoke test)")
    parser.add_argument("--output", type=Path, default=Path("docs/evaluation/voice_bakeoff.json"))
    args = parser.parse_args()
    if args.step == "prepare":
        prepare(args.root)
    elif args.step == "fetch":
        fetch(args.root)
    elif args.step == "extract":
        if not args.model:
            parser.error("extract needs --model")
        extract(args.root, args.model, args.limit)
    else:
        score(args.root, args.output)


if __name__ == "__main__":
    main()
