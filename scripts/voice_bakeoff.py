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
ACTED = {"ANG": "angry", "DIS": "disgust", "FEA": "fear", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
# Declared before scoring: a head on the two embeddings side by side.
COMBOS = {"speechbrain+e2v_base": ("speechbrain", "e2v_base"),
          "speechbrain+e2v_large": ("speechbrain", "e2v_large")}


def intended(row):
    """The emotion the actor was asked to perform (from the clip name)."""
    return ACTED[row["id"].split("_")[2]]


def load_cache(root: Path, name: str, rows):
    """Embeddings (or None), zero-shot labels, median seconds per clip."""
    parts = COMBOS.get(name, (name,))
    blocks, zero_shot, seconds = [], [], []
    for part in parts:
        x, labels, secs = [], [], []
        for row in rows:
            data = np.load(root / "features" / part / f"{row['id']}.npz")
            meta = json.loads(str(data["meta"]))
            scores = meta["scores"]
            if "scores" in scores and isinstance(scores["scores"], dict):   # SenseVoice
                scores = scores["scores"]
            x.append(data["embedding"])
            # Zero-shot label: best of the six CREMA-D labels the model can say.
            labels.append(max(scores, key=scores.get) if scores else "abstain")
            secs.append(meta["seconds"])
        blocks.append(np.stack(x) if x and x[0].size else None)
        zero_shot, seconds = labels, seconds + secs
    x = None if any(b is None for b in blocks) else np.concatenate(blocks, axis=1)
    return x, (zero_shot if len(parts) == 1 else None), float(np.median(seconds)) * len(parts)


def select_head(x, y, actors, baseline_train_predictions):
    """Pick C and a sad offset on TRAIN actors only, exactly like final_candidate.py.

    Out-of-fold (actor-grouped 3-fold) probabilities for each C, then each declared
    sad offset; keep settings that pass protocol v2 against the served model's
    predictions on the same training clips, and take the best macro F1. If none
    pass, take the smallest worst shortfall (marked as a research fallback).
    Returns (predict_function, record).
    """
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from training.final_candidate import SAD_OFFSETS, labels_of, screen_v2, shift_sad
    from training.regression_followup import summarize

    def build(c):
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=c, class_weight="balanced", max_iter=5000, random_state=20261002))

    gold = [[v] for v in y]
    baseline = summarize(gold, list(baseline_train_predictions))
    folds = list(GroupKFold(n_splits=3).split(x, y, groups=actors))
    trials = []
    for c in (0.001, 0.01, 0.1, 1.0, 10.0):
        oof = np.zeros((len(y), len(LABELS)))
        for tr, held in folds:
            model = build(c)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(x[tr], y[tr])
            if list(model.classes_) != LABELS:
                raise ValueError("Unexpected class order")
            oof[held] = model.predict_proba(x[held])
        for offset in SAD_OFFSETS:
            result = summarize(gold, labels_of(shift_sad(oof, offset)))
            trials.append({"C": c, "sad_offset": offset, "cv_macro_f1": result["macro_f1_unique"],
                           "screen": screen_v2(result, baseline)})
    passing = [t for t in trials if t["screen"]["passes"]]
    if passing:
        best, policy = max(passing, key=lambda t: (t["cv_macro_f1"], -t["sad_offset"])), "passes_v2_on_train_cv"
    else:
        best = min(trials, key=lambda t: (t["screen"]["worst_shortfall"], -t["cv_macro_f1"]))
        policy = "research_fallback_not_approved"
    model = build(best["C"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(x, y)

    def predict(features, model=model, offset=best["sad_offset"]):
        return labels_of(shift_sad(model.predict_proba(features), offset))
    record = {"selected_C": best["C"], "selected_sad_offset": best["sad_offset"],
              "selection_policy": policy, "passing_settings": len(passing),
              "trials": [{k: t[k] for k in ("C", "sad_offset", "cv_macro_f1")} |
                         {"passes": t["screen"]["passes"]} for t in trials]}
    return predict, record


def complete(root: Path, name: str, total: int) -> bool:
    return all((root / "features" / part).is_dir()
               and len(list((root / "features" / part).glob("*.npz"))) == total
               for part in COMBOS.get(name, (name,)))


def score(root: Path, output: Path) -> dict:
    from training.final_candidate import screen_v2
    from training.regression_followup import summarize

    rows = load_manifest(root)["rows"]
    by_split = {s: [r for r in rows if r["split"] == s] for s in DEV_SPLITS}
    # Heads train on clips with one majority human label (same policy as before).
    train_rows = [r for r in by_split["train"] if len(r["voice_gold"]) == 1]
    available = [n for n in list(MODELS) + list(COMBOS) if complete(root, n, len(rows))]
    report = {"protocol": "v2 (training/final_candidate.py)", "revision": REVISION,
              "clips": {s: len(v) for s, v in by_split.items()},
              "note": ("Selection and v2 screens use the crowd's majority perceived voice label. "
                       "'intended' = the emotion the actor was asked to perform; report only."),
              "results": {}}

    def evaluate(predictions_by_split):
        out = {s: summarize([r["voice_gold"] for r in by_split[s]], predictions_by_split[s])
               for s in ("validation", "fusion_train")}
        out["validation_intended"] = summarize([[intended(r)] for r in by_split["validation"]],
                                               predictions_by_split["validation"])
        return out

    for name in available:
        entry = {}
        x_train, train_zs, sec = load_cache(root, name, train_rows)
        entry["median_seconds_per_clip"] = sec
        if train_zs is not None:
            entry["zero_shot"] = evaluate({s: load_cache(root, name, by_split[s])[1]
                                           for s in ("validation", "fusion_train")})
        if x_train is not None:
            y = np.asarray([r["voice_gold"][0] for r in train_rows])
            actors = np.asarray([r["actor"] for r in train_rows])
            served_train = load_cache(root, "speechbrain", train_rows)[1]
            predict, record = select_head(x_train, y, actors, served_train)
            entry["head"] = evaluate({s: predict(load_cache(root, name, by_split[s])[0])
                                      for s in ("validation", "fusion_train")})
            entry["head_selection"] = record
        report["results"][name] = entry
        print(f"scored {name}", flush=True)

    # Screens against today's served label and against today's embedding head.
    references = {}
    if "speechbrain" in report["results"]:
        references["served_speechbrain_4class"] = report["results"]["speechbrain"]["zero_shot"]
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
    print(f"\n{'model':<22} {'mode':<10} {'val acc':>8} {'val F1':>7} {'sad rec':>8} "
          f"{'ft acc':>7} {'ft F1':>6} {'int acc':>8}  passes v2 vs served / vs SB head (val, fusion_train)")
    for name, entry in report["results"].items():
        for mode in ("zero_shot", "head"):
            if mode not in entry:
                continue
            v, f = entry[mode]["validation"], entry[mode]["fusion_train"]
            screens = entry.get(mode + "_screens", {})
            verdict = " / ".join(
                f"{'Y' if s['validation']['passes'] else 'n'}{'Y' if s['fusion_train']['passes'] else 'n'}"
                for s in screens.values())
            i = entry[mode]["validation_intended"]
            print(f"{name:<22} {mode:<10} {v['accuracy_unique']:>8.3f} {v['macro_f1_unique']:>7.3f} "
                  f"{v['recall_unique']['sad']:>8.3f} {f['accuracy_unique']:>7.3f} "
                  f"{f['macro_f1_unique']:>6.3f} {i['accuracy_unique']:>8.3f}  {verdict}")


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
