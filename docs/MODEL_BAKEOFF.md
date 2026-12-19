# Model bake-off results (voice, face, speech-to-text)

Prepared for Ahmad Sheraz, 19-20 December 2026. Branch `claude/project-thread-826z5s`,
based on `dev` at c11b16f. Follows the research report of 19 December
(`/mnt/project-files/fyp2/model-research/`).

## Short answer

| Area | Best candidate | Validation result vs today | Passes protocol v2? | Recommendation |
|---|---|---|---|---|
| Face | EmotiEffLib CNN features + blendshapes, our usual head | accuracy 53.6% -> 63.4%, macro F1 0.521 -> 0.624 | validation yes; fusion_train misses by sad F1 0.009 | **strongest candidate; worth a locked test** |
| Voice | SpeechBrain + emotion2vec+ base embeddings, our usual head | accuracy 59.4% -> 67.3%, macro F1 0.304 -> 0.557 | validation yes; fusion_train fails on sadness (recall 51% -> 35%) | promising, same sadness problem as before; needs a clean check (see leakage) |
| Speech-to-text | SenseVoice-Small | WER 2.9% vs Whisper base 2.3% (laptop) and faster-whisper tiny 10.4%, about 4-5x faster than tiny | no v2 rule for ASR | **good enough to replace the live tiny model**; also gives an emotion tag |

Nothing was promoted. Serving code and models are unchanged.

## How it was measured (same rules as the locked test)

- CREMA-D, revision 1658cd3, the fixed actor splits of `training/crema.py`:
  49 train actors (4,005 clips), 12 fusion_train (984), 15 validation (1,224).
  The 15 locked **test actors were never downloaded or opened**.
- Labels: the crowd's majority *perceived* label (voice-only votes for voice, face-only votes for face), as before.
- Heads: the same StandardScaler + balanced logistic regression. C **and** the declared sad offset
  (0 to 1.5) were chosen by actor-grouped 3-fold CV on train actors only, with the same rule as
  `training/final_candidate.py` (prefer settings that pass v2 against the served model).
- Each candidate is then scored once on validation and checked with `screen_v2` against
  (a) what is served today and (b) for voice, the SpeechBrain-embedding head. fusion_train is a second check.
- Machine: cloud container, 4 CPU cores, no GPU. Several jobs ran in parallel, so the per-clip times are rough.

## Voice

| Model | Mode | Val acc | Val macro F1 | Val sad recall | fusion_train acc | fusion_train F1 | Acc vs *intended* label (report only) |
|---|---|---:|---:|---:|---:|---:|---:|
| SpeechBrain (served, 4 classes) | own output | 59.4% | 0.304 | 0.39 | 63.1% | 0.309 | 34.1% |
| SpeechBrain embedding | head | 56.4% | 0.462 | 0.34 | 57.0% | 0.445 | 39.5% |
| emotion2vec+ base | own output | 49.3% | 0.467 | 0.54 | 46.4% | 0.439 | 84.7% |
| emotion2vec+ base | head | 55.3% | 0.502 | 0.57 | 53.2% | 0.480 | 69.0% |
| emotion2vec+ large | own output | 41.9% | 0.417 | 0.54 | 41.7% | 0.427 | 83.9% |
| emotion2vec+ large | head | 55.7% | 0.492 | 0.52 | 55.8% | 0.494 | 64.8% |
| SenseVoice-Small | own output | 46.5% | 0.412 | 0.88 | 46.3% | 0.417 | 50.7% |
| **SpeechBrain + emotion2vec+ base** | head | **67.3%** | **0.557** | 0.42 | 61.7% | 0.488 | 51.4% |
| SpeechBrain + emotion2vec+ large | head | 65.7% | 0.543 | 0.36 | 63.2% | 0.503 | 49.3% |

What this shows:

1. **Neutral dominates the voice labels.** 640 of the 1,109 single-label validation clips are
   "neutral", because listeners hearing voice only often could not tell the acted emotion
   (human voice-only recognition on CREMA-D is 40.9%). A model that says "neutral" a lot gets
   high accuracy. the emotion2vec+ head finds sad, happy, disgust and fear far better than SpeechBrain
   (happy recall 0.91 vs 0.16, disgust 0.54 vs 0.00, fear 0.45 vs 0.00; angry is a little lower,
   0.73 vs 0.89) but calls fewer clips neutral, so its accuracy is lower.
2. **The combination works best.** Putting both embeddings side by side gives +7.9 points accuracy
   and almost double the macro F1 of the served model on validation, and passes v2 there.
   It fails on fusion_train only on sadness (recall 35% vs 51% for the served model), the same weakness the
   October and December voice candidates had.
3. **emotion2vec+ large is not better than base** here, and is slower.
4. **SenseVoice's emotion tag is not good enough** on its own (it calls almost everything sad).
5. **Leakage warning (important).** emotion2vec+ was fine-tuned on EmoBox academic data, and EmoBox
   includes CREMA-D with its *intended* labels. Its 84-85% zero-shot accuracy on intended labels,
   twice the human rate, strongly suggests it has seen these clips, possibly including our
   validation and test actors. So every emotion2vec+ number above may be optimistic. It can only
   be trusted after a check on audio it has never seen (our own mic recordings, or a corpus outside EmoBox).
   SenseVoice (50.7%) and SpeechBrain (34-40%) show no such sign.

## Face

| Model | Val acc | Val macro F1 | Val sad recall | fusion_train acc | fusion_train F1 | v2 vs served (val / fusion_train) |
|---|---:|---:|---:|---:|---:|---|
| Served head (52 blendshapes, mean+std) | 53.6% | 0.521 | 0.43 | 59.7% | 0.597 | reference |
| EmotiEffLib B0, own output | 53.1% | 0.505 | 0.64 | 59.4% | 0.563 | no / no |
| EmotiEffLib B0 features, our head | 62.4% | 0.611 | 0.74 | 64.1% | 0.636 | yes / no (sad F1 -0.001) |
| **EmotiEffLib B0 + blendshapes, our head** | **63.4%** | **0.624** | **0.80** | 63.1% | 0.627 | yes / no (sad F1 -0.009) |

- Model: `enet_b0_8_best_vgaf` (16 MB ONNX, Apache-2.0), on face crops cut from MediaPipe's landmarks.
  MediaPipe stays for finding the face and the blendshapes. About 0.7 s per clip for both together
  (about 12 frames) on this machine with other jobs running.
- The candidate head is the only one whose settings passed v2 in training CV. On validation it beats
  the served head by about 10 points, with better recall for every emotion (sad 0.43 -> 0.80).
  On fusion_train it is 3.4 points better in accuracy and better on sadness recall (0.74 -> 0.81),
  but sad F1 is 0.009 lower (0.478 -> 0.469) and disgust/fear recall dip slightly, and v2 does not
  allow any sad-F1 drop.
- The served head scored 53.6% here. The locked test in December gave 59.6% on other actors with
  an older MediaPipe build (this run used mediapipe 1.5.0), so compare candidates only within this table.
- AffectNet (EmotiEffLib's training data) is web photos, not CREMA-D, so leakage is not a concern here.

## Speech-to-text

| Model | Clips | WER | Median time per clip |
|---|---:|---:|---:|
| SenseVoice-Small (same pass as its emotion tag) | 30 (same clips as before) | 2.9% | 0.16 s |
| SenseVoice-Small | 1,224 validation | 3.5% | 0.16 s |
| faster-whisper tiny int8 (today's live path) | 30 | 10.4% | 0.73 s |
| faster-whisper base int8 | 30 | 8.7% | 1.13 s |
| openai-whisper base float32 (today's upload path, laptop run of Oct) | 30 | 2.3% | 4.6 s (laptop) |

The openai-whisper weights host is blocked in this session, so the upload-path number comes from the
earlier laptop report (`docs/evaluation/asr_validation.json`). References are CREMA-D's 12 scripted
sentences, not natural conversation.

## Recommendation

1. **Face: adopt EmotiEffLib + blendshapes as the next face candidate.** Decide whether the 0.009 sad-F1
   shortfall on fusion_train is acceptable (that is your call, like the voice sadness trade-off in December),
   then freeze it and score once on fresh held-out data (the CREMA-D test actors are already used).
2. **Live speech-to-text: SenseVoice-Small** is far more accurate than the live tiny model and faster;
   try it on our own recordings before switching. Keep Whisper base for uploads until then.
3. **Voice: do not switch yet.** The SpeechBrain + emotion2vec+ combination is the best result we have ever had
   on validation, but it repeats the sadness failure and its emotion2vec+ half may have seen CREMA-D.
   Next step is the existing card "Improve Voice Model & Test on Own Mic Recordings".
4. Not done in this run: the MELD three-way test (download host not checked yet) and a fresh locked test.

## Files

- Scripts: `scripts/voice_bakeoff.py`, `scripts/face_bakeoff.py`, `scripts/asr_bakeoff.py`
- Results: `docs/evaluation/voice_bakeoff.json`, `docs/evaluation/face_bakeoff.json`, `docs/evaluation/asr_bakeoff.json`
- Feature caches (not in git): `/home/user/bakeoff/data` in the cloud session.

Rerun: `python scripts/voice_bakeoff.py prepare|fetch --root DATA`, then
`extract --model speechbrain|e2v_base|e2v_large|sensevoice`, `score`; the same root works for
`face_bakeoff.py extract|score` (needs the CREMA-D videos in `DATA/VideoFlash`) and `asr_bakeoff.py`.
