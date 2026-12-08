# Technical handover

## Components and data flow
| Boundary | Incoming | Transformation | Outgoing / retention |
|---|---|---|---|
| Browser, one sender | User-selected camera, mic, motion | Record up to 12 JPEGs and 1 s PCM16; monotonic times relative to burst start; accelerometer and rotation magnitudes | One bounded JSON request. Release tracks in finally. No raw recording stored by app. |
| Camera specialist | JPEG sequence | CPU MediaPipe palm/landmark network, gesture head or temporal two-hand classifier | Per-label scores, coverage, left/right wrists. Multiple hands abstain in shortcut mode; legitimate two-hand ISL is allowed. |
| Audio specialist | 16,000 mono samples | 25 ms Hann frames, 10 ms step, 512 FFT, 32 mel bands, log energies, pooled time bins and 1-hidden-layer MLP | P(yes/no/stop/other), validation temperature; no speaker embeddings. |
| Device motion | Browser acceleration without gravity and rotation rate | Clip both magnitudes, take max of acceleration/9 and rotation/150, then median over burst | Device instability score; high motion suppresses extrapolation. Missing IMU stays explicitly unavailable. No arm-mounted measurements. |
| Health and scheduling | Brightness, contrast, motion, amplitude contrast and clipping, budget and past timings | Enumerate feasible single and two-sensor paths; score their information and estimated cost | Selected engine names and per-engine wall time. No cloud dependency for hosted engines. |
| Fusion | Same-turn predictions and current qualities | Suppress poor-quality inputs, flag credible disagreements, combine distributions and check threshold/margin | Editable suggestion or explanation. Absent evidence cannot enter the mixture. |
| Conversation | Confirmed text or explicit correction | Persist only on opt-in; optional read-aloud after confirmation | Current browser session; delete clears the saved history. |

### Routing details
For candidate route R maximize the sum of quality × configured fidelity over its engines minus 0.28 × predicted cost / budget. Unique engines per modality, predicted cost at most the budget, and inclusion of every available modality with quality at least .40 are hard constraints. An empty feasible set requests clarification. Initial cost priors are 2 and 3 ms for audio and 30 ms per image. After an engine executes, update its estimate with 20% newly measured duration. Cost is a scheduling estimate, not a deadline guarantee. The request includes a configurable budget; the UI uses the 1,200 ms default. Reusing weights across devices requires measurement. CPU-only inference is serialized for MediaPipe safety; queued requests add latency.

Camera quality averages the minimum of normalized luminance, global contrast and 1 per frame, then discounts unstable device motion. Audio reliability uses amplitude contrast across 20 blocks, peak block RMS and clipping rate. These heuristics cannot identify every noisy environment or distinguish an obstructing textured object from a valid scene. Local speech level control and noise suppression are browser-dependent. Unknown is a model category, not proof that a gesture is outside all supported classes.

For retained sources with quality ≥.35, the mixture is the sum of quality-weighted probabilities divided by total quality. Two sources with different top labels, score ≥.55 and quality ≥.40 force clarification, including credible “unknown”. For a suggestion the top label must be supported, mixture margin ≥.18 and mixture score × best quality ≥.55. Thresholds are engineering settings, not learned probabilities. A sensor failure in an executing specialist requests clarification. No generative model fills missing words.

### Missing wrist state
Fit a damped constant-velocity predictor from two successive observed wrist positions. Predict up to three missing samples and 450 ms of age, provided timing and motion are suitable. Use the empirical validation 90th-percentile radial error as a reference envelope. Expire old state, record the deviation at reacquisition when defined, and reset velocity. Predictions never enter the semantic classifier. Hand slots use MediaPipe handedness; identity switches are a failure mode. A missing IMU cannot veto motion, so a still-phone assumption is implicit in that case. Two synchronized live records have jitter; the model uses elapsed-time ratios and rejects large gaps.

## Component and state diagrams
```mermaid
flowchart TD
 C[Validated burst] --> P[Compute sensor quality]
 P --> O[Enumerate feasible routes]
 O --> V[Observed hand geometry]
 O --> A[Calibrated keyword scores]
 V --> W{Wrist present?}
 W -->|Yes| R[Reset on recovery]
 W -->|No| E[Bounded position estimate]
 V --> F[Same-turn late fusion]
 A --> F
 E --> X[Observation and estimate trace]
 R --> X
 F --> Y[Suggestion or clarification]
```

```mermaid
stateDiagram-v2
 [*] --> Draft
 Draft --> Capturing
 Capturing --> Review: sufficient evidence
 Capturing --> Draft: abstention or transport fault
 Review --> Draft: user edits
 Review --> Confirmed: confirm
 Draft --> Confirmed: confirm typed text
 Confirmed --> Draft: correct
 Confirmed --> Spoken: explicit playback
```

## API and storage schema
GET /api/health reports loaded engine keys and per-engine failures. POST /api/turn accepts a single capture. See openapi.json for machine-readable field limits and types; /docs is interactive. Invalid media or nonmonotonic timestamps return HTTP 422. The app does not log request bodies. Reverse proxies must enforce a body limit before JSON parsing (e.g. 3 MiB). Concurrent traffic and untrusted public hosting were outside the pilot.

| Local key | Schema | Lifetime |
|---|---|---|
| sb-prefs | seen, large, save, motion, drop booleans | Browser-local preferences |
| sb-turns | Array of {text, at: ISO-8601, source: confirmed suggestion / user text / correction} | Memory by default; localStorage with consent |
| Model and experiment records | Version, file digest, training split, reports and JSONL trials in repository | Read-only release artifacts |

There is no server conversation database. The current UI stores only the latest corrected text. Prior-turn entity/reference resolution, separate speaker identities, encrypted history and a versioned audit trail require design and user testing.

## Data and model cards
**ISL.** Source: Sasidharan and coauthors, Amrita SLR v1 (2025), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [dataset](https://doi.org/10.17632/dtg9s785v8.1). We derived de-duplicated hand features and compact classifier weights. Dataset landing page reports 50 classes; the downloaded ZIP has 49 distinct class folders with 978 video members under the inspected extensions. Use the manifest, not the advertised total, for this experiment. SHA-256 in tools/fetch.py matches the publisher checksum. Three distinct filename prefixes identify groups, one per partition; no independent participant roster verification. Unnamed clips are excluded. Known words: help, hello, friend. Distractors differ by split: bird, cat, fish. Training 12 clips, validation 11, test 12. Treating one held-out person's examples as 12 independent users would grossly overstate evidence.

Twelve evenly spaced frames per clip; two 46-value hand slots each contain presence, wrist xy, palm scale and wrist-relative, palm-scaled xy for 21 points. Missing slots are zeros. Concatenate four ordered temporal means and end-minus-start features. Score by the mean distance to two closest training examples per class, exponentiate negative distances with temperature .12, and reject above validation-selected radius. No label-preserving mirror or reversal was assumed. Output NPZ contains arrays only (no pickle). Limits include varying handedness, staging, signing speed, input framing, identity switches, facial grammar and very few examples. The public metric uses model argmax after radius rejection. Live fusion adds an abstention threshold.

**Audio.** Pete Warden and contributors, Speech Commands; TensorFlow mini ZIP, CC BY 4.0. All 8,000 archive clips across eight words. Train on yes/no/stop and one pooled category for down/go/left/right/up. Silence and truly unseen words need separate tests. SHA-256 speaker prefix modulo 100 partitions into train/validation/test. Fit standardization and MLPs on train only, fit scalar temperature on validation, evaluate once per exported model. Fast has 6 time bins and 24 hidden units. Full has 12 bins and 80 hidden units. Seed 19, 65 epochs; both reached the iteration cap. English commands only. Browser dictation is a separate optional provider with its own permissions, language support and privacy behavior. Language ID is pending. The included “yes” replay is a test-set teaching example and cannot be used for future tuning without changing the evaluation protocol.

**Tracking.** Dias and collaborators' UCI Libras Movement corpus, [resource and author attribution](https://doi.org/10.24432/C5GC82), CC BY 4.0. Derivative gain and reference radius only. Use the main 360-row file, never aggregate its overlapping subset files. Split within class by clip index modulo six (240 fit, 60 calibration, 60 test). Person-level independence is unverified. Separate ISL tracker parameters are fit on Amrita train wrists and calibrated on its validation group. The target-domain analysis followed discovery of a transfer failure; commission a fresh independent test before deployment.

**Pretrained vision.** MediaPipe Gesture Recognizer float16 v1, authored by Google/MediaPipe, unmodified task bundle; [task documentation](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer), [model card and license](https://huggingface.co/litert-community/MediaPipe-GestureRecognizer). Apache-2.0 text included. Source image for controlled composite replays is fetched separately. No FDMSE or iSign data is distributed.
