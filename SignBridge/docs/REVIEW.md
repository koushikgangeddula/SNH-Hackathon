# Strict technical review and demo
These are engineering-review judgments from the builder. SpectoV has neither reviewed nor scored this release.

| Dimension | /10 | Reason |
|---|---:|---|
| Problem relevance | 8 | Accessibility and missing sensors give a concrete shared-phone task. No direct user research yet. |
| Innovation | 6 | Provenance-labeled wrist estimation, explicit consent and contradiction handling form a coherent interaction. Estimator and fusion algorithms are conventional. |
| Technical depth | 7 | Temporal features, calibration, disjoint groups, cost-constrained routing, controlled failure injection and a transfer test. |
| AI/ML implementation | 6 | Real training and real serving. Three-group visual corpus slice, zero recall on one class, and zero accepted suggestions in the held-out end-to-end ISL replay. |
| Research quality | 7 | Primary sources, licensed acquisition, artifact checksums, literature limitations, and comparison with a real accessibility product. |
| Architecture | 7 | Clear responsibilities and API contract; shared host and serialized recognition limit throughput and offline capability. |
| Working implementation | 7 | Verified actual model to browser workflow; no Android-device sign-off. |
| Real-world applicability | 4 | Unknown field performance, vocabulary mismatch, unreliable negatives and no community validation. |
| Evaluation | 6 | Cross-signer evidence and repeatable ablations. Synthetic pairing, tiny ISL test and only one noise condition limit conclusions. |
| Reliability and robustness | 6 | Visible faults, abstention and reacquisition. Heuristic reliability, weak cross-domain uncertainty and limited handset evidence. |
| User experience | 6 | Approve/edit/speak flow, large text, plain labels and evidence trace. No screen reader or Deaf-user study. |
| Presentation and documentation | 8 | Reviewer can run the release, inspect its failure cases and reproduce the saved reports. |

**Overall 6.5/10** (78/120). The strongest internship discussion is the experiment that changed the interpretation of reconstruction performance. A successful centroid benchmark did not transfer to signer wrists. That distinction is more informative than a single accuracy number.

## A four-minute technical demo
1. **0:00–0:35** Start with a reception-desk scenario. Choose the recording replay. Explain that its expected label is known and inference runs live. Confirm and edit the returned text.
2. **0:35–1:25** On a device with camera permission, choose camera shortcuts, agree on the displayed meanings, and hold a thumb up. Open the decision trace. Show sensor quality and the actual processing path.
3. **1:25–2:15** Enable the deliberate camera gap under Preferences. Repeat the turn. Compare filled observations with inferred rings, then show the returning observation. A recognizable word is never manufactured by the tracker. With a physically moving phone the extrapolation can be suppressed.
4. **2:15–3:00** Choose same-sender combined mode. A thumb up and spoken “no” should request clarification if both are recognized. Show results/experiments.json for the verified replay if live inputs are too weak. Type the intended message. Do not silently substitute the recorded evidence for live behavior.
5. **3:00–4:00** Open the evaluation plot and sign confusion matrix. State the size of the held-out sign group, the friend failure and all 12 API abstentions. Explain why error recovery needs a new participant-held-out test. If handset hardware is unavailable present the recorded fault traces and desktop rehearsal with those labels.

## Interview answers
**What is your engineering contribution?** “I can show where evidence enters, what can be reconstructed and who authorizes the output. The router decides which eligible specialists to pay for on this turn; the fusion policy checks disagreement and can abstain.” Distinguish your own team's work from the supplied implementation and credit upstream model authors.
  
**Why does the IMU matter?** A rotating or accelerating phone changes the camera coordinate frame. We use the IMU to discount visual reliability and suppress an unsafe position estimate. It does not measure the person's fingers.

**Why use three isolated ISL words?** The actual signer grouping is sparse and anonymous filenames are unsafe for a disjoint test. A small, inspectable baseline exposes which classes fail. Switch to additional vocabulary only when its signer repetitions and negative examples support evaluation.

**What would a reviewer challenge?** Independent audio and sign corpora provide no paired semantic supervision; a constructed “yes” example verifies control flow only. Weighted scores are partly heuristic, a reference radius can be miscalibrated, and the UI depends on a local host for ML. An English browser dictation provider does not demonstrate an internally developed transcription model.

## Milestones after this release
| Priority | Dependency and work | Acceptance evidence |
|---|---|---|
| 1. Co-design | Work with Deaf ISL users and a qualified interpreter; identify 5–10 useful campus interactions and consent to recording scope | Participant-approved vocabulary, variants, interface and correction outcomes |
| 2. Dataset | Collect repeated opt-in clips across phones, environments and signers; balance unknowns, gestures, face/body cues and interruptions | Participant-level split registry, train-only augmentation, new untouched test set |
| 3. Temporal baselines | Compare current exemplar method with GRU and lightweight TCN under the same split; train a coverage-aware rejector | Per-class scores, subgroup errors, risk–coverage curves, confidence intervals |
| 4. Fault and uncertainty | Learn per-device observation noise, evaluate hold/velocity/state-space alternatives, expire intervals under shift | Masked wrist accuracy and error-band coverage on new users and variable sampling |
| 5. Phone deployment | Profile on Android, compare edge vs local host and assess TalkBack | p50/p95 capture-to-display, memory, battery, consent failures and task completion |

## Release checklist
**Executed:** archive verification; temporal sign and keyword training; calibration; model export; wrist reconstruction; real camera-image and WAV inference; adaptive policy; negative and contradiction replays; executable REST API; mobile-browser interaction; unit and integration tests; benchmark charts; review deck.
  
**Partial:** mobile implementation is a browser client; inference runs on a local host. IMU acquisition and motion gates exist and logical tests are available; physical phone behavior is unverified. General dictation and speech playback depend on browser capabilities. User corrections update confirmed text but do not retrain models. Reliability metrics cover selected fault fixtures.

**Pending:** continuous ISL, body/face grammar modeling, user study, long-term reference resolution, reliable missing-word reconstruction, public deployment controls, native package, handset compute/power profile and validated production accuracy.
