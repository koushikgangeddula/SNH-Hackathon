# Evaluation and failure report
All reported measurements below come from executed code. These are three distinct populations: natural held-out clips, controlled fault replays, and one headless Chromium browser. Counts of repetitions are not counts of people. App latency includes capture in the UI; server timing starts before decoding and excludes transport. The repeated timings below are server-side.

## Eight controlled questions
| # | Hypothesis and baseline | Procedure and actual outcome | Interpretation |
|---|---|---|---|
| 1. Adaptive vs fixed | Avoiding a failed camera should save compute while retaining an agreed spoken word. Baseline always runs camera + full audio, then identical fusion. | Repeat a six-black-frame plus real spoken “yes” capture 20 times per policy, alternate ordering. Both recovered “yes” 20/20. Median server latency 11.5 ms adaptive and 75.8 ms fixed; p95 20.6 and 93.9 ms. | A measured scheduling benefit for this outage. Repetitions of one clip cannot establish population accuracy or universal speedup. |
| 2. Modality ablation | Redundant channels should retain the shared intent when one disappears. | A real thumb-up photo repeated over six frames, one independently recorded held-out “yes”, and an explicit same-meaning composite all produced “yes”. Scores .728, .754, .741. | One constructed pair for an integration check. No claim that adding a modality raises accuracy on natural conversations. |
| 3. Camera faults | A camera failure should stop visual interpretation and permit recovery. | Fully covered lens plus speech routed to audio only. Dim-only input requested clarification. In a burst sampled at 80 ms, two masked frames produced inferred wrist records at 240 and 320 ms; the first returning frame at 400 ms was observed. | First missing sample is flagged on that sample, one 80 ms sample from last observation. Recovery spans 160 ms from first missing sample in this fixture. The landmarks were stationary; the zero reacquisition residual is uninformative about motion. |
| 4. Clean vs noisy audio | Added broadband noise should lower confidence and trigger abstention. | 20 held-out recordings per output class, same 80 files in both conditions. Add seeded Gaussian noise at 0 dB signal-to-noise before clipping. Full-model macro F1 .779 clean and .100 noisy. Production policy issued 40 suggestions clean (39 correct) and zero noisy. Noise flag detected 67/80 corrupted clips and flagged 4/80 clean, F1 .887. | An important loss of coverage. With four balanced labels, always choosing unknown still yields macro F1 .100. Everyday competing speakers, reverb and traffic remain to be measured. |
| 5. Connectivity | Without the local host, a user can still send typed text to the shared screen. | Connected recorded-turn browser test returned the expected keyword. The browser suite interrupted the API request and disabled networking, then successfully confirmed a typed message. | Preserves communication locally. Remote ML, provider dictation and multi-device synchronization have no offline guarantee. |
| 6. Contradiction | Discordant high-quality evidence should require clarification. | Composite of the same thumb-up photo and a real held-out “no” gave a conflict and no text. A separate policy-level fixture checks disagreement directly. | Conflict is scoped to one explicit same-sender turn. A different person's reply belongs in a new turn. |
| 7. Low confidence and unknown | An ambiguous distribution, missing hands or silence should produce no semantic output. | A .51/.49 injected score pair with .95 quality gave .4845 combined score and abstained. Silence and all-missing cases also abstained. The held-out distractor word fish was rejected on 3/3 ISL clips. | Policy fixture verifies decision logic; three negative ISL clips cannot characterize open-set risk. |
| 8. Model size and latency | Additional audio capacity can trade compute for accuracy. | Two MLPs, same source clips and fixed splits. Fast 24-unit and full 80-unit macro F1 .806 and .824 on 1,438 clips. Warm host p50 .54/.63 ms, p95 .92/1.03 ms, 150 predictions per model. | Model files about 41 and 240 KiB. CPU time per call .59/.67 ms in the measured run. Peak process RSS about 332 MiB for the entire benchmark; file bytes are not runtime memory. |

See experiments.json, paired.json, audio-fault-trials.jsonl and evaluation.png in results. The benign photo and spoken clips were separately sourced. The seeded noise changes the samples; no synthetic class predictions were used as measured inference. The two policy contract cases are explicitly injected probabilities.

## Classifier results and calibration
| ISL held-out filename group | Precision | Recall | F1 | Clips |
|---|---:|---:|---:|---:|
| friend | 0 | 0 | 0 | 3 |
| hello | 1.000 | .667 | .800 | 3 |
| help | 1.000 | .667 | .800 | 3 |
| unknown (fish) | .375 | 1.000 | .545 | 3 |
| Macro | .594 | .583 | .536 | 12 |

**End-to-end ISL coverage was 0/12.** All 12 held-out source clips were also decoded, resized and JPEG-compressed as browser captures, then posted to the live FastAPI handler via TestClient. Every turn requested clarification, including all nine supported-word clips. The resulting accepted precision is undefined. Median server time was 294 ms, p95 329 ms. See results/api-sign.json and reproduce with `python -m ml.api_sign_replay data/amrita.zip`. The app currently offers no demonstrated held-out ISL suggestion coverage. Frame detection, encoding, score margin and the quality gate all intervene between the classifier and user. Lowering thresholds on these 12 clips would invalidate them as a test set.

The sign model got 7/12 model-level labels correct. It missed all three friend clips. Run a new signer study before treating any of the three words as reliable in daily conversation. Models consume hand shape, relative movement and time. Free-form sentences and facial grammar are unsupported.

Full audio model precision/recall/macro F1 .869/.790/.824 on 337 held-out speakers and 1,438 clips. The full model's poorest known-class recall is “no” at .583; that matters for an accessibility tool. Test classes are imbalanced (896 unknown). Expected calibration error uses ten equal-width top-score bins; fast .0196, full .0087 after validation temperature scaling. The production quality-weighted decision score has no such calibration claim. Single-word error on the 60 supported-word subset was .283 clean and 1.000 noisy, counting any incorrect model word as a substitution. No general dictation WER was measured. A zero-suggestion condition has undefined accepted precision.

## Reconstruction transfer test
| Reference or target | One-frame hold error | One-frame estimated error | Empirical radius coverage |
|---|---:|---:|---:|
| Libras held-out centroid clips | .0285 | .0115 | 90.6% |
| Same Libras coefficients applied to held-out Amrita wrists | .0882 | .1264 | 28.9% |
| Wrist-specific fit and validation radius, same Amrita test group | .0882 | .1214 | 51.3% |

Distances are fractions of normalized image coordinates, not centimeters. Libras two- and three-frame errors also fell (.0558 → .0277 and .0826 → .0489). Across 76 eligible one-step Amrita windows the ordering reversed. Sparse samples, position noise and rapidly changing motion are plausible causes; the experiment does not isolate them. The wrist-specific follow-up reused the same development evaluation group after this failure became visible. It improved coverage but did not establish calibration. Its two- and three-step velocity gains fit to zero. Keep the envelope labeled as a reference radius and the estimate separate from recognized meaning. New signer groups and frame-rate-matched recording are a release prerequisite.

## Fault acceptance matrix
| Failure | Evidence and expected action | Remaining uncertainty |
|---|---|---|
| Camera or mic denied/unavailable | Browser catches device failure, preserves manual communication; reasons in status/trace. Explicit deny fixture plus real no-device headless path. | Manufacturer permission UI and simultaneous device acquisition on a phone |
| Obstruction, dim frames, hand outside view | Black/dim images and textured no-hand test; abstain or use opted-in healthy speech | Diverse skin tones, backlighting, patterned occluders |
| Two hands | Mirrored composite detected two hands; shortcut mode clarified. Two-hand geometry available in ISL mode. | Crowds, crossed hands and hand identity swaps |
| Unsupported or low-confidence gesture | Held-out distractor class, score-margin test; request clarification | Hundreds of unseen signs and non-sign activities |
| Noise, silence | Real clean/noisy waveform comparisons plus silence/steady amplitude fixtures | Natural noise data and device microphones |
| Network outage, timeout | Simulated transport timeout and offline typing, bounded seven-second app request timeout | Telecom handover and slow real server load |
| Model-load failure, invalid request | Empty models folder surfaced faults; invalid media, timestamps and fields return 422 | Concurrent client load, production auth and observability |
| Contradiction, motion failure | Genuine model outputs disagreed; strong motion suppressed extrapolation; missing IMU explicitly reported | Natural paired-video/audio data and actual phone IMU reliability |

## Unmeasured quantities
Real handset battery consumption, thermal throttling, continuous physical fault-detection delays, phone-to-host p95, free dictation WER, opt-in human correction rate and accessibility task completion require new observations. Scripted corrections only exercise the interface. Suggested study: recruit Deaf ISL users as paid co-designers, assign unseen signers and phones to a frozen holdout, annotate paired redundant turns separately from two-person dialogues, include background negatives and interruptions, and compare wrong commitments, coverage, corrections and completion time. Report per-signer results and clustered confidence intervals. Revisit vocabulary only after user feedback.
