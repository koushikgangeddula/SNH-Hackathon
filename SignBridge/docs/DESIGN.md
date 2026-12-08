# Product and architecture decision record · v0.1
**Problem.** At a campus reception desk a visitor and staff member share a phone. A plausible wrong word can commit the visitor to an unintended request. A useful first product shows evidence, recovers from dropped sensors and lets the sender edit and approve the turn. The primary beneficiary is the person authoring the message; the staff member reads or hears confirmed text. Validate desirability with Deaf ISL users before extrapolating to public services.

**Acceptance criteria.** No sensor permission on load. Restrict each capture to an explicit turn. Show missing channels, latency, route and uncertain results. A detected contradiction leads to clarification. Never speak an unconfirmed interpretation. Keep history optional and deletable. Typed communication must remain possible in an already-open page when disconnected. Future physical-device targets: completed turn p95 under 2.5 s including capture, at least 90% precision among accepted suggestions on a frozen participant-held-out test, and zero unconfirmed speech events. Targets are provisional.

**Delivery sequence.** (1) License/access and split audit. (2) Independent audio/vision engines, feature schemas, codecs and deterministic model exports. (3) Replayable capture-quality and routing contracts. (4) End-to-end mobile web UI and local text fallback. (5) Fault injection, calibration and latency comparisons. (6) Review with Deaf participants, then native packaging if device testing warrants it. Dependencies: training requires attributed data and frozen groups; fusion requires compatible labels within a turn; physical measurements require a handset.

**Initial implementation architecture.** Mobile web capture, a self-hosted FastAPI inference process and local browser history. A phone can send a short capture to a trusted workstation on the same network. Clock alignment uses elapsed milliseconds from one browser capture; the phone IMU is a reliability signal. Backend inference makes the actual algorithms and raw inputs testable. No cloud API keys. Browser-native UI avoids an unverified Android binary. This is an initial architecture for an empty workspace. Full offline ML inference and native Flutter are future deployment options.

```mermaid
flowchart TD
 U["Sender begins one turn"] --> C[Camera burst]
 U --> A[Microphone window]
 U --> M[Device motion]
 C --> V[Hand landmarks and pose]
 A --> K[Keyword specialist]
 M --> R[Budget and reliability]
 R --> V
 R --> K
 V --> G[Evidence fusion]
 K --> G
 V --> T[Short gap tracker]
 T --> D[Diagnostics]
 G --> Q{Sufficient agreement?}
 Q -->|Yes| E[Editable suggestion]
 Q -->|No| H[Clarify or type]
 E --> S[Confirm turn]
 H --> S
 S --> L[Optional history and speech]
```

**Trust boundary.** The mobile browser shares only the selected capture with the configured same-origin service. A workstation operator is inside that boundary. Production authentication, device enrollment, encrypted deployment and deletion policy are deployment work. No central transcript database is required for a shared-phone demonstration. A high frame rate socket offers little benefit for bounded turns; a single typed request simplifies consent, cancellation and replay.

**Initial vocabulary.** A product-defined thumb up, thumb down and open palm select yes, no and stop respectively. Show this agreement before capture. Spoken English keywords use the same label space. ISL recognition has a separate vocabulary and data requirements; never rebrand these shortcuts as ISL. Independent channels are opt-in and the combined turn is for redundant expressions by one sender. General transcription and automatic language detection require a separate engine and evaluation.
