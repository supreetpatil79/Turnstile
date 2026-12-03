# 0004: Cross-camera identity

- Status: accepted
- Date: 2026-12-03

## Context

With overlapping cameras, counting per camera over-counted footfall by 71%. Two bugs in the first fusion design caused most remaining double counts: cameras that picked up the same person in the same tick each created an identity, and a single one-to-one assignment across all cameras made the second camera's track compete with the first for the same identity.

## Decision

Local tracks are fused on the floor plane (per-camera homographies). New local tracks bind to existing identities one-to-one within a camera and many-to-one across cameras; simultaneous births in different cameras are clustered before identities are created; identities seen together by disjoint cameras for 8 ticks are merged. Gap linking across blind spots requires reachability at walking speed and, in ReID mode, appearance agreement. Production starts with position-only fusion; ReID is added for unique-visitor and dwell metrics.

## Alternatives considered

- **Global Hungarian across all cameras.** Simpler; produced duplicate identities at every doorway covered by two cameras.
- **ReID-first matching.** Best identity purity in simulation (HOTA 0.464 vs 0.395) but not better on footfall, and it adds a model to deploy and calibrate.

## Consequences

- Footfall error +8% over an hour with a rush, +1-5% in normal traffic, in simulation; error grows with crowding at doorways.
- Identity quality is reported in standard metrics (HOTA, IDF1, MOTA) so it can be compared with published trackers.
