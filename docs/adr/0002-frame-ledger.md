# 0002: Every frame ends in exactly one bucket

- Status: accepted
- Date: 2026-12-03

## Context

A counting pipeline that silently drops 15% of its frames still reports a confident number. Throughput and latency figures alone cannot tell "the camera was down" from "we fell behind" from "we chose not to look".

## Decision

Every frame a camera sends is accounted for in exactly one of: `processed`, `skipped` (on purpose: sampling, scheduling), `dropped_queue`, `dropped_stale`, `lost_upstream` (PTS gaps, outages, undecodable frames after a reconnect). Latency and staleness are measured from capture time (PTS mapped onto the camera's live edge), not decode time. The same metric names are exported by the bench pipeline and the DeepStream app.

## Alternatives considered

- **Throughput counters only.** Cheap, but cannot attribute a loss to a cause.
- **Per-frame tracing.** Complete, but too heavy at 750 frames/s to run in production.

## Consequences

- The soak harness can classify every lost frame as explained by a scheduled fault or unexplained, and the unexplained count is the number that must be zero.
- The ledger has caught three bugs in this repository: a replay rig that froze timestamps, frames before a keyframe that were not counted, and the same frames being counted on first connect when they predate the session.
- Every new drop path must charge the ledger, or the invariant breaks; tests pin the invariant.
