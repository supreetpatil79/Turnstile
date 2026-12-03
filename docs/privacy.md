# Privacy

FloorSense counts people; it does not identify them. The design keeps it that way by construction, not by policy alone.

## What the system holds, and for how long

| Data | Where | Kept |
|---|---|---|
| Video (main and sub streams) | the building's recorder, as today | the building's existing retention |
| Decoded frames | GPU memory, inside the pipeline | milliseconds |
| Person detections and tracks | pipeline memory | while the person is in view, plus the fusion window (minutes) |
| Floor positions with per-camera track numbers | optional track log, on site | for scoring and audits only; off by default |
| Appearance features (ReID) | pipeline memory | the fusion window; never written to disk, never sent off site |
| 15-minute reports | on site, then uplink | aggregates only: counts per door, occupancy, queue length and wait |

There is no face recognition, no face crops, no stored appearance gallery and no identity that survives past the fusion window. A person seen on Monday and again on Tuesday is two unrelated visits.

## What leaves the building

Aggregates per 15-minute window (~13 MB/day for 30 cameras). Never video, frames, crops, tracks or appearance features. If a safety-alert clip ever has to leave the building, it should be cut from the substream, have faces blurred on site before upload, and carry its own retention period. Alert clips are not implemented yet; this is the rule they will follow.

## Rules to check per site

Not legal advice; each deployment needs the building's own counsel. The relevant regimes for the current markets:

- **India**: the Digital Personal Data Protection Act, 2023 and its Rules. CCTV images of people are personal data; aggregated counts are not. Notice (signage), purpose limitation and retention limits apply to the video the building already records.
- **Thailand**: the Personal Data Protection Act B.E. 2562 (2019) and the regulator's CCTV guidance.
- **UAE**: the federal Personal Data Protection Law and emirate-level CCTV regulations.

The common thread: process on site, minimise what is kept, aggregate before anything leaves, and make retention explicit. FloorSense's job is to add nothing to the building's privacy footprint beyond the counts themselves.
