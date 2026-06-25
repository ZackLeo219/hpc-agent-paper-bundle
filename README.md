# HPC Agent Paper Artifact

Included:

- Experiment code, scoring code, task definitions, and launch scripts.
- Paper-section-aligned aggregate reports under `data/`.
- Deployment-firing aggregate counts with absolute dates masked.


This is the conservative public-safe bundle. It supports aggregate-level
inspection of the values reported in the paper, but it is not the full raw-trace
artifact.

Raw traces, event streams, LLM logs, and per-run directories are excluded to
protect participant privacy and cluster security. SQL snapshots,
candidate-level deployment rows, and exact trial dates are excluded under
institutional data-governance requirements.
