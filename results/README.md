# Results

This directory contains **only outputs of real executions**.

- `experiments/<timestamp>-<label>/` — one directory per run, containing
  `config.yaml`, `scores.jsonl`, `metrics.json`, `manifest.json`, and any
  figures. Runs are never silently overwritten; re-running creates a new
  timestamped directory.
- `figures/` — generated plots referenced by reports.
- `tables/` — generated summary tables.

Smoke tests are labelled `smoke_test: true` in their manifest and are not
scientific results. If no genuine model experiment has been run yet, this
directory may contain only smoke-test output or be empty — see
`docs/research_log.md` for the authoritative status.
