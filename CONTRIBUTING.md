# Contributing

## Setup

```bash
make install        # venv, editable install with all extras, git hooks
make check          # ruff, mypy, unit tests: what CI runs first
make test-integration   # real MediaMTX and camera processes (needs mediamtx and ffmpeg)
```

## Conventions

- Python 3.10+, formatted and linted by ruff (line length 120), type-checked by mypy. CI fails on any finding.
- Library code logs through `logging`; only `turnstile/cli` prints.
- Frames are accounted for: any new path that drops, skips or loses a frame charges the ledger (ADR 0002), and a test pins it.
- A measured claim in the docs names the command that reproduces it.
- Design changes that alter a recorded decision get a new ADR in `docs/adr/` (copy `0000-template.md`).

## Tests

- Unit tests (`tests/`, default `pytest`) run in about a second and need no network or binaries.
- `@pytest.mark.integration` tests start real processes; they are skipped automatically where `mediamtx` or `ffmpeg` is missing.
- Tests describe behaviour (`test_a_cut_link_is_charged_as_lost_and_recovers`), not functions.

## Commits

Short imperative subject (≤ 72 characters), a body only when it adds the why, one logical change per commit.
