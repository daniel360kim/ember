# Commit conventions

- Style: short imperative subject line (`Add barometer IIR filter config`),
  no period, ~50 chars. Body only when the *why* isn't obvious from the
  diff — hardware constraint, datasheet quirk, tradeoff considered.
- One logical change per commit. Don't bundle unrelated sensor/module
  changes together.
- Always confirm with the user before running `git commit` or `git push` —
  this repo has no auto-commit hook by design. Show a `git status`/`git
  diff` summary of what would be committed first.
- Before committing, make sure the change builds (`pio run`, see the
  `flash` skill) — don't commit code that hasn't compiled at least once.
- Flag in the commit body (or ask first) if the change touches pyro/arming
  logic — see `safety.md`.
