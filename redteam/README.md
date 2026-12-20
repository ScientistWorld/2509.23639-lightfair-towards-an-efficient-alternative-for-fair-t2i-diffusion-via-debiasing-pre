# Red-team and hardening material

- `hardening/` is the current material: the analysis tools and the
  variant/shortcut builders for the final gym.
  - `build_variants.py` builds the variants and shortcuts.
  - `analyze.py` computes the rank, the spreads and the paired bootstrap.
  - `driver*.sh` are the staged job drivers.
  - `summary_test.{json,md}` holds the results.

  `HARDENING.md` reports what these show.
- All other directories here are the audit of the **earlier** gym design (in
  that design, methods wrote their own images and `generated.jsonl`). They
  back the before-numbers in `REDTEAM.md`. They do not run against the
  current evaluator, which only accepts a text-encoder submission.
