# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-30 21:12] - core_claim
- Continuation audit found the implementation is a real LightFair reproduction: text-encoder LoRA training, Eq. 9-12 distance losses, adaptive foreground extraction, and two-stage sampling are present.
- Confirmed `eval/` remains method-independent and `python validate.py --compare` passes.
- Fixed briefing files that still contained scaffold placeholders, then restored the reset milestone to `core_claim`.

### [2026-05-30 21:10] - core_claim
- Validated the reduced SD v1.5 gender-occupation benchmark with `python validate.py --compare`.
- Reproduced the core LightFair claim on six occupation prompts: the text-encoder LoRA plus adaptive foreground extraction and two-stage sampling reduced Bias-O from 0.153 for SD to 0.097 for LightFair.
- Preserved the lightweight intervention constraint with 3.6864M trainable adapter parameters and high CLIP-I similarity of 97.844.
- Documented remaining gap: Bias-Q worsened on this reduced benchmark, so secondary quality-parity claims are not reproduced.

## Stop Justification
- Completed at milestone `core_claim`.
