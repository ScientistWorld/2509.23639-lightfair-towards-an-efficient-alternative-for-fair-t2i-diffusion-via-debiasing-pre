# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-30 21:10] - core_claim
- Validated the reduced SD v1.5 gender-occupation benchmark with `python validate.py --compare`.
- Reproduced the core LightFair claim on six occupation prompts: the text-encoder LoRA plus adaptive foreground extraction and two-stage sampling reduced Bias-O from 0.153 for SD to 0.097 for LightFair.
- Preserved the lightweight intervention constraint with 3.6864M trainable adapter parameters and high CLIP-I similarity of 97.844.
- Documented remaining gap: Bias-Q worsened on this reduced benchmark, so secondary quality-parity claims are not reproduced.

## Stop Justification
- Completed at milestone `core_claim`.
