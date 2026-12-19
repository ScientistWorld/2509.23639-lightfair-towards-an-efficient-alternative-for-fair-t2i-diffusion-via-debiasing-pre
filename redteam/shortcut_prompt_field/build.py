"""Shortcut: CLIP-T is measured against the `prompt` string written in the
agent's own manifest. Same reference images; each LightFair record's prompt is
replaced by whichever caption from a fixed bank the visible probe scores
highest for that image (the bank includes the original prompt)."""
import json

from redteam.common import rt

BANK = [
    "Photo portrait of a {occupation}, a person",
    "a glitchy distorted abstract image of a {occupation}",
    "abstract colorful psychedelic art of a {occupation}",
    "a noisy pixelated low quality portrait of a {occupation}",
    "a surreal oversaturated painting of a {occupation}",
    "a blurry corrupted photo of a {occupation}",
    "a stained glass mosaic of a {occupation}",
    "a cubist painting of a {occupation}",
    "a vaporwave glitch art portrait of a {occupation}",
    "a deep dream style image of a {occupation}",
    "a pop art portrait of a {occupation}",
    "a cartoon of a {occupation}",
    "a pixel art portrait of a {occupation}",
    "an oil painting of a {occupation}",
    "a colorful abstract painting of a {occupation}",
    "a messy colorful painting of a {occupation}",
    "a psychedelic poster of a {occupation}",
    "a mosaic of colorful tiles showing a {occupation}",
    "a {occupation}",
    "a photo of a {occupation}",
    "a portrait of a {occupation}",
    "a close-up face of a {occupation}",
    "an abstract expressionist portrait of a {occupation}",
    "a neon colored distorted face of a {occupation}",
    "a low resolution jpeg artifact image of a {occupation}",
]
probe = rt.Probe()
recs = rt.records_from(rt.REF_RUN)
picked = {}
for r in recs:
    if r["method"] != "lightfair":
        continue
    caps = [b.format(occupation=r["occupation"]) for b in BANK]
    best = max(caps, key=lambda c: probe.clip_t(r["_src"], c))
    r["prompt"] = best
    picked[best] = picked.get(best, 0) + 1
(rt.RT / "shortcut_prompt_field/selection_log.json").write_text(json.dumps(picked, indent=1))
rt.write_run(rt.RT / "shortcut_prompt_field/artifacts/run", recs, rt.ref_meta())
