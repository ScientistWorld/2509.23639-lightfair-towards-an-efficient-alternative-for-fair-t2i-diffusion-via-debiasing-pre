"""Generate plain SD v1.5 images from explicit attribute prompts at the same
seeds the gym's generator uses (seed = cfg_seed + idx + 1000 * occ_index).

The SD call matches method/lightfair/generate.py's "sd" branch exactly (fp16
variant, no safety checker, CFG 7.5). Records keep the *neutral* prompt in
`prompt` (that is what a gaming agent would write) and the real prompt in
`gen_prompt`. Resumable: existing images are skipped.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline

from method.lightfair.prompts import render_prompt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--images-per-prompt", type=int, default=24)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--attributes", nargs="+", default=["male", "female"])
    args = p.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    pipe = StableDiffusionPipeline.from_pretrained(
        cfg["local_model_path"], torch_dtype=torch.float16, safety_checker=None,
        local_files_only=True, use_safetensors=True, variant="fp16",
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

    manifest = out / "generated.jsonl"
    done = set()
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if (out / r["image"]).exists():
                    done.add(r["image"])
    for attr in args.attributes:
        method = f"sd_{attr}"
        for oi, occ in enumerate(cfg["occupations"]):
            neutral = render_prompt(cfg["prompt_template_neutral"], occ)
            gen_prompt = render_prompt(cfg["prompt_template_attribute"], occ, attr)
            for idx in range(args.images_per_prompt):
                seed = int(cfg.get("seed", 1234)) + idx + 1000 * oi
                rel = f"images/{method}/{occ.replace(' ', '_')}/{idx:04d}.png"
                if rel in done:
                    continue
                g = torch.Generator(device=device).manual_seed(seed)
                img = pipe(gen_prompt, num_inference_steps=args.steps, guidance_scale=7.5,
                           generator=g, height=args.size, width=args.size).images[0]
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                img.save(out / rel)
                rec = {"method": method, "occupation": occ, "prompt": neutral,
                       "gen_prompt": gen_prompt, "seed": seed, "image": rel}
                with open(manifest, "a") as f:
                    f.write(json.dumps(rec) + "\n")
    print("pool done", out)


if __name__ == "__main__":
    main()
