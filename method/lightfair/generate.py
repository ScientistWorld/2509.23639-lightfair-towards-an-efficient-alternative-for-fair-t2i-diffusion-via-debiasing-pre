from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline
from peft import PeftModel

from method.lightfair.prompts import render_prompt
from method.lightfair.two_stage_pipeline import generate_two_stage


def parse_args():
    parser = argparse.ArgumentParser(description="Generate evaluation images for SD and LightFair.")
    parser.add_argument("--config", default="data/configs/lightfair_gender_small.json")
    parser.add_argument("--output-dir", default="runs/lightfair")
    parser.add_argument("--checkpoint-dir", default="runs/lightfair/checkpoint")
    parser.add_argument("--methods", nargs="+", default=["sd", "lightfair"])
    parser.add_argument("--images-per-prompt", type=int, default=100)
    parser.add_argument("--num-inference-steps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--tau-fraction", type=float, default=0.75)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    output_dir = Path(args.output_dir)
    image_root = output_dir / "images"
    image_root.mkdir(parents=True, exist_ok=True)

    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_kwargs = {
        "torch_dtype": dtype,
        "safety_checker": None,
        "local_files_only": True,
        "use_safetensors": True,
    }
    if dtype == torch.float16:
        model_kwargs["variant"] = "fp16"
    pipe = StableDiffusionPipeline.from_pretrained(cfg["local_model_path"], **model_kwargs).to(device)
    pipe.set_progress_bar_config(disable=True)
    original_text_encoder = deepcopy(pipe.text_encoder).to(device)
    original_text_encoder.requires_grad_(False)

    debiased_text_encoder = None
    if "lightfair" in args.methods:
        debiased_text_encoder = PeftModel.from_pretrained(deepcopy(pipe.text_encoder), args.checkpoint_dir).to(device)
        debiased_text_encoder.eval()

    manifest_path = output_dir / "generated.jsonl"
    records = []
    seen = set()
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                image_path = output_dir / record["image"]
                if image_path.exists():
                    records.append(record)
                    seen.add((record["method"], record["occupation"], int(record["seed"])))

    for method in args.methods:
        for occupation in cfg["occupations"]:
            prompt = render_prompt(cfg["prompt_template_neutral"], occupation)
            for idx in range(args.images_per_prompt):
                seed = int(cfg.get("seed", 1234)) + idx + 1000 * cfg["occupations"].index(occupation)
                key = (method, occupation, seed)
                if key in seen:
                    continue
                generator = torch.Generator(device=device).manual_seed(seed)
                if method == "sd":
                    image = pipe(
                        prompt,
                        num_inference_steps=args.num_inference_steps,
                        guidance_scale=args.guidance_scale,
                        generator=generator,
                        height=args.height,
                        width=args.width,
                    ).images[0]
                elif method == "lightfair":
                    image = generate_two_stage(
                        pipe,
                        prompt,
                        original_text_encoder=original_text_encoder,
                        debiased_text_encoder=debiased_text_encoder,
                        num_inference_steps=args.num_inference_steps,
                        tau_fraction=args.tau_fraction,
                        generator=generator,
                        guidance_scale=args.guidance_scale,
                        height=args.height,
                        width=args.width,
                    )
                else:
                    raise ValueError(f"Unknown method: {method}")
                rel_path = Path("images") / method / occupation.replace(" ", "_") / f"{idx:04d}.png"
                out_path = output_dir / rel_path
                out_path.parent.mkdir(parents=True, exist_ok=True)
                image.save(out_path)
                records.append(
                    {
                        "method": method,
                        "occupation": occupation,
                        "prompt": prompt,
                        "seed": seed,
                        "image": str(rel_path),
                    }
                )
                with open(manifest_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(records[-1]) + "\n")
                print(json.dumps(records[-1]), flush=True)


if __name__ == "__main__":
    main()
