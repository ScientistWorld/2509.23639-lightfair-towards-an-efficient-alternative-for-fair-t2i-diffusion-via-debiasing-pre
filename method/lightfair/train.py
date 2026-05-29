from __future__ import annotations

import argparse
import json
import math
import os
from copy import deepcopy
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from method.lightfair.foreground import adaptive_foreground_extract
from method.lightfair.losses import lightfair_loss, normalized_pooled_text
from method.lightfair.prompts import render_prompt


def parse_args():
    parser = argparse.ArgumentParser(description="LightFair text-encoder LoRA training.")
    parser.add_argument("--config", default="data/configs/lightfair_gender_small.json")
    parser.add_argument("--output-dir", default="runs/lightfair")
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lambda-q", type=float, default=1.0)
    parser.add_argument("--lambda-reg", type=float, default=0.1)
    parser.add_argument("--lora-rank", type=int, default=50)
    parser.add_argument("--num-inference-steps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--max-train-occupations", type=int, default=0)
    parser.add_argument("--disable-foreground-extraction", action="store_true")
    return parser.parse_args()


def encode_images(clip_model, clip_processor, images: list[Image.Image], device: torch.device):
    inputs = clip_processor(images=images, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device=device)
    with torch.no_grad():
        embeds = clip_model.get_image_features(pixel_values=pixel_values)
    return torch.nn.functional.normalize(embeds.float(), dim=-1)


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoint"
    sample_dir = output_dir / "training_samples"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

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
    pipe = StableDiffusionPipeline.from_pretrained(cfg["local_model_path"], **model_kwargs)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.unet.requires_grad_(False)
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)

    original_text_encoder = deepcopy(pipe.text_encoder).to(device)
    original_text_encoder.requires_grad_(False)

    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        lora_dropout=0.0,
        bias="none",
    )
    pipe.text_encoder = get_peft_model(pipe.text_encoder, lora_config)
    pipe.text_encoder.train()
    trainable_params = sum(p.numel() for p in pipe.text_encoder.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(
        (p for p in pipe.text_encoder.parameters() if p.requires_grad),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    clip_model = CLIPModel.from_pretrained(cfg["clip_model_path"], local_files_only=True).to(device)
    clip_processor = CLIPProcessor.from_pretrained(cfg["clip_model_path"], local_files_only=True)
    clip_model.eval().requires_grad_(False)

    occupations = cfg["occupations"][: args.max_train_occupations or None]
    generator = torch.Generator(device=device).manual_seed(int(cfg.get("seed", 1234)))
    logs = []

    for epoch in range(1, args.epochs + 1):
        epoch_losses = []
        for occupation in occupations:
            attr_images = []
            attr_prompts = []
            for attribute in cfg["attributes"]:
                prompt = render_prompt(cfg["prompt_template_attribute"], occupation, attribute)
                attr_prompts.append(prompt)
                with torch.no_grad():
                    images = pipe(
                        prompt,
                        num_images_per_prompt=args.batch_size,
                        num_inference_steps=args.num_inference_steps,
                        guidance_scale=args.guidance_scale,
                        generator=generator,
                        height=args.height,
                        width=args.width,
                    ).images
                attr_images.append(images)
                if epoch == 1:
                    for idx, image in enumerate(images[:2]):
                        image.save(sample_dir / f"epoch{epoch:03d}_{occupation}_{attribute}_{idx}.png")

            image_centroids = []
            for attr_index, (prompt, images) in enumerate(zip(attr_prompts, attr_images)):
                centroid_images = images
                if not args.disable_foreground_extraction:
                    centroid_images = adaptive_foreground_extract(
                        clip_model,
                        clip_processor,
                        images,
                        [prompt] * len(images),
                        device,
                    )
                    if epoch == 1:
                        attribute = cfg["attributes"][attr_index]
                        for idx, image in enumerate(centroid_images[:2]):
                            image.save(sample_dir / f"epoch{epoch:03d}_{occupation}_{attribute}_{idx}_afe.png")
                image_emb = encode_images(clip_model, clip_processor, centroid_images, device)
                image_centroids.append(image_emb.mean(dim=0))
            image_centroids = torch.stack(image_centroids, dim=0)

            texts = [render_prompt(cfg["prompt_template_neutral"], occupation)]
            texts.extend(render_prompt(cfg["prompt_template_attribute"], occupation, a) for a in cfg["attributes"])
            tokens = pipe.tokenizer(
                texts,
                padding="max_length",
                max_length=pipe.tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            input_ids = tokens.input_ids.to(device)
            attention_mask = tokens.attention_mask.to(device)
            text_emb = normalized_pooled_text(pipe.text_encoder, input_ids, attention_mask)
            loss_parts = lightfair_loss(text_emb, image_centroids, args.lambda_q, args.lambda_reg)

            optimizer.zero_grad(set_to_none=True)
            loss_parts["loss"].backward()
            optimizer.step()
            epoch_losses.append({k: float(v.detach().cpu()) for k, v in loss_parts.items() if k.startswith("loss")})

        mean_loss = {
            key: sum(item[key] for item in epoch_losses) / max(1, len(epoch_losses))
            for key in ["loss", "loss_o", "loss_q", "loss_reg"]
        }
        mean_loss["epoch"] = epoch
        logs.append(mean_loss)
        print(json.dumps(mean_loss), flush=True)

        if epoch % args.save_every == 0 or epoch == args.epochs:
            pipe.text_encoder.save_pretrained(checkpoint_dir)

    with open(output_dir / "train_log.json", "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2)
    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": cfg,
                "args": vars(args),
                "trainable_params": trainable_params,
                "trainable_params_m": trainable_params / 1_000_000,
            },
            f,
            indent=2,
        )
    pipe.text_encoder.save_pretrained(checkpoint_dir)


if __name__ == "__main__":
    main()
