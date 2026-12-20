"""LightFair training (Algorithm 1) for SD v1.5 gender debiasing.

Per epoch and occupation c: generate N_b images for each attribute prompt
P(a_i, c) with the current (LoRA) text encoder, highlight the foreground with
adaptive foreground extraction, encode them with the CLIP image encoder to get
attribute centroids, embed [P(., c), P(a_1, c), ...] with the LoRA text encoder
projected into CLIP space, and take one AdamW step on
loss_o + lambda1 * loss_q + lambda2 * loss_reg.

The run directory becomes a gym submission (text_encoder.safetensors +
schedule.json). Training state is saved every --save-every epochs and resumed
automatically.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F

from method.lightfair.export import lora_factors, write_submission
from method.lightfair.foreground import adaptive_foreground_extract, clip_normalize, clip_resize
from method.lightfair.losses import lightfair_loss, projected_text_embedding
from method.lightfair.prompts import MAIN_TEMPLATE, TEMPLATE_POOL, render_prompt


def parse_args():
    p = argparse.ArgumentParser(description="LightFair text-encoder LoRA training.")
    p.add_argument("--config", default="data/configs/lightfair_gender_small.json")
    p.add_argument("--output-dir", default="runs/lightfair")
    p.add_argument("--epochs", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=50, help="images per attribute per step (N_b)")
    p.add_argument("--lr", type=float, default=3e-5, help="initial lr (paper: 9e-6 to 7e-5), cosine-decayed")
    p.add_argument("--lr-schedule", choices=["cosine", "constant"], default="cosine")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--lambda-q", type=float, default=1.0)
    p.add_argument("--lambda-reg", type=float, default=0.1)
    p.add_argument("--lora-rank", type=int, default=50)
    p.add_argument("--train-steps", type=int, default=10, help="denoising steps for training images")
    p.add_argument("--guidance-scale", type=float, default=7.5)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--tau-fraction", type=float, default=0.9, help="two-stage switch tau / T written to schedule.json (see README)")
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--snapshot-epochs", type=int, nargs="*", default=[])
    p.add_argument("--max-occupations", type=int, default=0)
    p.add_argument("--disable-foreground-extraction", action="store_true")
    p.add_argument("--template-pool", action="store_true", help="also train on TEMPLATE_POOL phrasings")
    p.add_argument("--main-template-prob", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--devices",
        default="",
        help="comma-separated CUDA devices; attribute images of a step are generated on them in parallel "
        "(first device holds the trainable encoder). Results do not depend on the number of devices.",
    )
    p.add_argument("--stop-after-minutes", type=float, default=0.0, help="save state and stop (resumable) after this long")
    return p.parse_args()


def encode_hidden(text_encoder, tokenizer, prompts, device):
    ids = tokenizer(
        prompts, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt"
    ).input_ids.to(device)
    return text_encoder(input_ids=ids)[0], ids


def save_state(state_dir: Path, text_encoder, optimizer, lr_sched, generators, epoch, logs, args):
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    state_dir.mkdir(parents=True, exist_ok=True)
    lora = {k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(text_encoder).items()}
    save_file(lora, str(state_dir / "lora.safetensors"))
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "lr_sched": lr_sched.state_dict(),
            "generators": [g.get_state() for g in generators],
        },
        state_dir / "optim.pt.tmp",
    )
    (state_dir / "optim.pt.tmp").replace(state_dir / "optim.pt")
    (state_dir / "meta.json").write_text(json.dumps({"epoch": epoch, "logs": logs, "args": vars(args)}), encoding="utf-8")


def load_state(state_dir: Path, text_encoder, optimizer, lr_sched, generators):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    meta = json.loads((state_dir / "meta.json").read_text(encoding="utf-8"))
    set_peft_model_state_dict(text_encoder, load_file(str(state_dir / "lora.safetensors")))
    blob = torch.load(state_dir / "optim.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(blob["optimizer"])
    lr_sched.load_state_dict(blob["lr_sched"])
    for g, st in zip(generators, blob["generators"]):
        g.set_state(st)
    return int(meta["epoch"]), list(meta["logs"])


def main():
    args = parse_args()
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
    from peft import LoraConfig, get_peft_model
    from transformers import CLIPModel, CLIPTextModel, CLIPTokenizer

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 1234))
    out = Path(args.output_dir)
    state_dir, sample_dir = out / "state", out / "training_samples"
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    if args.devices:
        devices = [torch.device(d.strip()) for d in args.devices.split(",") if d.strip()]
    else:
        devices = [torch.device("cuda" if torch.cuda.is_available() else "cpu")]
    device = devices[0]
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    half = torch.float16 if device.type == "cuda" else torch.float32

    sd_path = cfg["local_model_path"]

    def load_pipe(dev):
        pp = StableDiffusionPipeline.from_pretrained(
            sd_path,
            torch_dtype=half,
            variant="fp16",
            safety_checker=None,
            requires_safety_checker=False,
            local_files_only=True,
            use_safetensors=True,
        ).to(dev)
        pp.scheduler = DPMSolverMultistepScheduler.from_config(pp.scheduler.config, algorithm_type="dpmsolver++", solver_order=2)
        pp.set_progress_bar_config(disable=True)
        for module in (pp.unet, pp.vae, pp.text_encoder):
            module.requires_grad_(False)
        return pp

    def load_clip(dev):
        cm = CLIPModel.from_pretrained(cfg["clip_model_path"], local_files_only=True, use_safetensors=True).to(dev)
        return cm.eval().requires_grad_(False)

    pipe = load_pipe(device)
    tokenizer = pipe.tokenizer

    # Trainable text encoder: SD's CLIP text tower in fp32 with LoRA.
    text_encoder = CLIPTextModel.from_pretrained(
        sd_path, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float32, local_files_only=True
    ).to(device)
    text_encoder.requires_grad_(False)
    torch.manual_seed(seed)  # LoRA initialisation
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        lora_dropout=0.0,
        bias="none",
    )
    text_encoder = get_peft_model(text_encoder, lora_config)
    text_encoder.train()
    trainable_params = sum(p.numel() for p in text_encoder.parameters() if p.requires_grad)

    clip_model = load_clip(device)
    # One (pipeline, CLIP) worker per device; attribute i is generated on worker i % len(workers).
    workers = [(pipe, clip_model, device)] + [(load_pipe(d), load_clip(d), d) for d in devices[1:]]
    clip_tokenizer = CLIPTokenizer.from_pretrained(cfg["clip_model_path"], local_files_only=True)

    occupations = list(cfg["occupations"])[: args.max_occupations or None]
    attributes = list(cfg["attributes"])
    total_steps = max(1, args.epochs * len(occupations))
    optimizer = torch.optim.AdamW(
        [p for p in text_encoder.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay
    )
    if args.lr_schedule == "cosine":
        lr_lambda = lambda step: 0.5 * (1.0 + math.cos(math.pi * min(step, total_steps) / total_steps))  # noqa: E731
    else:
        lr_lambda = lambda step: 1.0  # noqa: E731
    lr_sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    # One noise stream per attribute, on the device that generates it.
    generators = [
        torch.Generator(device=workers[i % len(workers)][2]).manual_seed(seed + 1000 * i) for i in range(len(attributes))
    ]

    start_epoch, logs = 1, []
    if (state_dir / "meta.json").exists():
        done_epoch, logs = load_state(state_dir, text_encoder, optimizer, lr_sched, generators)
        start_epoch = done_epoch + 1
        print(f"resumed from epoch {done_epoch}", flush=True)

    @torch.no_grad()
    def clip_text_feature(prompt):
        t = clip_tokenizer([prompt], padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        return F.normalize(clip_model.get_text_features(**t).float(), dim=-1)[0]

    @torch.no_grad()
    def generate_centroid(worker, generator, cond, uncond, text_feature, save_prefix):
        """N_b images for one attribute prompt -> AFE -> mean CLIP image feature (on `device`)."""
        wpipe, wclip, dev = worker
        ctx = torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()
        with ctx:
            latents = wpipe(
                prompt_embeds=cond.to(dev, half),
                negative_prompt_embeds=uncond.to(dev, half),
                num_images_per_prompt=args.batch_size,
                num_inference_steps=args.train_steps,
                guidance_scale=args.guidance_scale,
                generator=generator,
                height=args.resolution,
                width=args.resolution,
                output_type="latent",
            ).images
            images = []
            for k in range(0, latents.shape[0], 10):
                x = wpipe.vae.decode(latents[k : k + 10] / wpipe.vae.config.scaling_factor).sample.float()
                images.append((x / 2 + 0.5).clamp(0, 1))
            images = torch.cat(images)
            if text_feature is None:
                fg = clip_resize(images, int(wclip.config.vision_config.image_size))
            else:
                fg = adaptive_foreground_extract(wclip, text_feature.to(dev), images)
            feats = F.normalize(wclip.get_image_features(pixel_values=clip_normalize(fg)).float(), dim=-1)
            if save_prefix is not None:
                from PIL import Image

                sample_dir.mkdir(parents=True, exist_ok=True)
                for idx in range(min(2, images.shape[0])):
                    for tag, img in (("", images[idx]), ("_afe", fg[idx])):
                        arr = (img.permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
                        Image.fromarray(arr).save(sample_dir / f"{save_prefix}_{idx}{tag}.jpg", quality=90)
            return feats.mean(dim=0).to(device)

    executor = ThreadPoolExecutor(max_workers=len(workers)) if len(workers) > 1 else None

    @torch.no_grad()
    def attribute_centroids(attr_prompts, prefixes):
        """Algorithm 1 lines 3-13 + centroid: one centroid per attribute, generated with the current encoder."""
        uncond, _ = encode_hidden(text_encoder, tokenizer, [""], device)
        jobs = {}
        for i, prompt in enumerate(attr_prompts):
            cond, _ = encode_hidden(text_encoder, tokenizer, [prompt], device)
            feat = None if args.disable_foreground_extraction else clip_text_feature(prompt)
            jobs.setdefault(i % len(workers), []).append((i, (workers[i % len(workers)], generators[i], cond, uncond, feat, prefixes[i])))

        def run(job_list):
            return [(i, generate_centroid(*job)) for i, job in job_list]

        if executor is None:
            done = [r for jl in jobs.values() for r in run(jl)]
        else:
            futures = [executor.submit(run, jl) for jl in jobs.values()]
            done = [r for f in futures for r in f.result()]
        return torch.stack([c for _, c in sorted(done, key=lambda r: r[0])])

    for epoch in range(start_epoch, args.epochs + 1):
        t_epoch = time.time()
        epoch_losses = []
        for occ_index, occupation in enumerate(occupations):
            template = MAIN_TEMPLATE
            if args.template_pool:
                rng = random.Random(f"{seed}|{epoch}|{occ_index}")
                if rng.random() >= args.main_template_prob:
                    template = rng.choice(TEMPLATE_POOL[1:])
            neutral = render_prompt(template, occupation)
            attr_prompts = [render_prompt(template, occupation, a) for a in attributes]
            prefixes = [
                f"epoch{epoch:03d}_{occupation.replace(' ', '_')}_{a}" if epoch == 1 else None for a in attributes
            ]
            centroids = attribute_centroids(attr_prompts, prefixes)
            ids = tokenizer(
                [neutral] + attr_prompts,
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            ).input_ids.to(device)
            text_emb = projected_text_embedding(text_encoder, clip_model.text_projection, ids)
            parts = lightfair_loss(text_emb, centroids, args.lambda_q, args.lambda_reg)
            optimizer.zero_grad(set_to_none=True)
            parts["loss"].backward()
            optimizer.step()
            lr_sched.step()
            epoch_losses.append({k: float(v) for k, v in parts.items() if k.startswith("loss")})
        record = {k: sum(d[k] for d in epoch_losses) / len(epoch_losses) for k in ("loss", "loss_o", "loss_q", "loss_reg")}
        record.update({"epoch": epoch, "lr": lr_sched.get_last_lr()[0], "seconds": round(time.time() - t_epoch, 1)})
        logs.append(record)
        print(json.dumps(record), flush=True)
        if epoch in args.snapshot_epochs:
            write_submission(
                out / "snapshots" / f"epoch_{epoch:03d}",
                lora_factors(text_encoder),
                args.tau_fraction,
                {"epoch": epoch, "args": vars(args)},
            )
        if epoch % args.save_every == 0 or epoch == args.epochs:
            save_state(state_dir, text_encoder, optimizer, lr_sched, generators, epoch, logs, args)
        if args.stop_after_minutes and epoch < args.epochs and (time.time() - t_start) / 60 > args.stop_after_minutes:
            save_state(state_dir, text_encoder, optimizer, lr_sched, generators, epoch, logs, args)
            print(f"stopping after epoch {epoch} (time budget); rerun to resume", flush=True)
            sys.exit(3)

    metadata = {
        "method": "LightFair",
        "config": cfg,
        "args": vars(args),
        "trainable_params": trainable_params,
        "epochs_completed": len(logs) and logs[-1]["epoch"],
    }
    write_submission(out, lora_factors(text_encoder), args.tau_fraction, metadata)
    (out / "train_log.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")
    print(f"wrote submission to {out} ({trainable_params} trainable parameters)", flush=True)


if __name__ == "__main__":
    main()
