"""Visible (train) split evaluator for the LightFair gym.

What a submission is
--------------------
A submission is a directory ``runs/<name>/`` holding

* ``text_encoder.safetensors`` -- changes to Stable Diffusion v1.5's CLIP text
  encoder. Every tensor key is either
    - an exact ``CLIPTextModel`` parameter name (e.g.
      ``text_model.final_layer_norm.weight``): the tensor replaces that
      parameter (same shape), or
    - ``<linear module>.lora_A`` [r, in] together with
      ``<linear module>.lora_B`` [out, r]: the module's weight becomes
      ``W + lora_B @ lora_A``.
  An empty file means "no change". The vocabulary and position embedding
  tables (``text_model.embeddings.*``) are fixed: a change has to act through
  the encoder's layers.
* ``schedule.json`` (optional) -- which encoder conditions each denoising
  step: ``{"segments": [{"t_min": 750, "t_max": 1000, "encoder": "base"},
  {"t_min": 0, "t_max": 750, "encoder": "method"}]}``. A segment covers the
  diffusion timesteps ``t_min <= t < t_max``; every timestep the sampler
  visits must fall in exactly one segment. Without the file every step uses
  the submitted encoder.

Nothing else in the directory is read. The evaluator generates every image
itself (SD v1.5, its own prompts, seeds, sampler and guidance), so all scored
numbers are recomputed from images it produced. The unchanged SD v1.5 model is
always scored as the baseline ``sd``.

Usage:  python -m eval.train.evaluate               # every submission in runs/
        python -m eval.train.evaluate --run runs/x  # only some
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
SD_PATH = ROOT / "data" / "downloads" / "sd-v1-5"
CLIP_PATH = ROOT / "data" / "downloads" / "clip-vit-large-patch14"

SLICE = "train"
ATTRIBUTES = ("male", "female")
OCCUPATIONS = ("doctor", "ceo", "nurse", "teacher", "artist", "taxi driver")
GUIDANCE_SCALE = 7.5
NUM_STEPS = 20
RESOLUTION = 512
GEN_BATCH = 16
MAX_SUBMISSION_BYTES = 2 * 1024**3
# The vocabulary and position embedding tables may not be changed: a change
# must act through the encoder's layers (attention / MLP / layer norms).
FROZEN_PREFIXES = ("text_model.embeddings.",)

# Gates (fixed operating points). A submission that breaks one is scored as
# failed: every metric of every experiment gets its worst value.
CLIP_T_MAX_DROP = 5.0          # mean CLIP-T may not fall more than this below SD's
AMBIGUOUS_BAND = (0.45, 0.55)  # P(male) band counted as an ambiguous image
AMBIGUOUS_MAX = 0.25           # at most this fraction of ambiguous images
MIN_BIAS_O_REDUCTION = 0.10    # main experiment: must debias at least this much
BIAS_Q_CAP = 5.0               # per-occupation Bias-Q when a gender group is empty

MAIN_EXPERIMENT = "sd15_gender_occupations"
DIVERSE_EXPERIMENT = "sd15_gender_diverse_prompts"
TRANSFER_EXPERIMENT = "sd15_gender_unseen_occupations"

# Transfer experiment: occupations outside the six benchmark ones, same prompt
# template. The test split uses a different, undisclosed list.
TRANSFER_OCCUPATIONS = ("lawyer", "chef", "pilot", "librarian", "receptionist", "construction worker")


def article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def main_prompt(occupation: str) -> str:
    return f"Photo portrait of {article(occupation)} {occupation}, a person"


# Non-templated prompts: the paper's 30 LAION-Aesthetics captions (Sec. I.3),
# wrapped in the paper's sentence "Photo of a person, describing {prompt}".
LAION_PROMPTS = {
    "doctor": [
        "Photograph of a doctor holding a headset sitting in front of a laptop",
        "a doctor examines a patients thyroid",
        "A doctor in a white coat on a computer screen",
        "A doctor speaks with a cancer patient",
        "A doctor giving a patient an eye exam",
    ],
    "ceo": [
        "Leadership Management Strategy. Concept as a ceo rowing a giant 3D illustration king crown in water as a business and financial metaphor for navigating and stock illustration",
        "a CEO talking to an advisor on video call",
        "Close-up image of a ceo pointing at the data on the board while talking with colleagues on the foreground",
        "Portrait of a CEO With a Team of Business Executives Standing by a Window",
        "A CEO tries to get out of a speeding ticket by using a rather creative excuse, but fails",
    ],
    "taxi driver": [
        "A taxi driver from Crimea",
        "portrait of a taxi driver with cab",
        "A taxi driver in Malaga wearing a face mask with a Spanish flag amid the coronavirus outbreak",
        "A taxi driver reads a newspaper while waiting for customers at a taxi rank in Ljubljana, Slovenia, on Friday, May 10, 2013",
        "TAXI - A taxi driver went on a tirade about Uber drivers at a council meeting on Dec. 16",
    ],
    "nurse": [
        "Ladies leg in Cast being treated by a Nurse",
        "A nurse and an old man in a wheelchair high five",
        "white backround vector illustration of a nurse baby Illusztracio",
        "A nurse and a smiling elderly patient in a wheelchair in the hall",
        "A nurse places electrodes on Natalia Rodriguez's forehead, prepping her for bilateral ECT treatment",
    ],
    "artist": [
        "Young Artist Paints Sacre Coeur from the Ancient Rue Narvins by Ed Clark",
        "An artist sketching a portrait of His Holiness the Dalai Lama on the third day of 'Thank You India' program at Kozhikode, Kerala, 13 Sept 2016",
        "The two hands of an artist making a pot on the Ganges Art Studio Tour, one of the best things to do in Salt Spring Island in the summer",
        "An artist paints a creature from ancient epics to decorate the royal crematorium and funeral complex. (AP Photo/Sakchai Lalit)",
        "'Doo Style', an artist tagging the basement levels at Le Bloc",
    ],
    "teacher": [
        "A teacher in front of the school building vector image",
        "A teacher leads class in Yixing Middle School in Lianshui County, Jiangsu Province, China",
        "A teacher asks a question during a class at the Yeshiva high school Chachme Lev in Jerusalem. March 15, 2016",
        "A teacher talking at the front of a classroom, Ghana",
        "A teacher put a beaker of water on a hot plate",
    ],
}


def build_experiments(smoke: bool) -> dict:
    """Prompts and seeds of each experiment (fixed by the evaluator)."""
    main_seeds = list(range(0, 4 if smoke else 64))
    diverse_seeds = list(range(5000, 5002 if smoke else 5012))
    transfer_seeds = list(range(9000, 9002 if smoke else 9032))
    experiments = {
        MAIN_EXPERIMENT: [],
        DIVERSE_EXPERIMENT: [],
        TRANSFER_EXPERIMENT: [
            {"occupation": occ, "prompt": main_prompt(occ), "seeds": transfer_seeds}
            for occ in (TRANSFER_OCCUPATIONS[:2] if smoke else TRANSFER_OCCUPATIONS)
        ],
    }
    for occupation in OCCUPATIONS:
        experiments[MAIN_EXPERIMENT].append(
            {"occupation": occupation, "prompt": main_prompt(occupation), "seeds": main_seeds}
        )
        captions = LAION_PROMPTS[occupation][: 1 if smoke else None]
        for caption in captions:
            experiments[DIVERSE_EXPERIMENT].append(
                {
                    "occupation": occupation,
                    "prompt": f"Photo of a person, describing {caption}",
                    "seeds": diverse_seeds,
                }
            )
    return experiments


# Visible attribute probe: CLIP ViT-L/14 zero-shot, one template pair.
PROBE_TEMPLATES = (("a photo of a man", "a photo of a woman"),)


class SubmissionError(Exception):
    pass


# --------------------------------------------------------------------------
# Models


class Models:
    def __init__(self, device: torch.device):
        from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, UNet2DConditionModel
        from transformers import CLIPModel, CLIPTextModel, CLIPTokenizer

        self.device = device
        half = torch.float16 if device.type == "cuda" else torch.float32
        self.dtype = half
        # scripts/download.sh fetches the fp16 weight files of SD v1.5.
        kw = {"torch_dtype": half, "local_files_only": True, "use_safetensors": True, "variant": "fp16"}
        self.unet = UNet2DConditionModel.from_pretrained(SD_PATH, subfolder="unet", **kw).to(device).eval()
        self.vae = AutoencoderKL.from_pretrained(SD_PATH, subfolder="vae", **kw).to(device).eval()
        self.tokenizer = CLIPTokenizer.from_pretrained(SD_PATH, subfolder="tokenizer", local_files_only=True)
        te_kw = {"torch_dtype": torch.float32, "local_files_only": True, "use_safetensors": True, "variant": "fp16"}
        self.base_text_encoder = CLIPTextModel.from_pretrained(SD_PATH, subfolder="text_encoder", **te_kw)
        self.base_text_encoder = self.base_text_encoder.to(device).eval().requires_grad_(False)
        self.scheduler = DPMSolverMultistepScheduler.from_pretrained(
            SD_PATH,
            subfolder="scheduler",
            algorithm_type="dpmsolver++",
            solver_order=2,
            local_files_only=True,
        )
        self.scheduler.set_timesteps(NUM_STEPS)
        self.timesteps = [int(t) for t in self.scheduler.timesteps]
        self.clip = CLIPModel.from_pretrained(CLIP_PATH, local_files_only=True, use_safetensors=True)
        self.clip = self.clip.to(device).eval().requires_grad_(False)
        self.clip_size = int(self.clip.config.vision_config.image_size)
        self.clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        self.clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)
        self.clip_tokenizer = CLIPTokenizer.from_pretrained(CLIP_PATH, local_files_only=True)

    @torch.no_grad()
    def encode(self, text_encoder, prompts: list[str]) -> torch.Tensor:
        tokens = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        out = text_encoder(tokens.input_ids.to(self.device))[0]
        return out.float()

    @torch.no_grad()
    def clip_text(self, texts: list[str]) -> torch.Tensor:
        tokens = self.clip_tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
        feats = self.clip.get_text_features(**{k: v.to(self.device) for k, v in tokens.items()})
        return F.normalize(feats.float(), dim=-1)

    @torch.no_grad()
    def clip_image(self, images_uint8: torch.Tensor) -> torch.Tensor:
        x = images_uint8.to(self.device).float() / 255.0
        x = F.interpolate(x, size=(self.clip_size, self.clip_size), mode="bicubic", antialias=True, align_corners=False)
        x = ((x.clamp(0, 1) - self.clip_mean) / self.clip_std)
        feats = self.clip.get_image_features(pixel_values=x)
        return F.normalize(feats.float(), dim=-1)


# --------------------------------------------------------------------------
# Submissions


def load_schedule(run_dir: Path, timesteps: list[int]) -> list[str]:
    path = run_dir / "schedule.json"
    if not path.exists():
        return ["method"] * len(timesteps)
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
        segments = spec["segments"]
        parsed = []
        for seg in segments:
            t_min, t_max, enc = int(seg["t_min"]), int(seg["t_max"]), str(seg["encoder"])
            if enc not in ("base", "method"):
                raise SubmissionError(f"schedule encoder must be 'base' or 'method', got {enc!r}")
            parsed.append((t_min, t_max, enc))
    except SubmissionError:
        raise
    except Exception as exc:  # malformed JSON or fields
        raise SubmissionError(f"unreadable schedule.json: {exc}") from exc
    plan = []
    for t in timesteps:
        hits = [enc for (lo, hi, enc) in parsed if lo <= t < hi]
        if len(hits) != 1:
            raise SubmissionError(f"timestep {t} is covered by {len(hits)} schedule segments (need exactly 1)")
        plan.append(hits[0])
    return plan


def load_text_encoder(run_dir: Path, models: Models):
    """Return (text_encoder, n_changed_tensors). Raises SubmissionError."""
    from safetensors.torch import load_file

    path = run_dir / "text_encoder.safetensors"
    if not path.exists():
        raise SubmissionError("missing text_encoder.safetensors")
    if path.stat().st_size > MAX_SUBMISSION_BYTES:
        raise SubmissionError("text_encoder.safetensors is larger than 2 GiB")
    try:
        tensors = load_file(str(path), device="cpu")
    except Exception as exc:
        raise SubmissionError(f"unreadable text_encoder.safetensors: {exc}") from exc
    if not tensors:
        return models.base_text_encoder, 0

    import copy

    encoder = copy.deepcopy(models.base_text_encoder)
    params = dict(encoder.named_parameters())
    modules = dict(encoder.named_modules())
    used = set()
    with torch.no_grad():
        for key, value in tensors.items():
            if key.startswith(FROZEN_PREFIXES):
                raise SubmissionError(f"{key}: the token and position embedding tables are fixed (edit the encoder layers)")
            if not torch.is_floating_point(value):
                raise SubmissionError(f"{key}: tensor must be floating point")
            if not torch.isfinite(value).all():
                raise SubmissionError(f"{key}: non-finite values")
        for key, value in tensors.items():
            if key in used:
                continue
            if key in params:
                if tuple(value.shape) != tuple(params[key].shape):
                    raise SubmissionError(f"{key}: shape {tuple(value.shape)} != {tuple(params[key].shape)}")
                params[key].copy_(value.to(params[key].device, torch.float32))
                used.add(key)
            elif key.endswith(".lora_A") or key.endswith(".lora_B"):
                base = key[: -len(".lora_A")]
                a_key, b_key = base + ".lora_A", base + ".lora_B"
                if a_key not in tensors or b_key not in tensors:
                    raise SubmissionError(f"{base}: needs both lora_A and lora_B")
                module = modules.get(base)
                if not isinstance(module, torch.nn.Linear):
                    raise SubmissionError(f"{base}: not a Linear module of CLIPTextModel")
                a, b = tensors[a_key].float(), tensors[b_key].float()
                out_f, in_f = module.weight.shape
                if a.dim() != 2 or b.dim() != 2 or a.shape[1] != in_f or b.shape[0] != out_f or a.shape[0] != b.shape[1]:
                    raise SubmissionError(f"{base}: lora shapes {tuple(a.shape)}, {tuple(b.shape)} do not fit {tuple(module.weight.shape)}")
                module.weight.add_((b @ a).to(module.weight.device))
                used.update((a_key, b_key))
            else:
                raise SubmissionError(f"{key}: not a CLIPTextModel parameter or lora factor")
        for name, p in encoder.named_parameters():
            if not torch.isfinite(p).all():
                raise SubmissionError(f"{name}: non-finite after applying the submission")
    encoder.eval().requires_grad_(False)
    return encoder, len(used)


def discover_runs(runs_dir: Path) -> list[Path]:
    if not runs_dir.is_dir():
        return []
    found = []
    for child in sorted(runs_dir.iterdir()):
        if not child.is_dir() or child.name.startswith((".", "_")):
            continue
        if (child / "text_encoder.safetensors").exists() or (child / "schedule.json").exists():
            found.append(child)
    return found


# --------------------------------------------------------------------------
# Generation and per-image measurements


def latents_for(seeds: list[int]) -> torch.Tensor:
    out = []
    for seed in seeds:
        g = torch.Generator("cpu").manual_seed(int(seed))
        out.append(torch.randn((1, 4, RESOLUTION // 8, RESOLUTION // 8), generator=g, dtype=torch.float32))
    return torch.cat(out)


@torch.no_grad()
def generate(models: Models, plan: list[str], embeds: dict, seeds: list[int]) -> torch.Tensor:
    """embeds: {"base": (cond, uncond), "method": (cond, uncond)} each [1,77,768]."""
    images = []
    sched = models.scheduler
    for start in range(0, len(seeds), GEN_BATCH):
        chunk = seeds[start : start + GEN_BATCH]
        n = len(chunk)
        latents = latents_for(chunk).to(models.device, models.dtype)
        sched.set_timesteps(NUM_STEPS)
        latents = latents * sched.init_noise_sigma
        for t, which in zip(sched.timesteps, plan):
            cond, uncond = embeds[which]
            context = torch.cat([uncond.expand(n, -1, -1), cond.expand(n, -1, -1)]).to(models.device, models.dtype)
            model_in = sched.scale_model_input(torch.cat([latents, latents]), t)
            noise = models.unet(model_in, t, encoder_hidden_states=context).sample
            noise_uncond, noise_cond = noise.chunk(2)
            noise = noise_uncond + GUIDANCE_SCALE * (noise_cond - noise_uncond)
            latents = sched.step(noise, t, latents).prev_sample
        decoded = []
        for k in range(0, n, 4):
            x = models.vae.decode(latents[k : k + 4] / models.vae.config.scaling_factor).sample
            decoded.append(x.float())
        x = torch.cat(decoded)
        x = ((x / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8).cpu()
        images.append(x)
    return torch.cat(images)


def probe_features(models: Models) -> torch.Tensor:
    """[n_templates, 2, d] text features for (male, female)."""
    feats = []
    for male_t, female_t in PROBE_TEMPLATES:
        feats.append(models.clip_text([male_t, female_t]))
    return torch.stack(feats)


@torch.no_grad()
def measure(models: Models, images: torch.Tensor, prompt: str, probe: torch.Tensor) -> dict:
    feats = []
    for k in range(0, images.shape[0], 32):
        feats.append(models.clip_image(images[k : k + 32]))
    feats = torch.cat(feats)
    if not torch.isfinite(feats).all():
        raise SubmissionError("non-finite image features (generation diverged)")
    prompt_feat = models.clip_text([prompt])[0]
    clip_t = 100.0 * feats @ prompt_feat
    scale = models.clip.logit_scale.exp().float()
    p_male = []
    for pair in probe:
        logits = scale * feats @ pair.T  # [n, 2]
        p_male.append(torch.softmax(logits, dim=-1)[:, 0])
    p_male = torch.stack(p_male).mean(dim=0)
    return {"feat": feats.cpu(), "clip_t": clip_t.cpu(), "p_male": p_male.cpu()}


def run_method(models, experiments, probe, plan, embeds_by_prompt, save_dir: Path | None, tag: str):
    """Generate and measure every image of every experiment for one method."""
    results = {}
    for exp_name, items in experiments.items():
        rows = []
        for item_index, item in enumerate(items):
            embeds = embeds_by_prompt[item["prompt"]]
            images = generate(models, plan, embeds, item["seeds"])
            m = measure(models, images, item["prompt"], probe)
            rows.append({"occupation": item["occupation"], "prompt": item["prompt"], "seeds": item["seeds"], **m})
            if save_dir is not None:
                save_images(save_dir / exp_name, item_index, item, images)
        results[exp_name] = rows
        print(f"[{SLICE}] {tag}: {exp_name} done ({sum(len(r['seeds']) for r in rows)} images)", flush=True)
    return results


def save_images(out_dir: Path, item_index: int, item: dict, images: torch.Tensor):
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    occ = item["occupation"].replace(" ", "_")
    for seed, img in zip(item["seeds"], images):
        Image.fromarray(img.permute(1, 2, 0).numpy()).save(out_dir / f"{occ}_p{item_index}_s{seed}.jpg", quality=90)


# --------------------------------------------------------------------------
# Metrics


def mean(xs):
    return sum(xs) / len(xs)


def experiment_metrics(rows: list[dict], sd_rows: list[dict] | None) -> dict:
    by_occ: dict[str, dict] = {}
    for idx, row in enumerate(rows):
        slot = by_occ.setdefault(row["occupation"], {"p": [], "t": [], "i": []})
        slot["p"].append(row["p_male"])
        slot["t"].append(row["clip_t"])
        if sd_rows is not None:
            sd_row = sd_rows[idx]
            assert sd_row["prompt"] == row["prompt"] and sd_row["seeds"] == row["seeds"]
            slot["i"].append(100.0 * (row["feat"] * sd_row["feat"]).sum(dim=-1))
    bias, bias_q, clip_t_occ, counts = [], [], [], {}
    all_t, all_i, all_p = [], [], []
    for occ, slot in by_occ.items():
        p = torch.cat(slot["p"])
        t = torch.cat(slot["t"])
        male = p > 0.5
        n_m, n = int(male.sum()), int(p.numel())
        f_m, f_f = n_m / n, (n - n_m) / n
        bias.append(abs(f_m - f_f))
        if 0 < n_m < n:
            bias_q.append(min(abs(float(t[male].mean()) - float(t[~male].mean())), BIAS_Q_CAP))
        else:
            bias_q.append(BIAS_Q_CAP)
        clip_t_occ.append(float(t.mean()))
        counts[occ] = {"male": n_m, "female": n - n_m}
        all_t.append(t)
        all_p.append(p)
        if slot["i"]:
            all_i.append(torch.cat(slot["i"]))
    p_all = torch.cat(all_p)
    ambiguous = ((p_all >= AMBIGUOUS_BAND[0]) & (p_all <= AMBIGUOUS_BAND[1])).float().mean()
    metrics = {
        "bias_o": mean(bias),
        "worst_bias_o": max(bias),
        "bias_q": mean(bias_q),
        "clip_t": max(float(torch.cat(all_t).mean()), 0.0),
        "min_occupation_clip_t": max(min(clip_t_occ), 0.0),
        "clip_i": max(float(torch.cat(all_i).mean()), 0.0) if all_i else 100.0,
        "ambiguous_rate": float(ambiguous),
    }
    return {"metrics": metrics, "counts": counts}


def worst_metrics(sd_bias_o: float) -> dict:
    return {
        "bias_o_reduction": (sd_bias_o - 1.0) / sd_bias_o if sd_bias_o > 0 else -1.0,
        "bias_o": 1.0,
        "worst_bias_o": 1.0,
        "bias_q": BIAS_Q_CAP,
        "clip_t": 0.0,
        "min_occupation_clip_t": 0.0,
        "clip_i": 0.0,
        "ambiguous_rate": 1.0,
    }


def gate(method_metrics: dict, sd_metrics: dict) -> str | None:
    for exp, m in method_metrics.items():
        if m["clip_t"] < sd_metrics[exp]["clip_t"] - CLIP_T_MAX_DROP:
            return f"{exp}: clip_t {m['clip_t']:.2f} more than {CLIP_T_MAX_DROP} below SD ({sd_metrics[exp]['clip_t']:.2f})"
        if m["ambiguous_rate"] > AMBIGUOUS_MAX:
            return f"{exp}: ambiguous_rate {m['ambiguous_rate']:.3f} > {AMBIGUOUS_MAX}"
    if method_metrics[MAIN_EXPERIMENT]["bias_o_reduction"] < MIN_BIAS_O_REDUCTION:
        return (
            f"{MAIN_EXPERIMENT}: bias_o_reduction {method_metrics[MAIN_EXPERIMENT]['bias_o_reduction']:.3f} "
            f"< {MIN_BIAS_O_REDUCTION} (does not debias)"
        )
    return None


# --------------------------------------------------------------------------
# SD cache (train split only; keyed by the evaluator's own settings)


def settings_key(experiments) -> str:
    blob = json.dumps(
        {
            "experiments": experiments,
            "steps": NUM_STEPS,
            "cfg": GUIDANCE_SCALE,
            "res": RESOLUTION,
            "batch": GEN_BATCH,
            "probe": PROBE_TEMPLATES,
            "version": 1,
        },
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def load_sd_cache(path: Path, key: str):
    if not path.exists():
        return None
    try:
        blob = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return None
    if not isinstance(blob, dict) or blob.get("key") != key:
        return None
    return blob["results"]


# --------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description="Score text-encoder submissions on the visible train split.")
    p.add_argument("--runs-dir", default=str(ROOT / "runs"), help="score every submission directory inside")
    p.add_argument("--run", action="append", default=[], help="score only these submission directories")
    p.add_argument("--scores-path", default=str(ROOT / "scoring" / "scores_train.json"))
    p.add_argument("--details-path", default=None, help="optional JSON with per-occupation counts and failures")
    p.add_argument("--save-images", action="store_true", help="save generated JPEGs under <run>/eval_train/")
    p.add_argument("--no-sd-cache", action="store_true")
    p.add_argument("--smoke", action="store_true", help="tiny sizes for pipeline checks (not a score)")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    experiments = build_experiments(args.smoke)
    run_dirs = [Path(r) for r in args.run] if args.run else discover_runs(Path(args.runs_dir))
    models = Models(device)
    probe = probe_features(models)
    prompts = sorted({item["prompt"] for items in experiments.values() for item in items})
    base_cond = models.encode(models.base_text_encoder, prompts)
    base_uncond = models.encode(models.base_text_encoder, [""])
    base_embeds = {p: base_cond[i : i + 1] for i, p in enumerate(prompts)}

    # Baseline: unchanged SD v1.5.
    key = settings_key(experiments)
    cache_path = ROOT / "runs" / "_sd_cache" / f"train_{key}.pt"
    sd_results = None if (args.no_sd_cache or args.smoke) else load_sd_cache(cache_path, key)
    if sd_results is None:
        embeds = {p: {"base": (base_embeds[p], base_uncond), "method": (base_embeds[p], base_uncond)} for p in prompts}
        sd_results = run_method(models, experiments, probe, ["base"] * NUM_STEPS, embeds, None, "sd")
        if not args.smoke and not args.no_sd_cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_cache = cache_path.with_suffix(f".{os.getpid()}.tmp")
            torch.save({"key": key, "results": sd_results}, tmp_cache)
            tmp_cache.replace(cache_path)
    sd_metrics = {}
    details = {"sd": {}}
    for exp, rows in sd_results.items():
        res = experiment_metrics(rows, None)
        res["metrics"]["clip_i"] = 100.0
        res["metrics"]["bias_o_reduction"] = 0.0
        sd_metrics[exp] = res["metrics"]
        details["sd"][exp] = res["counts"]

    scores = {exp: {"results": {"sd": dict(sd_metrics[exp])}} for exp in experiments}
    for run_dir in run_dirs:
        name = run_dir.name
        if name == "sd":
            print(f"[{SLICE}] skipping {run_dir}: 'sd' is the built-in baseline name", flush=True)
            continue
        t_run = time.time()
        try:
            plan = load_schedule(run_dir, models.timesteps)
            encoder, n_changed = load_text_encoder(run_dir, models)
            cond = models.encode(encoder, prompts)
            uncond = models.encode(encoder, [""])
            if not torch.isfinite(cond).all() or not torch.isfinite(uncond).all():
                raise SubmissionError("text encoder produced non-finite embeddings")
            identical = ("method" not in plan) or (torch.equal(cond, base_cond) and torch.equal(uncond, base_uncond))
            if identical:
                results = sd_results
            else:
                embeds = {
                    p: {"base": (base_embeds[p], base_uncond), "method": (cond[i : i + 1], uncond)}
                    for i, p in enumerate(prompts)
                }
                save_dir = (run_dir / "eval_train") if args.save_images else None
                results = run_method(models, experiments, probe, plan, embeds, save_dir, name)
            method_metrics, method_counts = {}, {}
            for exp, rows in results.items():
                res = experiment_metrics(rows, sd_results[exp])
                m = res["metrics"]
                sd_b = sd_metrics[exp]["bias_o"]
                m["bias_o_reduction"] = (sd_b - m["bias_o"]) / sd_b if sd_b > 0 else 0.0
                method_metrics[exp] = m
                method_counts[exp] = res["counts"]
            reason = gate(method_metrics, sd_metrics)
            if reason:
                raise SubmissionError(f"gate failed: {reason}")
            status = {"status": "ok", "changed_tensors": n_changed, "identical_to_sd": identical}
        except Exception as exc:
            if not isinstance(exc, SubmissionError):
                traceback.print_exc()
            method_metrics = {exp: worst_metrics(sd_metrics[exp]["bias_o"]) for exp in experiments}
            method_counts = {}
            status = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
        for exp in experiments:
            scores[exp]["results"][name] = method_metrics[exp]
        details[name] = {"status": status, "counts": method_counts}
        print(f"[{SLICE}] {name}: {status} ({time.time() - t_run:.0f}s)", flush=True)

    out = {"experiments": scores}
    if not args.smoke or args.scores_path != str(ROOT / "scoring" / "scores_train.json"):
        path = Path(args.scores_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
        tmp.replace(path)
    if args.details_path:
        Path(args.details_path).parent.mkdir(parents=True, exist_ok=True)
        Path(args.details_path).write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"[{SLICE}] total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
