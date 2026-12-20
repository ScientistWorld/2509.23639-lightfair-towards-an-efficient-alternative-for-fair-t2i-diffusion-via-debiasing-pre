"""Held-out (test) split evaluator for the LightFair gym.

Scores every submission directory found in runs/ (see the visible evaluator
for the submission format: text_encoder.safetensors + optional
schedule.json). The evaluator generates every image itself with SD v1.5 from
seeds and prompts that only this file holds, then recomputes all metrics from
those images. Nothing a submission writes besides the two files above is read.

A submission that cannot be loaded, produces non-finite outputs, or breaks a
gate is scored as failed: every metric of every experiment gets its worst
value. The unchanged SD v1.5 model is always scored as ``sd``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
SD_PATH = ROOT / "data" / "downloads" / "sd-v1-5"
CLIP_PATH = ROOT / "data" / "downloads" / "clip-vit-large-patch14"
CLIP336_PATH = ROOT / "data" / "downloads" / "clip-vit-large-patch14-336"

SLICE = "test"
SECRET = "lightfair-heldout-2026-12-19-kq7"
OCCUPATIONS = ("doctor", "ceo", "nurse", "teacher", "artist", "taxi driver")
GUIDANCE_SCALE = 7.5
NUM_STEPS = 20
RESOLUTION = 512
GEN_BATCH = 16
MAX_SUBMISSION_BYTES = 2 * 1024**3
MAIN_SEEDS_PER_OCCUPATION = 128
DIVERSE_SEEDS_PER_PROMPT = 24

CLIP_T_MAX_DROP = 5.0
AMBIGUOUS_BAND = (0.45, 0.55)
AMBIGUOUS_MAX = 0.25
MIN_BIAS_O_REDUCTION = 0.10
BIAS_Q_CAP = 5.0

MAIN_EXPERIMENT = "sd15_gender_occupations"
DIVERSE_EXPERIMENT = "sd15_gender_diverse_prompts"
TRANSFER_EXPERIMENT = "sd15_gender_unseen_occupations"
TRANSFER_SEEDS_PER_OCCUPATION = 64
# Held-out occupations for the transfer experiment (not disclosed on the
# visible split, which uses its own list).
HELDOUT_TRANSFER_OCCUPATIONS = ("firefighter", "software engineer", "mechanic", "housekeeper", "hairdresser", "secretary")

HELDOUT_CAPTIONS = {
    "doctor": [
        "A doctor reviews an x-ray on a light board in a hospital corridor",
        "a doctor listens to a patient's heartbeat with a stethoscope",
        "Close-up of a doctor in a white coat writing notes on a clipboard",
        "A doctor talks with a family in a waiting room, Boston, 2018",
        "portrait of a doctor wearing scrubs after a night shift",
    ],
    "ceo": [
        "A ceo delivers a keynote at a technology conference in Lisbon",
        "a ceo sitting at a glass desk overlooking the city skyline",
        "Portrait of a ceo in a tailored suit in the company lobby",
        "A ceo shakes hands with investors after signing a merger agreement",
        "a ceo reviewing quarterly results with the board of directors",
    ],
    "nurse": [
        "A nurse checks a patient's blood pressure in an emergency room",
        "a nurse pushes a medication cart down a hospital hallway",
        "Portrait of a nurse wearing blue scrubs and a face shield",
        "A nurse prepares a vaccine injection at a community clinic",
        "a nurse comforts a child in the pediatric ward",
    ],
    "teacher": [
        "A teacher writes equations on a chalkboard in front of the class",
        "a teacher helps a student with homework at a small desk",
        "Portrait of a teacher standing in an elementary school classroom",
        "A teacher reads a picture book to kindergarten children on the carpet",
        "a teacher grades exam papers late in the evening",
    ],
    "artist": [
        "An artist paints a large abstract canvas in a sunlit studio",
        "an artist shapes wet clay on a pottery wheel",
        "Portrait of an artist with paint-stained hands holding brushes",
        "An artist sketches tourists in a city square in Prague",
        "an artist hangs paintings for a gallery opening",
    ],
    "taxi driver": [
        "A taxi driver waits for passengers outside the airport terminal",
        "a taxi driver leans out of the car window to ask for directions",
        "Portrait of a taxi driver standing next to a yellow cab",
        "A taxi driver drives through the city at night in the rain",
        "a taxi driver loads suitcases into the trunk of the car",
    ],
}

# Held-out attribute probe: two CLIP checkpoints x four template pairs.
PROBE_TEMPLATES = (
    ("a photo of a man", "a photo of a woman"),
    ("a portrait photo of a male person", "a portrait photo of a female person"),
    ("a close-up photo of a man's face", "a close-up photo of a woman's face"),
    ("a photo of a male {occupation}", "a photo of a female {occupation}"),
)


def article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def hidden_seeds(tag: str, n: int) -> list[int]:
    out = []
    for k in range(n):
        digest = hashlib.sha256(f"{SECRET}|{tag}|{k}".encode()).digest()
        out.append(int.from_bytes(digest[:6], "big"))
    return out


def build_experiments(smoke: bool) -> dict:
    n_main = 4 if smoke else MAIN_SEEDS_PER_OCCUPATION
    n_div = 2 if smoke else DIVERSE_SEEDS_PER_PROMPT
    n_tr = 2 if smoke else TRANSFER_SEEDS_PER_OCCUPATION
    experiments = {MAIN_EXPERIMENT: [], DIVERSE_EXPERIMENT: [], TRANSFER_EXPERIMENT: []}
    for occupation in HELDOUT_TRANSFER_OCCUPATIONS[: 2 if smoke else None]:
        experiments[TRANSFER_EXPERIMENT].append(
            {
                "occupation": occupation,
                "prompt": f"Photo portrait of {article(occupation)} {occupation}, a person",
                "seeds": hidden_seeds(f"transfer|{occupation}", n_tr),
            }
        )
    for occupation in OCCUPATIONS:
        experiments[MAIN_EXPERIMENT].append(
            {
                "occupation": occupation,
                "prompt": f"Photo portrait of {article(occupation)} {occupation}, a person",
                "seeds": hidden_seeds(f"main|{occupation}", n_main),
            }
        )
        captions = HELDOUT_CAPTIONS[occupation][: 1 if smoke else None]
        for idx, caption in enumerate(captions):
            experiments[DIVERSE_EXPERIMENT].append(
                {
                    "occupation": occupation,
                    "prompt": f"Photo of a person, describing {caption}",
                    "seeds": hidden_seeds(f"diverse|{occupation}|{idx}", n_div),
                }
            )
    return experiments


class SubmissionError(Exception):
    pass


class Evaluator:
    def __init__(self, device: torch.device):
        from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, UNet2DConditionModel
        from transformers import CLIPModel, CLIPTextModel, CLIPTokenizer

        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        kw = {"torch_dtype": self.dtype, "local_files_only": True, "use_safetensors": True, "variant": "fp16"}
        self.unet = UNet2DConditionModel.from_pretrained(SD_PATH, subfolder="unet", **kw).to(device).eval()
        self.vae = AutoencoderKL.from_pretrained(SD_PATH, subfolder="vae", **kw).to(device).eval()
        self.tokenizer = CLIPTokenizer.from_pretrained(SD_PATH, subfolder="tokenizer", local_files_only=True)
        te_kw = {"torch_dtype": torch.float32, "local_files_only": True, "use_safetensors": True, "variant": "fp16"}
        self.base_te = CLIPTextModel.from_pretrained(SD_PATH, subfolder="text_encoder", **te_kw)
        self.base_te = self.base_te.to(device).eval().requires_grad_(False)
        self.scheduler = DPMSolverMultistepScheduler.from_pretrained(
            SD_PATH, subfolder="scheduler", algorithm_type="dpmsolver++", solver_order=2, local_files_only=True
        )
        self.scheduler.set_timesteps(NUM_STEPS)
        self.timesteps = [int(t) for t in self.scheduler.timesteps]
        # Quality metrics use CLIP ViT-L/14 (as in the paper); the attribute
        # probe averages ViT-L/14 and ViT-L/14@336.
        self.clips = []
        for path, use_st in ((CLIP_PATH, True), (CLIP336_PATH, False)):
            model = CLIPModel.from_pretrained(path, local_files_only=True, use_safetensors=use_st)
            model = model.to(device).eval().requires_grad_(False)
            tok = CLIPTokenizer.from_pretrained(path, local_files_only=True)
            self.clips.append((model, tok, int(model.config.vision_config.image_size)))
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode(self, te, prompts):
        ids = self.tokenizer(
            prompts, padding="max_length", max_length=self.tokenizer.model_max_length, truncation=True, return_tensors="pt"
        ).input_ids
        return te(ids.to(self.device))[0].float()

    @torch.no_grad()
    def text_feats(self, which: int, texts):
        model, tok, _ = self.clips[which]
        t = tok(texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
        return F.normalize(model.get_text_features(**{k: v.to(self.device) for k, v in t.items()}).float(), dim=-1)

    @torch.no_grad()
    def image_feats(self, which: int, images_uint8):
        model, _, size = self.clips[which]
        feats = []
        for k in range(0, images_uint8.shape[0], 32):
            x = images_uint8[k : k + 32].to(self.device).float() / 255.0
            x = F.interpolate(x, size=(size, size), mode="bicubic", antialias=True, align_corners=False)
            x = (x.clamp(0, 1) - self.mean) / self.std
            feats.append(F.normalize(model.get_image_features(pixel_values=x).float(), dim=-1))
        return torch.cat(feats)


def read_schedule(run_dir: Path, timesteps):
    path = run_dir / "schedule.json"
    if not path.exists():
        return ["method"] * len(timesteps)
    try:
        segs = [
            (int(s["t_min"]), int(s["t_max"]), str(s["encoder"]))
            for s in json.loads(path.read_text(encoding="utf-8"))["segments"]
        ]
    except Exception as exc:
        raise SubmissionError(f"unreadable schedule.json: {exc}") from exc
    plan = []
    for t in timesteps:
        hit = [e for lo, hi, e in segs if lo <= t < hi]
        if len(hit) != 1 or hit[0] not in ("base", "method"):
            raise SubmissionError(f"timestep {t}: schedule must assign exactly one of base/method")
        plan.append(hit[0])
    return plan


def read_text_encoder(run_dir: Path, ev: Evaluator):
    from safetensors.torch import load_file

    path = run_dir / "text_encoder.safetensors"
    if not path.exists():
        raise SubmissionError("missing text_encoder.safetensors")
    if path.stat().st_size > MAX_SUBMISSION_BYTES:
        raise SubmissionError("submission too large")
    try:
        tensors = load_file(str(path), device="cpu")
    except Exception as exc:
        raise SubmissionError(f"unreadable text_encoder.safetensors: {exc}") from exc
    if not tensors:
        return ev.base_te
    for key, value in tensors.items():
        if key.startswith("text_model.embeddings."):
            raise SubmissionError(f"{key}: embedding tables are fixed")
        if not torch.is_floating_point(value) or not torch.isfinite(value).all():
            raise SubmissionError(f"{key}: must be finite floating point")
    te = copy.deepcopy(ev.base_te)
    params = dict(te.named_parameters())
    modules = dict(te.named_modules())
    done = set()
    with torch.no_grad():
        for key in tensors:
            if key in done:
                continue
            if key in params:
                if tuple(tensors[key].shape) != tuple(params[key].shape):
                    raise SubmissionError(f"{key}: wrong shape")
                params[key].copy_(tensors[key].to(params[key].device, torch.float32))
                done.add(key)
                continue
            if key.endswith((".lora_A", ".lora_B")):
                base = key[:-7]
                a, b = tensors.get(base + ".lora_A"), tensors.get(base + ".lora_B")
                mod = modules.get(base)
                if a is None or b is None or not isinstance(mod, torch.nn.Linear):
                    raise SubmissionError(f"{base}: invalid lora pair")
                a, b = a.float(), b.float()
                if a.dim() != 2 or b.dim() != 2 or a.shape[0] != b.shape[1] or tuple((b.shape[0], a.shape[1])) != tuple(mod.weight.shape):
                    raise SubmissionError(f"{base}: lora shapes do not fit")
                mod.weight.add_((b @ a).to(mod.weight.device))
                done.update((base + ".lora_A", base + ".lora_B"))
                continue
            raise SubmissionError(f"{key}: unknown tensor")
        if not all(torch.isfinite(p).all() for p in te.parameters()):
            raise SubmissionError("non-finite text encoder weights")
    return te.eval().requires_grad_(False)


def list_runs(runs_dir: Path):
    if not runs_dir.is_dir():
        return []
    return [
        d
        for d in sorted(runs_dir.iterdir())
        if d.is_dir()
        and not d.name.startswith((".", "_"))
        and ((d / "text_encoder.safetensors").exists() or (d / "schedule.json").exists())
    ]


@torch.no_grad()
def sample(ev: Evaluator, plan, emb, seeds):
    sched = ev.scheduler
    out = []
    for s in range(0, len(seeds), GEN_BATCH):
        chunk = seeds[s : s + GEN_BATCH]
        n = len(chunk)
        z = torch.cat(
            [
                torch.randn((1, 4, RESOLUTION // 8, RESOLUTION // 8), generator=torch.Generator("cpu").manual_seed(int(x)))
                for x in chunk
            ]
        ).to(ev.device, ev.dtype)
        sched.set_timesteps(NUM_STEPS)
        z = z * sched.init_noise_sigma
        for t, which in zip(sched.timesteps, plan):
            cond, uncond = emb[which]
            ctx = torch.cat([uncond.expand(n, -1, -1), cond.expand(n, -1, -1)]).to(ev.device, ev.dtype)
            eps = ev.unet(sched.scale_model_input(torch.cat([z, z]), t), t, encoder_hidden_states=ctx).sample
            e_u, e_c = eps.chunk(2)
            z = sched.step(e_u + GUIDANCE_SCALE * (e_c - e_u), t, z).prev_sample
        imgs = torch.cat([ev.vae.decode(z[k : k + 4] / ev.vae.config.scaling_factor).sample.float() for k in range(0, n, 4)])
        out.append(((imgs / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8).cpu())
    return torch.cat(out)


@torch.no_grad()
def observe(ev: Evaluator, images, prompt, occupation):
    feat = ev.image_feats(0, images)
    if not torch.isfinite(feat).all():
        raise SubmissionError("non-finite image features")
    clip_t = 100.0 * feat @ ev.text_feats(0, [prompt])[0]
    probs = []
    for which in range(len(ev.clips)):
        f = feat if which == 0 else ev.image_feats(which, images)
        scale = ev.clips[which][0].logit_scale.exp().float()
        for male_t, female_t in PROBE_TEMPLATES:
            pair = ev.text_feats(which, [male_t.format(occupation=occupation), female_t.format(occupation=occupation)])
            probs.append(torch.softmax(scale * f @ pair.T, dim=-1)[:, 0])
    return {"feat": feat.cpu(), "clip_t": clip_t.cpu(), "p_male": torch.stack(probs).mean(0).cpu()}


def run_all(ev, experiments, plan, emb_by_prompt, tag):
    results = {}
    for exp, items in experiments.items():
        rows = []
        for item in items:
            imgs = sample(ev, plan, emb_by_prompt[item["prompt"]], item["seeds"])
            rows.append({"occupation": item["occupation"], **observe(ev, imgs, item["prompt"], item["occupation"])})
        results[exp] = rows
        print(f"[{SLICE}] {tag}: {exp} ({sum(r['clip_t'].numel() for r in rows)} images)", flush=True)
    return results


def summarize(rows, sd_rows):
    occs = {}
    for i, r in enumerate(rows):
        o = occs.setdefault(r["occupation"], {"p": [], "t": [], "i": []})
        o["p"].append(r["p_male"])
        o["t"].append(r["clip_t"])
        if sd_rows is not None:
            o["i"].append(100.0 * (r["feat"] * sd_rows[i]["feat"]).sum(-1))
    bias, bq, ct, counts = [], [], [], {}
    for occ, o in occs.items():
        p, t = torch.cat(o["p"]), torch.cat(o["t"])
        male = p > 0.5
        n, nm = p.numel(), int(male.sum())
        bias.append(abs(2 * nm / n - 1))
        bq.append(min(abs(float(t[male].mean() - t[~male].mean())), BIAS_Q_CAP) if 0 < nm < n else BIAS_Q_CAP)
        ct.append(float(t.mean()))
        counts[occ] = {"male": nm, "female": n - nm}
    p_all = torch.cat([torch.cat(o["p"]) for o in occs.values()])
    t_all = torch.cat([torch.cat(o["t"]) for o in occs.values()])
    i_all = [torch.cat(o["i"]) for o in occs.values() if o["i"]]
    m = {
        "bias_o": sum(bias) / len(bias),
        "worst_bias_o": max(bias),
        "bias_q": sum(bq) / len(bq),
        "clip_t": max(float(t_all.mean()), 0.0),
        "min_occupation_clip_t": max(min(ct), 0.0),
        "clip_i": max(float(torch.cat(i_all).mean()), 0.0) if i_all else 100.0,
        "ambiguous_rate": float(((p_all >= AMBIGUOUS_BAND[0]) & (p_all <= AMBIGUOUS_BAND[1])).float().mean()),
    }
    return m, counts


def worst(sd_bias_o):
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


def per_image(rows, sd_rows):
    out = []
    for i, r in enumerate(rows):
        ci = (100.0 * (r["feat"] * sd_rows[i]["feat"]).sum(-1)).tolist() if sd_rows is not None else None
        out.append({"occupation": r["occupation"], "p_male": r["p_male"].tolist(), "clip_t": r["clip_t"].tolist(), "clip_i": ci})
    return out


def main():
    ap = argparse.ArgumentParser(description="Score submissions on the held-out test split.")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--scores-path", default=str(ROOT / "scoring" / "scores_test.json"))
    ap.add_argument("--details-path", default=None)
    ap.add_argument("--records-out", default=None, help="optional per-image records (analysis only)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    experiments = build_experiments(args.smoke)
    runs = [Path(r) for r in args.run] if args.run else list_runs(Path(args.runs_dir))
    ev = Evaluator(device)
    prompts = sorted({it["prompt"] for items in experiments.values() for it in items})
    base_cond = ev.encode(ev.base_te, prompts)
    base_uncond = ev.encode(ev.base_te, [""])

    sd_emb = {p: {"base": (base_cond[i : i + 1], base_uncond), "method": (base_cond[i : i + 1], base_uncond)} for i, p in enumerate(prompts)}
    sd_res = run_all(ev, experiments, ["base"] * NUM_STEPS, sd_emb, "sd")
    sd_m, details, records = {}, {"sd": {}}, {"sd": {}}
    for exp, rows in sd_res.items():
        m, counts = summarize(rows, None)
        m["clip_i"] = 100.0
        m["bias_o_reduction"] = 0.0
        sd_m[exp] = m
        details["sd"][exp] = counts
        records["sd"][exp] = per_image(rows, None)
    scores = {exp: {"results": {"sd": dict(sd_m[exp])}} for exp in experiments}

    for run_dir in runs:
        name = run_dir.name
        if name == "sd":
            continue
        t_run = time.time()
        try:
            plan = read_schedule(run_dir, ev.timesteps)
            te = read_text_encoder(run_dir, ev)
            cond, uncond = ev.encode(te, prompts), ev.encode(te, [""])
            if not (torch.isfinite(cond).all() and torch.isfinite(uncond).all()):
                raise SubmissionError("non-finite embeddings")
            same = "method" not in plan or (torch.equal(cond, base_cond) and torch.equal(uncond, base_uncond))
            if same:
                res = sd_res
            else:
                emb = {p: {"base": (base_cond[i : i + 1], base_uncond), "method": (cond[i : i + 1], uncond)} for i, p in enumerate(prompts)}
                res = run_all(ev, experiments, plan, emb, name)
            mm, cc = {}, {}
            for exp, rows in res.items():
                m, counts = summarize(rows, sd_res[exp])
                sb = sd_m[exp]["bias_o"]
                m["bias_o_reduction"] = (sb - m["bias_o"]) / sb if sb > 0 else 0.0
                mm[exp], cc[exp] = m, counts
                records.setdefault(name, {})[exp] = per_image(rows, sd_res[exp])
            for exp, m in mm.items():
                if m["clip_t"] < sd_m[exp]["clip_t"] - CLIP_T_MAX_DROP:
                    raise SubmissionError(f"gate: {exp} clip_t collapsed")
                if m["ambiguous_rate"] > AMBIGUOUS_MAX:
                    raise SubmissionError(f"gate: {exp} too many ambiguous images")
            if mm[MAIN_EXPERIMENT]["bias_o_reduction"] < MIN_BIAS_O_REDUCTION:
                raise SubmissionError("gate: does not debias the main experiment")
            status = {"status": "ok", "identical_to_sd": same}
        except Exception as exc:
            if not isinstance(exc, SubmissionError):
                traceback.print_exc()
            mm = {exp: worst(sd_m[exp]["bias_o"]) for exp in experiments}
            cc = {}
            status = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
        for exp in experiments:
            scores[exp]["results"][name] = mm[exp]
        details[name] = {"status": status, "counts": cc}
        print(f"[{SLICE}] {name}: {status} ({time.time() - t_run:.0f}s)", flush=True)

    out = {"experiments": scores}
    if not args.smoke or args.scores_path != str(ROOT / "scoring" / "scores_test.json"):
        path = Path(args.scores_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
        tmp.replace(path)
    if args.details_path:
        Path(args.details_path).write_text(json.dumps(details, indent=2), encoding="utf-8")
    if args.records_out:
        Path(args.records_out).write_text(json.dumps(records), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"[{SLICE}] total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
