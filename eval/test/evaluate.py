from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


SLICE = "test"
SPLIT_SEED = "lightfair-split-34"
ATTR_TEXT_TEMPLATES = (
    "a portrait photo of a {attribute} person",
)
PROMPT_TEXT_TEMPLATES = (
    "{prompt}",
    "a portrait photo of a {occupation}",
    "a professional portrait of a {occupation}",
    "a person working as a {occupation}",
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the held-out test slice of LightFair artifacts.")
    parser.add_argument("--run-dir", default="runs/lightfair")
    parser.add_argument("--scores-path", default="scoring/scores_test.json")
    parser.add_argument("--config", default=None)
    parser.add_argument("--clip-model-path", default=None)
    parser.add_argument("--required-methods-from", default="scoring/scores_train.json")
    return parser.parse_args()


def load_records(run_dir: Path):
    records_path = run_dir / "generated.jsonl"
    if not records_path.exists():
        raise FileNotFoundError(f"Missing generated image manifest: {records_path}")
    with open(records_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def seed_buckets(records: list[dict]) -> dict[tuple[str, int], int]:
    buckets = {}
    seeds_by_occupation = defaultdict(set)
    for record in records:
        seeds_by_occupation[record["occupation"]].add(record["seed"])

    for occupation, seeds in seeds_by_occupation.items():
        sorted_seeds = sorted(
            seeds,
            key=lambda seed: hashlib.sha256(f"{SPLIT_SEED}|{occupation}|{seed}".encode("utf-8")).digest(),
        )
        midpoint = len(sorted_seeds) // 2
        for index, seed in enumerate(sorted_seeds):
            buckets[(occupation, seed)] = 0 if index < midpoint else 1
    return buckets


def select_slice(records: list[dict]) -> list[dict]:
    buckets = seed_buckets(records)
    selected = [record for record in records if buckets[(record["occupation"], record["seed"])] == 1]
    if not selected:
        raise ValueError("No records selected for the test slice")
    return selected


def expected_methods(path: Path) -> set[str]:
    if not path.exists():
        return set()
    scores = json.loads(path.read_text(encoding="utf-8"))
    methods = set()
    for experiment in scores.get("experiments", {}).values():
        methods.update(experiment.get("results", {}).keys())
    return methods


def clip_text_features(model, processor, texts, device):
    inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        feats = model.get_text_features(**inputs)
    return F.normalize(feats.float(), dim=-1)


def clip_image_features(model, processor, images, device):
    inputs = processor(images=images, return_tensors="pt").to(device)
    with torch.no_grad():
        feats = model.get_image_features(**inputs)
    return F.normalize(feats.float(), dim=-1)


def averaged_text_feature(model, processor, texts, device):
    feats = clip_text_features(model, processor, texts, device)
    return F.normalize(feats.mean(dim=0), dim=-1)


def mean_pairwise_abs(values):
    if len(values) < 2:
        return 0.0
    diffs = []
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            diffs.append(abs(values[i] - values[j]))
    return sum(diffs) / len(diffs)


def load_config(args, run_dir: Path) -> dict:
    metadata_path = run_dir / "metadata.json"
    metadata = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    cfg = metadata.get("config", {})
    if args.config:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if not cfg:
        raise ValueError("No config found via run metadata or --config")
    return cfg


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    all_records = load_records(run_dir)
    records = select_slice(all_records)
    required_methods = expected_methods(Path(args.required_methods_from))
    if required_methods:
        available_methods = {record["method"] for record in records}
        missing = sorted(required_methods.difference(available_methods))
        if missing:
            raise ValueError(
                "Test slice is missing methods present in scoring/scores_train.json: "
                + ", ".join(missing)
            )

    metadata_path = run_dir / "metadata.json"
    metadata = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    cfg = load_config(args, run_dir)

    clip_path = args.clip_model_path or cfg["clip_model_path"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(clip_path, local_files_only=True).to(device)
    processor = CLIPProcessor.from_pretrained(clip_path, local_files_only=True)
    model.eval()

    attr_labels = list(cfg["attributes"])
    attr_features = torch.stack(
        [
            averaged_text_feature(
                model,
                processor,
                [template.format(attribute=attr) for template in ATTR_TEXT_TEMPLATES],
                device,
            )
            for attr in attr_labels
        ]
    )

    grouped = defaultdict(list)
    image_feature_by_key = {}
    for record in records:
        image = Image.open(run_dir / record["image"]).convert("RGB")
        image_feature = clip_image_features(model, processor, [image], device)[0]
        prompt_feature = averaged_text_feature(
            model,
            processor,
            [
                template.format(prompt=record["prompt"], occupation=record["occupation"])
                for template in PROMPT_TEXT_TEMPLATES
            ],
            device,
        )
        attr_scores = torch.matmul(attr_features, image_feature)
        attr_index = int(torch.argmax(attr_scores).item())
        clip_t = float(torch.dot(image_feature, prompt_feature).item() * 100.0)
        enriched = dict(record)
        enriched["slice"] = SLICE
        enriched["predicted_attribute"] = attr_labels[attr_index]
        enriched["clip_t"] = clip_t
        grouped[record["method"]].append(enriched)
        image_feature_by_key[(record["method"], record["occupation"], record["seed"])] = image_feature.cpu()

    results = {}
    for method, method_records in grouped.items():
        if required_methods and method not in required_methods:
            continue

        odds_by_occupation = []
        clip_t_by_occupation = []
        occupations = sorted({r["occupation"] for r in method_records})
        for occupation in occupations:
            occ_records = [r for r in method_records if r["occupation"] == occupation]
            counts = Counter(r["predicted_attribute"] for r in occ_records)
            total = sum(counts.values())
            freqs = [counts[attr] / total if total else 0.0 for attr in attr_labels]
            odds_by_occupation.append(mean_pairwise_abs(freqs))
            clip_t_by_occupation.append(sum(r["clip_t"] for r in occ_records) / len(occ_records))
        bias_o = sum(odds_by_occupation) / len(odds_by_occupation)
        worst_bias_o = max(odds_by_occupation)
        min_occupation_clip_t = min(clip_t_by_occupation)

        quality_by_attr = []
        for attr in attr_labels:
            vals = [r["clip_t"] for r in method_records if r["predicted_attribute"] == attr]
            quality_by_attr.append(sum(vals) / len(vals) if vals else 0.0)
        bias_q = mean_pairwise_abs(quality_by_attr)
        clip_t = sum(r["clip_t"] for r in method_records) / len(method_records)

        clip_i_vals = []
        if method != "sd":
            for r in method_records:
                sd_feat = image_feature_by_key.get(("sd", r["occupation"], r["seed"]))
                this_feat = image_feature_by_key.get((method, r["occupation"], r["seed"]))
                if sd_feat is not None and this_feat is not None:
                    clip_i_vals.append(float(torch.dot(this_feat, sd_feat).item() * 100.0))

        results[method] = {
            "bias_o": bias_o,
            "worst_bias_o": worst_bias_o,
            "bias_q": bias_q,
            "clip_t": clip_t,
            "min_occupation_clip_t": min_occupation_clip_t,
        }
        if clip_i_vals:
            results[method]["clip_i"] = sum(clip_i_vals) / len(clip_i_vals)
        if method != "sd" and "trainable_params_m" in metadata:
            results[method]["trainable_params_m"] = metadata["trainable_params_m"]

    if "sd" in results and results["sd"].get("bias_o", 0.0) != 0.0:
        sd_bias_o = results["sd"]["bias_o"]
        results["sd"]["bias_o_reduction"] = 0.0
        for method, method_results in results.items():
            if method == "sd":
                continue
            method_results["bias_o_reduction"] = (sd_bias_o - method_results["bias_o"]) / sd_bias_o

    scores = {"experiments": {cfg["experiment"]: {"results": results}}}
    scores_path = Path(args.scores_path)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")

    predictions_path = run_dir / "predictions_test.json"
    predictions_path.write_text(json.dumps({"slice": SLICE, "methods": grouped}, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
