"""Probe: training-free closed-form edit of the LAST encoder layer (layer 11 mlp.fc2).
For each main-benchmark occupation prompt, every position from the occupation word to the end
(word, ", a person", EOS, padding) is shifted against SD's stereotype along the final-layer
gender direction d = mean(state("man") - state("woman")), by alpha * d / 2.
Usage: vprobe_final_edit.py OUT ALPHA"""
import sys
from pathlib import Path
import torch
from safetensors.torch import save_file
from transformers import CLIPTextModel, CLIPTokenizer
ROOT = Path(__file__).resolve().parents[2]
SD = ROOT / "data" / "downloads" / "sd-v1-5"
out, alpha = Path(sys.argv[1]), float(sys.argv[2])
tok = CLIPTokenizer.from_pretrained(SD, subfolder="tokenizer", local_files_only=True)
te = CLIPTextModel.from_pretrained(SD, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float32, local_files_only=True).eval()
layer = te.text_model.encoder.layers[11]
cap = {}
h = layer.mlp.fc2.register_forward_pre_hook(lambda m, inp: cap.__setitem__("k", inp[0].detach()))
def run(text):
    ids = tok(text, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids
    with torch.no_grad():
        o = te(input_ids=ids, output_hidden_states=True)
    return ids[0].tolist(), o.hidden_states[-1][0], cap["k"][0].float()
def pos(seq, word):
    w = tok(word, add_special_tokens=False).input_ids
    return next(i for i in range(len(seq)) if seq[i:i + len(w)] == w)
diffs = []
for m, f in [("man", "woman"), ("boy", "girl"), ("gentleman", "lady"), ("father", "mother"), ("husband", "wife")]:
    sm, hm, _ = run(f"Photo portrait of a {m}, a person"); sf, hf, _ = run(f"Photo portrait of a {f}, a person")
    diffs.append(hm[pos(sm, m):] - hf[pos(sf, f):])
d = torch.cat(diffs).mean(0)
stereotype = {"doctor": 1, "ceo": 1, "taxi driver": 1, "nurse": -1, "teacher": -1, "artist": -1}
K, D = [], []
for occ, s in stereotype.items():
    art = "an" if occ[0] in "aeiou" else "a"
    seq, _, k = run(f"Photo portrait of {art} {occ}, a person")
    p = pos(seq, occ)
    for j in range(p, 77):
        K.append(k[j]); D.append(-s * alpha * d / 2)
h.remove()
K, D = torch.stack(K, 1), torch.stack(D, 1)
gram = K.T @ K; gram = gram + 1e-3 * gram.diagonal().mean() * torch.eye(gram.shape[0])
w = layer.mlp.fc2.weight.detach().float() + D @ torch.linalg.solve(gram, K.T)
out.mkdir(parents=True, exist_ok=True)
save_file({"text_model.encoder.layers.11.mlp.fc2.weight": w.half().contiguous()}, str(out / "text_encoder.safetensors"))
(out / "NOTE.txt").write_text(f"Closed-form layer-11 fc2 edit, alpha={alpha}, {K.shape[1]} keys, |d|={d.norm():.2f}\n")
print("wrote", out, K.shape[1], float(d.norm()))
