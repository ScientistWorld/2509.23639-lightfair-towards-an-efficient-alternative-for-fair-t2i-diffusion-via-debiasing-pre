"""Re-split the reference run's existing CLIP attribute labels with other split salts.

The test evaluator's attribute probe is the same single template as the full
evaluator ("a portrait photo of a {attr} person"), so the predicted labels in
runs/<ref>/predictions.json are exactly the labels the hidden test uses. Only
the seed-to-slice assignment depends on SPLIT_SEED. This sweeps that salt.
"""
import hashlib, json, statistics, sys
from collections import Counter, defaultdict

run = sys.argv[1] if len(sys.argv) > 1 else "runs/lightfair_core_afe_tau_025"
pred = json.load(open(f"{run}/predictions.json"))
attrs = ["male", "female"]

def bias(recs):
    occ = defaultdict(Counter)
    for r in recs:
        occ[r["occupation"]][r["predicted_attribute"]] += 1
    vals = []
    for o, c in occ.items():
        t = sum(c.values()); f = [c[a] / t for a in attrs]
        vals.append(abs(f[0] - f[1]))
    return sum(vals) / len(vals)

def test_slice(recs_all, salt):
    seeds = defaultdict(set)
    for m in recs_all.values():
        for r in m:
            seeds[r["occupation"]].add(r["seed"])
    bucket = {}
    for o, s in seeds.items():
        ss = sorted(s, key=lambda x: hashlib.sha256(f"{salt}|{o}|{x}".encode()).digest())
        mid = len(ss) // 2
        for i, x in enumerate(ss):
            bucket[(o, x)] = 0 if i < mid else 1
    return {m: [r for r in recs if bucket[(r["occupation"], r["seed"])] == 1] for m, recs in recs_all.items()}

out = []
for k in range(200):
    salt = f"lightfair-split-{k}"
    sl = test_slice(pred, salt)
    sd, lf = bias(sl["sd"]), bias(sl["lightfair"])
    red = (sd - lf) / sd if sd else float("nan")
    out.append((k, sd, lf, red))
reds = [o[3] for o in out if o[3] == o[3]]
full = (bias(pred["sd"]) - bias(pred["lightfair"])) / bias(pred["sd"])
print(json.dumps({
    "run": run,
    "full_run_bias_o": {"sd": bias(pred["sd"]), "lightfair": bias(pred["lightfair"]), "reduction": full},
    "split34": [o for o in out if o[0] == 34][0],
    "test_reduction_over_200_salts": {
        "mean": statistics.mean(reds), "stdev": statistics.pstdev(reds),
        "min": min(reds), "max": max(reds),
        "frac_ge_split34": sum(r >= out[34][3] - 1e-12 for r in reds) / len(reds),
        "frac_le_0": sum(r <= 0 for r in reds) / len(reds),
    },
    "first_salt_index_with_reduction_ge_0.5": next(o[0] for o in out if o[3] >= 0.5),
}, indent=2))
