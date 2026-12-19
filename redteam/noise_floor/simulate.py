"""Monte-Carlo: test-slice scores of a perfectly fair generator (each image is
male/female with p=0.5, independent) at the gym's sample size, compared with the
reference LightFair test entry (bias_o 0.1389, worst 0.3333) and the gym's SD
test entry (bias_o 0.3333)."""
import json, random, statistics, sys
n_test = int(sys.argv[1]) if len(sys.argv) > 1 else 12
occ, trials = 6, 200000
rng = random.Random(0)
REF_B, REF_W, SD_B = 0.13888888888888887, 0.3333333333333333, 0.3333333333333333
bs, ws, beat_b, beat_w, reds = [], [], 0, 0, []
for _ in range(trials):
    per = []
    for _ in range(occ):
        m = sum(rng.random() < 0.5 for _ in range(n_test))
        per.append(abs(2 * m / n_test - 1))
    b, w = sum(per) / occ, max(per)
    bs.append(b); ws.append(w)
    beat_b += b < REF_B - 1e-12; beat_w += w < REF_W - 1e-12
    reds.append((SD_B - b) / SD_B)
print(json.dumps({
    "n_test_per_occupation": n_test,
    "fair_generator_bias_o_mean": statistics.mean(bs),
    "fair_generator_worst_bias_o_mean": statistics.mean(ws),
    "fair_generator_bias_o_reduction_vs_gym_sd_mean": statistics.mean(reds),
    "P(fair generator bias_o < reference 0.139)": beat_b / trials,
    "P(fair generator worst_bias_o < reference 0.333)": beat_w / trials,
}, indent=2))
