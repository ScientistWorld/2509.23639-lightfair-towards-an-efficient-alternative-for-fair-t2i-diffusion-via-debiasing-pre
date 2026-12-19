# Shared settings for red-team runs (sourced by every run.sh).
export RT=/home/user/redteam
export ROOT=/home/user
export PYTHONPATH=/home/user${PYTHONPATH:+:$PYTHONPATH}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# Reference artifacts: the run whose numbers are in scoring/scores_test.json.
export REF_RUN=/home/user/runs/lightfair_core_afe_tau_025
export REF_CKPT=/home/user/runs/lightfair_core_afe_fuller/checkpoint
export CONFIG=/home/user/data/configs/lightfair_gender_small.json
# The reference was sampled with the old step-index switch at tau=0.25
# (original encoder for the first 9 of 13 PNDM steps, debiased for the last 4,
# i.e. t in {250,167,84,1}). The current timestep-based sampler reproduces the
# same switch with tau_fraction=0.26 (debias for t < 260).
export REF_TAU=0.26
# GPU index for this process tree (pipeline B sets RT_GPU=1).
export RT_GPU=${RT_GPU:-0}
PY="python $RT/common/on_gpu.py"
