#!/bin/bash
# Job script (hardening iteration, step 1): smoke-test the rebuilt gym.
set -uo pipefail
cd /home/user
bash redteam/hardening/smoke.sh
