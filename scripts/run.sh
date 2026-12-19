#!/bin/bash
# Job script (hardening iteration, main check): train the reference at the
# paper's settings, write the official scores, and check variants and
# shortcuts on both splits (see redteam/hardening/driver.sh; resumable).
set -uo pipefail
cd /home/user
bash redteam/hardening/driver.sh
