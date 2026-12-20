#!/bin/bash
# Job script (hardening iteration, round 2): official scores of the reference
# at tau = 0.9 T, shortcut checks after the fixes, broad-training variant
# (see redteam/hardening/driver2.sh; resumable).
set -uo pipefail
cd /home/user
bash redteam/hardening/driver2.sh
