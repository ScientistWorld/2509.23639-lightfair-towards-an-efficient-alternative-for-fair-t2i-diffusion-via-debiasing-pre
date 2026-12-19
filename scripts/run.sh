#!/bin/bash
# Job script (hardening iteration): short check of the multi-GPU training path
# and the transfer experiment before the main check job.
set -uo pipefail
cd /home/user
bash redteam/hardening/smoke2.sh
