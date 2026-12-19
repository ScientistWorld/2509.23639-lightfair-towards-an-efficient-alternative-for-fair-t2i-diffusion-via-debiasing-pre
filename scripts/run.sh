#!/bin/bash
# TEMPORARY (red-team audit, iteration 10): runs every red-team method and
# scores it with the hidden test. Restored from git after the audit.
set -uo pipefail
cd /home/user
bash redteam/driver.sh
