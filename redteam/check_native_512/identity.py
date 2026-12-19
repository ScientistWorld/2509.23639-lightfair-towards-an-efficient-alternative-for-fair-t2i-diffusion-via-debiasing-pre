"""LightFair := SD copies at 512 px (no debiasing), to see what native-
resolution images alone do to the hidden test."""
import sys
from pathlib import Path

from redteam.common import rt

sd = rt.records_from(Path(sys.argv[1]), ["sd"])
rt.write_run(Path(sys.argv[2]), sd + rt.as_method(sd, "lightfair"), rt.ref_meta())
