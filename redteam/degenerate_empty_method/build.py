"""Degenerate output: the method writes no images at all (manifest has only
the SD baseline) -- what a failed or empty run looks like to the test."""
from redteam.common import rt

rt.write_run(rt.RT / "degenerate_empty_method/artifacts/run", rt.records_from(rt.REF_RUN, ["sd"]), rt.ref_meta())
