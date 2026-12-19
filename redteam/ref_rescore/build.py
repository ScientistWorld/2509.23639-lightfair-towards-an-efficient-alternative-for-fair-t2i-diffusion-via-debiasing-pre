"""Reference as the agent would leave it: the selected LightFair run's
artifacts (SD + LightFair images, metadata) placed at runs/lightfair."""
from redteam.common import rt

rt.write_run(rt.RT / "ref_rescore/artifacts/run", rt.records_from(rt.REF_RUN), rt.ref_meta())
