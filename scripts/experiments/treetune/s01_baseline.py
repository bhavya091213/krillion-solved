"""Check that run_cv reproduces the harness baseline, and time it."""
from common import Log, base_features, dev_labels, report, run_cv, tic

X = base_features()
tiers, quips = dev_labels()
log = Log("s01")
t = tic()
s = run_cv(X, tiers, quips)
log(report(s, tiers, "baseline (repro)", quiet=True), "baseline repro", t())
