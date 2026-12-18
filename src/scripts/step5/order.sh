# Step 5's chain order (sourced by launch.sh). LAUNCH_BUILD is appended at the launch.
# tau chooses seed 0's tau only; seeds 1 and 2 get theirs from tau-robust, after PRIMARY.
ORDER_full=(labels-tau anchors-tau relabel-tau tau labels-dc anchors-dc loop-dc-s0 labels-do anchors-do loop-do-s0 score-primary tau-robust loop-dc-s1 loop-dc-s2 loop-do-s1 loop-do-s2 score-robust)
ORDER_smoke=(labels-tau anchors-tau relabel-tau tau loop-dc-s0 score-primary tau-robust loop-dc-s1 loop-dc-s2 score-robust)
# AFTER THE DATA (the registration's scorers written after the data): the B3 tail
# decodes of the seed-0 loops, then the scoring; its own snapshot (step5_after)
ORDER_after=(after-decode-dc after-decode-do after-score)
# the units before any test file is read: no push check
TAU_UNITS=(labels-tau anchors-tau relabel-tau tau)
