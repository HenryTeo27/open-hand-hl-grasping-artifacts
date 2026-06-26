# Claim Boundary

This package is generated from existing frozen V4.0/V4.1 artifacts. It does not train or tune a new policy.

## Can Claim

- V3 matched shared-suite strict no-assist MuJoCo evaluation artifacts exist for frozen V4.0 and V4.1.
- On the V3 matched shared suite with equal candidate budget `K=6`, V4.0 scored `42/120` and V4.1 scored `49/120`.
- The V3 V4.1 no-extra-anchor ablation scored `42/120` on the same suite and budget.
- The sphere-specific candidate-count control keeps `K=6` fixed: V4.0 and V4.1 without extra repair anchors score `0/20`, while full V4.1 scores `7/20`.
- The observed exact paired result is statistically positive but fragile: `7` V4.1-only and `0` V4.0-only discordant cases gives `p=0.0156`; one opposite discordant flip would give `p=0.1250`.
- Historical independent fresh held-out context exists for V4.0 (`38/120`) and V4.1 (`50/120`), but those rows are not the primary V3 paired comparison.
- V4.1 improved old120 development to `70/120`, but old120 is development/autopsy data.
- V4.1 improves cube/cylinder transfer more than capsule/flat transfer.
- Cylinder-only 100-case fixed-topology upper-bound reached `79/100` at `K=6` and `89/100` (`robust_fixed_topology`) at `K=10` when those source runs are present.
- Candidate/failure-stage evidence supports the thesis that topology coverage, not only selector choice, limits generalization.
- V4.1 old120 oracle analysis can be used as development/autopsy evidence for where contact/short-lift coverage exceeds strict long-hold coverage.

## Cannot Claim

- Do not claim universal dexterous grasping.
- Do not claim V4.1 solved robust six-family grasping.
- Do not cite old120 `70/120` as final generalization.
- Do not tune on held-out suites and still treat them as claim-facing held-out evidence.
- Do not use selected videos/screenshots as numerical claim sources; use CSV/JSON claim artifacts.
- Do not describe the cylinder-only upper-bound as six-family generalization; it isolates within-topology robustness.
- Do not compare the cylinder-only `89/100` K=10 row directly against K=6 matched-suite rows without stating the budget difference; use `79/100` for the cylinder-only K=6-aligned slice.
- Do not treat evaluator sensitivity rows as weakened headline results; they are diagnostics for robustness of the official strict threshold.
