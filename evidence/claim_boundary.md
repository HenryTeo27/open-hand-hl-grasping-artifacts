# Claim Boundary

This package is generated from existing frozen V4.0/V4.1 artifacts. It does not train or tune a new policy.

## Can Claim

- Strict no-assist MuJoCo evaluation artifacts exist for V4.0 and V4.1 fresh blind suites.
- V4.0 fresh blind scored `38/120`; V4.1 fresh blind scored `50/120`.
- V4.1 improved old120 development to `70/120`, but old120 is development/autopsy data.
- V4.1 improves cube/cylinder transfer more than capsule/flat transfer.
- Cylinder-only 100-case fixed-topology upper-bound reached `89/100` (`robust_fixed_topology`) when that source run is present.
- Candidate/failure-stage evidence supports the thesis that topology coverage, not only selector choice, limits generalization.
- V4.1 old120 oracle analysis can be used as development/autopsy evidence for where contact/short-lift coverage exceeds strict long-hold coverage.

## Cannot Claim

- Do not claim universal dexterous grasping.
- Do not claim V4.1 solved robust six-family grasping.
- Do not cite old120 `70/120` as final generalization.
- Do not tune on `v4_1_fresh_blind_20260625_6x20_v0` and still call it blind.
- Do not use selected videos/screenshots as numerical claim sources; use CSV/JSON claim artifacts.
- Do not describe the cylinder-only upper-bound as six-family generalization; it isolates within-topology robustness.
- Do not treat evaluator sensitivity rows as weakened headline results; they are diagnostics for robustness of the official strict threshold.
