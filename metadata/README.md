# Open-Source Hand HL Grasping Paper

This directory contains the V5.1 arXiv/TechRxiv-style paper draft for the open-source MuJoCo Menagerie / Allegro hand HL grasping study.

The public/reviewer-facing artifact folder is:

```text
../open_hand_hl_grasping_artifacts/
```

It contains the V5.1 PDF, LaTeX source zip, paper-facing evidence package, generated figures/tables, selected replay media, and a SHA256 manifest.

## Regenerate Paper Assets

From the repository root:

```powershell
python -B open-hand-hl-grasping-paper\scripts\reproduce_paper_assets.py
```

The script reads:

```text
results/open_hand_hl/paper_evidence/v4_v41_evidence_latest
```

and writes LaTeX tables plus PDF/PNG figures into:

```text
open-hand-hl-grasping-paper/paper/tables
open-hand-hl-grasping-paper/paper/figures
```

## Build PDF

```powershell
cd C:\Users\User\project\Dexterous-Hand-Control-Sim\open-hand-hl-grasping-paper\paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
start main.pdf
```

## Claim Boundary

- Matched shared-suite V4.0, equal candidate budget K=6: `42/120`
- Matched shared-suite V4.1, equal candidate budget K=6: `49/120`
- V4.1 no-extra-anchor ablation, same suite and K=6: `42/120`
- Sphere candidate-count control at K=6: V4.0 `0/20`, V4.1 without extra repair anchors `0/20`, full V4.1 `7/20`
- Paired-test fragility: observed `7` V4.1-only / `0` V4.0-only gives exact `p=0.0156`; one opposite discordant flip would give `p=0.1250`
- Historical V4.0 fresh held-out context: `38/120`
- Historical V4.1 fresh held-out context: `50/120`
- V4.1 old120: `70/120`, development/autopsy only
- Cylinder-only fixed-topology upper bound: `79/100` at K=6 and `89/100` at K=10

Use the matched shared-suite result as the main V4.0/V4.1 comparison. Do not cite the old120 result as final held-out evidence. Do not use screenshots or replay frames as numerical evidence.
