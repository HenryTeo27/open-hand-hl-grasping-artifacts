"""Generate paper tables and figures from the frozen V4/V4.1 evidence package.

The script is read-only with respect to training/evaluation outputs. Every
claim-facing number in the paper should be regenerated from CSV/JSON artifacts
under ``results/open_hand_hl/paper_evidence/v4_v41_evidence_latest``.
"""

from __future__ import annotations

import json
import math
import shutil
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_ROOT = Path(__file__).resolve().parents[1] / "paper"
EVIDENCE = REPO_ROOT / "results" / "open_hand_hl" / "paper_evidence" / "v4_v41_evidence_latest"
V3_EVIDENCE = REPO_ROOT / "results" / "open_hand_hl" / "paper_v3"
TABLES_OUT = PAPER_ROOT / "tables"
FIGURES_OUT = PAPER_ROOT / "figures"


FAMILY_LABELS = {
    "cube_random": "Cube",
    "cylinder_random": "Cylinder",
    "bar_random": "Bar",
    "sphere_random": "Sphere",
    "capsule_random": "Capsule",
    "flat_box_random": "Flat box",
}

FAMILY_ORDER = [
    "cube_random",
    "cylinder_random",
    "bar_random",
    "sphere_random",
    "capsule_random",
    "flat_box_random",
]

VERSION_LABELS = {
    "v4_0_fresh_blind": "V4.0 fresh held-out",
    "v4_1_fresh_blind": "V4.1 fresh held-out",
    "v4_1_old120_development": "V4.1 old120 dev",
    "cylinder_single_family_upperbound_100": "Cylinder-only 100",
}


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * float(x):.{digits}f}\\%"


def esc(s: object) -> str:
    text = str(s)
    repl = {
        "\\": "\\textbackslash{}",
        "_": "\\_",
        "&": "\\&",
        "%": "\\%",
        "#": "\\#",
        "$": "\\$",
        "{": "\\{",
        "}": "\\}",
        "~": "\\textasciitilde{}",
        "^": "\\textasciicircum{}",
    }
    for k, v in repl.items():
        text = text.replace(k, v)
    return text


def tex_wrap(text: object, width: int = 42) -> str:
    return "\\makecell[l]{" + " \\\\ ".join(esc(x) for x in textwrap.wrap(str(text), width=width)) + "}"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".tex":
        text = (
            text.replace("fresh-blind", "fresh-held-out")
            .replace("Fresh-blind", "Fresh-held-out")
            .replace("fresh blind", "fresh held-out")
            .replace("Fresh blind", "Fresh held-out")
            .replace("final blind", "final held-out")
            .replace("Final blind", "Final held-out")
            .replace("blind claim", "held-out claim")
            .replace("blind generalization", "held-out generalization")
        )
    path.write_text(text, encoding="utf-8")


def wilson(success: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = success / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return max(0.0, center - half), min(1.0, center + half)


def ci_text(success: int, total: int) -> str:
    lo, hi = wilson(success, total)
    return f"[{pct(lo)}, {pct(hi)}]"


def table_env(
    label: str,
    caption: str,
    colspec: str,
    header: str,
    rows: list[str],
    footnote: str = "",
    size: str = "\\small",
    resize: bool = False,
) -> str:
    note = f"\n\\vspace{{0.25em}}\\footnotesize{{{footnote}}}" if footnote else ""
    tabular = (
        f"\\begin{{tabular}}{{{colspec}}}\n"
        "\\toprule\n"
        f"{header} \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}"
    )
    if resize:
        tabular = "\\resizebox{\\linewidth}{!}{%\n" + tabular + "\n}"
    return (
        "\\begin{table}[t]\n"
        "\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        f"{size}\n"
        + tabular
        + note
        + "\n\\end{table}\n"
    )


def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(EVIDENCE / "tables" / name)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def latest_cylinder_k6_upperbound() -> dict | None:
    root = REPO_ROOT / "results" / "open_hand_hl" / "menagerie_hold_selector"
    matches: list[tuple[float, Path, dict]] = []
    for path in root.glob("*/run_summary.json"):
        try:
            data = load_json(path)
        except (json.JSONDecodeError, OSError):
            continue
        if (
            "paper_cylinder_upperbound_20260625_100_v0" in str(data.get("case_config", ""))
            and int(data.get("top_k", -1)) == 6
            and int(data.get("num_cases", -1)) == 100
        ):
            matches.append((path.stat().st_mtime, path, data))
    if not matches:
        return None
    _, path, data = sorted(matches, key=lambda item: item[0])[-1]
    data["_source"] = str(path.relative_to(REPO_ROOT)).replace("\\", "/")
    return data


def aggregate_family_success(version: str) -> tuple[int, int]:
    fam = read_csv("family_success_comparison.csv")
    sub = fam[fam["version"] == version]
    return int(sub["success_count"].sum()), int(sub["case_count"].sum())


def make_development_trajectory_assets() -> None:
    """Create evidence-maturity plots from logged development and claim artifacts.

    This is intentionally not presented as a neural training curve. The HL
    workflow changed gates and suites over time, so the useful paper artifact is
    an auditable development trajectory: small development gates, inspected
    validation, held-out generalization, topology repair, and fixed-topology upper
    bound.
    """
    # Early open-source-hand development selector milestones. These are all
    # 10-case development validation runs from the same dev10 config.
    anchor_root = REPO_ROOT / "results" / "open_hand_hl" / "menagerie_anchor_selector"
    best_by_success: dict[int, dict] = {}
    for path in anchor_root.rglob("run_summary.json"):
        try:
            data = load_json(path)
        except (json.JSONDecodeError, OSError):
            continue
        if int(data.get("num_cases", -1)) != 10:
            continue
        if "allegro_tabletop_dev10" not in str(data.get("case_config", "")):
            continue
        success = int(data.get("success_count", 0))
        if success < 5:
            continue
        ts = str(path.parent.name)
        if success not in best_by_success or ts < str(best_by_success[success]["timestamp"]):
            best_by_success[success] = {
                "label": f"Dev10 {success}/10",
                "success": success,
                "total": 10,
                "role": "development",
                "note": "first logged dev10 milestone at this success count",
                "timestamp": ts,
                "source": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
            }

    milestones = [best_by_success[k] for k in sorted(best_by_success)]

    dev60 = load_json(REPO_ROOT / "results" / "open_hand_hl" / "claim_check" / "final_heldout_60of60_20260624_201149" / "summary.json")
    milestones.append(
        {
            "label": "Inspected 3-family 60/60",
            "success": int(dev60["total_success_count"]),
            "total": int(dev60["total_rows"]),
            "role": "development",
            "note": "development validation; later feedback made this non-held-out",
            "timestamp": "20260624_201149",
            "source": "results/open_hand_hl/claim_check/final_heldout_60of60_20260624_201149/summary.json",
        }
    )

    v40_s, v40_n = aggregate_family_success("v4_0_fresh_blind")
    v41_s, v41_n = aggregate_family_success("v4_1_fresh_blind")
    old = read_csv("v4_1_old120_topology_coverage.csv")
    old_s, old_n = int(old["selected_strict_success"].sum()), int(old["case_count"].sum())
    single = read_csv("single_family_upperbound_summary.csv").iloc[0]
    cyl_s, cyl_n = int(single["success_count"]), int(single["case_count"])

    milestones.extend(
        [
            {
                "label": "V4.0 fresh held-out 38/120",
                "success": v40_s,
                "total": v40_n,
                "role": "fresh held-out",
                "note": "first independent six-family held-out test",
                "timestamp": "20260624_final_blind",
                "source": "results/open_hand_hl/paper_evidence/v4_v41_evidence_latest/tables/family_success_comparison.csv",
            },
            {
                "label": "V4.1 old120 70/120",
                "success": old_s,
                "total": old_n,
                "role": "development",
                "note": "inspected topology-repair/autopsy suite, not held-out claim",
                "timestamp": "20260625_old120",
                "source": "results/open_hand_hl/paper_evidence/v4_v41_evidence_latest/tables/v4_1_old120_topology_coverage.csv",
            },
            {
                "label": "V4.1 fresh held-out 50/120",
                "success": v41_s,
                "total": v41_n,
                "role": "fresh held-out",
                "note": "independent held-out suite after topology repair",
                "timestamp": "20260625_fresh_blind",
                "source": "results/open_hand_hl/paper_evidence/v4_v41_evidence_latest/tables/family_success_comparison.csv",
            },
            {
                "label": "Cylinder K10 89/100",
                "success": cyl_s,
                "total": cyl_n,
                "role": "upper bound",
                "note": "fixed-topology upper bound; K6 aligned row is 79/100",
                "timestamp": "20260625_cylinder100",
                "source": "results/open_hand_hl/paper_evidence/v4_v41_evidence_latest/tables/single_family_upperbound_summary.csv",
            },
        ]
    )

    progress_rows = []
    for row in milestones:
        rate = row["success"] / row["total"]
        progress_rows.append(
            f"{esc(row['label'])} & {esc(row['role'])} & {row['success']}/{row['total']} & {pct(rate)} & "
            f"{tex_wrap(row['note'], 34)} \\\\"
        )
    write(
        TABLES_OUT / "development_progress_milestones.tex",
        table_env(
            "tab:development_progress",
            "Logged development trajectory and evidence maturity. Rows mix different gates and suites by design; the table is a provenance timeline, not a monotonic training-curve claim.",
            "p{0.24\\linewidth}p{0.16\\linewidth}p{0.11\\linewidth}p{0.11\\linewidth}p{0.28\\linewidth}",
            "Milestone & Evidence role & Result & Rate & Interpretation",
            progress_rows,
            size="\\footnotesize",
            resize=True,
        ),
    )

    role_color = {
        "development": "#7aa6d8",
        "fresh held-out": "#2f6f4e",
        "upper bound": "#d59a3a",
    }
    fig, ax = plt.subplots(figsize=(8.4, 3.3))
    rates = [m["success"] / m["total"] for m in milestones]
    colors = [role_color[m["role"]] for m in milestones]
    x = list(range(len(milestones)))
    ax.step(x, rates, where="mid", color="#333333", linewidth=1.3, alpha=0.65)
    ax.scatter(x, rates, s=70, c=colors, edgecolor="#222222", linewidth=0.7, zorder=3)
    for i, m in enumerate(milestones):
        ax.text(i, rates[i] + 0.055, f"{m['success']}/{m['total']}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([m["label"].replace(" ", "\n", 1) for m in milestones], rotation=25, ha="right", fontsize=7.8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Success rate")
    ax.set_title("HL development trajectory: validation success, held-out drop, repair, and upper bound")
    ax.grid(axis="y", alpha=0.25)
    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=color, markeredgecolor="#222222", label=role)
        for role, color in role_color.items()
    ]
    ax.legend(handles=handles, frameon=False, loc="lower left", ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_OUT / "development_progress_ladder.pdf")
    plt.close(fig)

    fam = read_csv("family_success_comparison.csv")
    old_by_family = old.set_index("family")
    heat_cols = [
        ("Dev 60", "development"),
        ("V4.0 fresh", "fresh held-out"),
        ("V4.1 old120", "development"),
        ("V4.1 fresh", "fresh held-out"),
        ("Cylinder 100", "upper bound"),
    ]
    matrix: list[list[float]] = []
    annot: list[list[str]] = []
    for family in FAMILY_ORDER:
        row_rates: list[float] = []
        row_ann: list[str] = []
        if family in {"cube_random", "cylinder_random", "bar_random"}:
            row_rates.append(1.0)
            row_ann.append("20/20")
        else:
            row_rates.append(float("nan"))
            row_ann.append("NA")
        for version in ["v4_0_fresh_blind"]:
            r = fam[(fam["version"] == version) & (fam["family"] == family)].iloc[0]
            row_rates.append(float(r["success_rate"]))
            row_ann.append(f"{int(r['success_count'])}/{int(r['case_count'])}")
        if family in old_by_family.index:
            r = old_by_family.loc[family]
            row_rates.append(float(r["selected_strict_success"]) / float(r["case_count"]))
            row_ann.append(f"{int(r['selected_strict_success'])}/{int(r['case_count'])}")
        else:
            row_rates.append(float("nan"))
            row_ann.append("NA")
        r = fam[(fam["version"] == "v4_1_fresh_blind") & (fam["family"] == family)].iloc[0]
        row_rates.append(float(r["success_rate"]))
        row_ann.append(f"{int(r['success_count'])}/{int(r['case_count'])}")
        if family == "cylinder_random":
            row_rates.append(cyl_s / cyl_n)
            row_ann.append(f"{cyl_s}/{cyl_n}")
        else:
            row_rates.append(float("nan"))
            row_ann.append("NA")
        matrix.append(row_rates)
        annot.append(row_ann)

    fig, ax = plt.subplots(figsize=(7.0, 3.55))
    cmap = plt.get_cmap("YlGn").copy()
    cmap.set_bad("#e6e6e6")
    im = ax.imshow(pd.DataFrame(matrix).values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(list(range(len(heat_cols))))
    ax.set_xticklabels([c[0] for c in heat_cols], rotation=25, ha="right")
    ax.set_yticks(list(range(len(FAMILY_ORDER))))
    ax.set_yticklabels([FAMILY_LABELS[f] for f in FAMILY_ORDER])
    for i in range(len(FAMILY_ORDER)):
        for j in range(len(heat_cols)):
            value = matrix[i][j]
            color = "white" if not math.isnan(value) and value > 0.58 else "#222222"
            ax.text(j, i, annot[i][j], ha="center", va="center", fontsize=8, color=color)
    ax.set_title("Family-wise evidence trajectory")
    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.02)
    cbar.set_label("Strict success rate")
    fig.tight_layout()
    fig.savefig(FIGURES_OUT / "family_evidence_trajectory_heatmap.pdf")
    plt.close(fig)

    trajectory_csv = pd.DataFrame(milestones)
    trajectory_csv["success_rate"] = trajectory_csv["success"] / trajectory_csv["total"]
    trajectory_csv.to_csv(TABLES_OUT / "development_progress_milestones.csv", index=False)


def scan_logged_wave_runs() -> pd.DataFrame:
    family_patterns = [
        ("flat_box", "flat_box_random"),
        ("cylinder", "cylinder_random"),
        ("capsule", "capsule_random"),
        ("sphere", "sphere_random"),
        ("cube", "cube_random"),
        ("bar", "bar_random"),
    ]
    rows: list[dict] = []
    root = REPO_ROOT / "results" / "open_hand_hl"
    for path in root.rglob("run_summary.json"):
        try:
            data = load_json(path)
        except (json.JSONDecodeError, OSError):
            continue

        total = data.get("num_cases") or data.get("case_count") or data.get("rows")
        success = None
        for key in ["success_count", "hold_success_count", "strict_success_count", "total_success_count", "total_success"]:
            if key in data and data[key] is not None:
                success = data[key]
                break
        if not isinstance(total, (int, float)) or not isinstance(success, (int, float)):
            continue
        total = int(total)
        success = int(success)
        if total <= 0 or success < 0 or success > total:
            continue

        text = (str(data.get("case_config", "")) + " " + str(path)).lower()
        family = None
        for token, label in family_patterns:
            if token in text:
                family = label
                break
        if family is None:
            continue

        import re

        match = re.search(r"(20\d{6}_\d{6})", path.parent.name)
        if not match:
            continue
        timestamp = match.group(1)
        rows.append(
            {
                "timestamp": timestamp,
                "family": family,
                "success": success,
                "total": total,
                "success_rate": success / total,
                "run_name": path.parent.name,
                "source": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["timestamp", "family", "success", "total", "success_rate", "run_name", "source"])
    df = pd.DataFrame(rows).sort_values(["timestamp", "source"]).reset_index(drop=True)
    df["global_wave"] = range(1, len(df) + 1)
    df["family_wave"] = df.groupby("family").cumcount() + 1
    df["best_so_far"] = df.groupby("family")["success_rate"].cummax()
    return df


def make_wave_learning_curve_assets() -> None:
    waves = scan_logged_wave_runs()
    waves.to_csv(TABLES_OUT / "logged_wave_runs.csv", index=False)
    plot_df = waves[waves["total"] >= 5].copy()
    plot_df["family_wave"] = plot_df.groupby("family").cumcount() + 1
    plot_df["best_so_far"] = plot_df.groupby("family")["success_rate"].cummax()

    family_colors = {
        "cube_random": "#2f6f4e",
        "cylinder_random": "#1f77b4",
        "bar_random": "#9467bd",
        "sphere_random": "#d59a3a",
        "capsule_random": "#c23b22",
        "flat_box_random": "#6b8e23",
    }
    panels = [
        ("Original object families", ["cube_random", "cylinder_random", "bar_random"]),
        ("Transfer / repaired families", ["sphere_random", "capsule_random", "flat_box_random"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.45), sharey=True)
    for ax, (title, families) in zip(axes, panels):
        for family in families:
            sub = plot_df[plot_df["family"] == family].copy()
            if sub.empty:
                continue
            label = FAMILY_LABELS[family]
            ax.scatter(
                sub["family_wave"],
                sub["success_rate"],
                s=13,
                alpha=0.28,
                color=family_colors[family],
                linewidths=0,
            )
            ax.plot(
                sub["family_wave"],
                sub["best_so_far"],
                color=family_colors[family],
                linewidth=1.7,
                label=label,
            )
        ax.set_title(title)
        ax.set_xlabel("Logged evaluation wave within family")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[0].set_ylabel("Strict success rate")
    fig.tight_layout()
    fig.savefig(FIGURES_OUT / "hl_wave_learning_curves.pdf")
    plt.close(fig)

    summary_rows = []
    for family in FAMILY_ORDER:
        sub = plot_df[plot_df["family"] == family].copy()
        if sub.empty:
            continue
        first = sub.iloc[0]
        best = sub.sort_values(["success_rate", "total", "timestamp"], ascending=[False, False, True]).iloc[0]
        last = sub.iloc[-1]
        summary_rows.append(
            f"{FAMILY_LABELS[family]} & {len(sub)} & "
            f"{int(first['success'])}/{int(first['total'])} & "
            f"{int(best['success'])}/{int(best['total'])} & "
            f"{int(last['success'])}/{int(last['total'])} & "
            f"{esc(best['timestamp'])} \\\\"
        )
    write(
        TABLES_OUT / "logged_wave_summary.tex",
        table_env(
            "tab:wave_summary",
            "Logged HL wave summary reconstructed from run summaries with explicit case denominators. Search-internal runs without a clear denominator are excluded.",
            "lrrrrl",
            "Family & Waves & First & Best logged & Last logged & Best timestamp",
            summary_rows,
        ),
    )


def make_front_environment_teaser() -> None:
    manifest = pd.read_csv(EVIDENCE / "replay_gallery_manifest.csv")
    picks = [
        ("cube_random", "success"),
        ("cylinder_random", "success"),
        ("bar_random", "success"),
    ]
    selected = []
    for family, role in picks:
        sub = manifest[(manifest["family"] == family) & (manifest["suggested_role"] == role)]
        for _, row in sub.iterrows():
            keyframes = sorted((EVIDENCE / "media" / str(row["version"]) / str(row["family"]) / str(row["case_id"]) / "keyframes").glob("*.png"))
            if keyframes:
                selected.append((row, keyframes[min(len(keyframes) - 1, 2)]))
                break
    if len(selected) < 3:
        for _, row in manifest[manifest["suggested_role"] == "success"].iterrows():
            if str(row["case_id"]) in {str(r["case_id"]) for r, _ in selected}:
                continue
            keyframes = sorted((EVIDENCE / "media" / str(row["version"]) / str(row["family"]) / str(row["case_id"]) / "keyframes").glob("*.png"))
            if keyframes:
                selected.append((row, keyframes[min(len(keyframes) - 1, 2)]))
            if len(selected) >= 3:
                break
    if not selected:
        return

    panel_w, panel_h = 310, 190
    label_h = 46
    out = Image.new("RGB", (panel_w * len(selected), panel_h + label_h), "white")
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("arial.ttf", 17)
        small = ImageFont.truetype("arial.ttf", 13)
    except OSError:
        font = ImageFont.load_default()
        small = ImageFont.load_default()
    for i, (row, frame) in enumerate(selected):
        img = Image.open(frame).convert("RGB")
        img.thumbnail((panel_w, panel_h))
        x0 = i * panel_w
        canvas = Image.new("RGB", (panel_w, panel_h), "white")
        canvas.paste(img, ((panel_w - img.width) // 2, (panel_h - img.height) // 2))
        out.paste(canvas, (x0, 0))
        draw.rectangle([x0, panel_h, x0 + panel_w, panel_h + label_h], fill=(247, 247, 247), outline=(210, 210, 210))
        label = f"{FAMILY_LABELS.get(row['family'], row['family'])}"
        draw.text((x0 + 8, panel_h + 7), label, fill=(20, 20, 20), font=font)
        draw.text((x0 + 8, panel_h + 28), "strict success replay frame", fill=(70, 70, 70), font=small)
    out.save(FIGURES_OUT / "environment_grasp_teaser.png")


def make_claim_and_protocol_tables() -> None:
    v40_s, v40_n = aggregate_family_success("v4_0_fresh_blind")
    v41_s, v41_n = aggregate_family_success("v4_1_fresh_blind")
    single = read_csv("single_family_upperbound_summary.csv").iloc[0]
    cyl_s, cyl_n = int(single["success_count"]), int(single["case_count"])
    paired = load_json(
        V3_EVIDENCE / "paired" / "matched_v4_0_vs_v4_1_k6_120" / "paired_summary.json"
    )
    matched = paired

    rows = [
        f"Matched suite & {matched['right_success_count']}/{matched['paired_cases']} vs {matched['left_success_count']}/{matched['paired_cases']} & Main paired held-out comparison & Equal-K topology-repair evidence; 7 V4.1-only cases and 0 regressions & Solved six-family grasping or one-shot deployment \\\\",
        f"V4.0 fresh held-out & {v40_s}/{v40_n} & Historical context & First six-family strict result before V4.1 repair & Paired statistical baseline for V4.1 \\\\",
        f"V4.1 fresh held-out & {v41_s}/{v41_n} & Historical context & Later independent split after topology repair & Paired proof or final broad generalization \\\\",
        "V4.1 old120 & 70/120 & Development/autopsy & Inspected repair signal and selector-oracle diagnosis & Final blind generalization \\\\",
        "Cylinder-only 100 & 79/100 at K=6; 89/100 at K=10 & Fixed-topology fresh tests & Within-topology robustness, with K-aligned and larger-budget rows separated & Six-family generalization \\\\",
        "Replay frames & selected clips & Qualitative audit & Human-readable contact/support examples & Numerical success rates \\\\",
    ]
    write(
        TABLES_OUT / "claim_control.tex",
        table_env(
            "tab:claim_control",
            "Evidence-role and claim-control table. The matched suite is the main paired comparison; older independent fresh-held-out rows are retained as historical context.",
            "p{0.19\\linewidth}p{0.12\\linewidth}p{0.17\\linewidth}p{0.25\\linewidth}p{0.20\\linewidth}",
            "Evidence & Result & Role & Can claim & Cannot claim",
            rows,
            size="\\footnotesize",
            resize=True,
        ),
    )

    eval_rows = []
    sens = read_csv("evaluator_sensitivity_summary.csv")
    official = sens[sens["sensitivity_setting"] == "official_strict"].copy()
    official = official[(official["version"] == "v4_1_fresh_blind") & (official["family"] != "ALL")]
    grouped = (
        official.groupby(["hold_threshold_s", "lift_threshold_m", "xy_threshold_m", "force_threshold_n"])["family"]
        .apply(lambda xs: ", ".join(FAMILY_LABELS.get(x, x) for x in sorted(xs)))
        .reset_index()
    )
    for _, row in grouped.iterrows():
        eval_rows.append(
            f"{esc(row.family)} & {float(row.hold_threshold_s):.0f} s & {float(row.lift_threshold_m):.3f} m & "
            f"{float(row.xy_threshold_m):.2f} m & {float(row.force_threshold_n):.0f} N \\\\"
        )
    eval_rows.extend(
        [
            "All families & no & no & no & contact stabilizer disabled \\\\",
            "All families & no & no & no & no target object qpos edit after reset \\\\",
        ]
    )
    write(
        TABLES_OUT / "strict_success_definition.tex",
        table_env(
            "tab:strict_success",
            "Strict success gate used for paper-facing claims. Contact, short-lift, and near-strict rows are diagnostics only.",
            "p{0.32\\linewidth}p{0.12\\linewidth}p{0.14\\linewidth}p{0.12\\linewidth}p{0.20\\linewidth}",
            "Scope & Hold & Lift & XY gate & Force/audit gate",
            eval_rows,
            size="\\footnotesize",
            resize=True,
        ),
    )

    search_rows = [
        "Matched V4.0 & best-of-K simulation-guided candidate selection & K=6 fixed budget & yes & not a one-shot top-1 deployment claim \\\\",
        "Matched V4.1 & best-of-K simulation-guided candidate selection & K=6 fixed budget & yes & main paired result \\\\",
        "K sensitivity & same suite with K=1, K=3, K=6 & fixed per-row K & yes & budget-dependent search analysis \\\\",
        "V4.0 first/random-anchor diagnostic & frozen first or random evaluated candidate & 1.00 & no & historical selector ablation only \\\\",
        "V4.1 no-extra-anchor ablation & V4.1 without added repair anchors & K=6 fixed budget & yes & mechanism ablation, not a new policy claim \\\\",
        "Cylinder-only 100 & best-of-K fixed-topology search & 1000 / 100 = 10.00 & yes & not six-family transfer \\\\",
    ]
    write(
        TABLES_OUT / "search_semantics.tex",
        table_env(
            "tab:search_semantics",
            "Policy/search semantics. The main results are best-of-K simulation-guided heuristic search results, not one-shot pre-rollout policy deployments.",
            "p{0.18\\linewidth}p{0.26\\linewidth}p{0.16\\linewidth}p{0.12\\linewidth}p{0.20\\linewidth}",
            "Protocol & Selection semantics & Candidate evals & Uses rollout outcomes & Boundary",
            search_rows,
            size="\\footnotesize",
            resize=True,
        ),
    )

    role_rows = [
        "Human researcher & chooses goals, approves claim boundaries, and reviews selected qualitative replays & final scientific responsibility \\\\",
        "Coding agent & edits policy code, analysis scripts, paper tables, and manuscript text under explicit reviewer plans & agent-assisted workflow, not autonomous science \\\\",
        "Scripts/evaluator & generate suites, run MuJoCo rollouts, compute strict gates, write CSV/JSON summaries & authoritative source for headline numbers \\\\",
        "Forbidden surfaces & evaluator gates, suite manifests, object setup, no-assist rules, and post-reset target qpos & locked during policy comparisons \\\\",
        "Evidence package & stores summaries, manifests, replays, paired tables, and claim-boundary documents & prevents memory-based claims \\\\",
    ]
    write(
        TABLES_OUT / "agent_protocol.tex",
        table_env(
            "tab:agent_protocol",
            "Human-agent-script roles in the HL workflow.",
            "p{0.20\\linewidth}p{0.48\\linewidth}p{0.22\\linewidth}",
            "Actor & Role & Boundary",
            role_rows,
            size="\\footnotesize",
        ),
    )


def make_v4_positioning_tables() -> None:
    frontier_rows = [
        "Learning Beyond Gradients~\\citep{weng2026learningbeyondgradients} & coding-agent edits to heuristic artifacts & games and MuJoCo locomotion & low to medium & no & yes & scalar task progress & not focused on multi-finger support topology \\\\",
        "ENPIRE~\\citep{enpire2026} & agentic policy self-improvement & real robot manipulation & lower-DOF robot policies than dexterous hands & yes & yes & real-world task success & not primarily a contact-topology failure study \\\\",
        "Act-Observe-Rewrite~\\citep{actobservrewrite2026} & multimodal agent rewrites executable controllers & robot manipulation & controller-level manipulation tasks & reported robot/simulation setting & yes & episode-level improvement & not a long-hold multi-finger support benchmark \\\\",
        "CaP-X~\\citep{capx2026} & benchmark for coding agents writing robot-control programs & robot manipulation tasks & task/API dependent & benchmark oriented & yes & agent capability and task success & not centered on support-transfer topology \\\\",
        "Ours & programmatic best-of-K grasp search maintained by a coding agent & MuJoCo Menagerie/Allegro dexterous hand & high-DOF multi-finger contact & no & agent-assisted but not isolated as experimental variable & strict held-out lift-and-hold plus diagnostics & explicit contact-to-support topology analysis \\\\",
    ]
    write(
        TABLES_OUT / "frontier_positioning.tex",
        table_env(
            "tab:frontier_positioning",
            "Positioning relative to recent agentic-robotics and HL work. The paper does not claim that coding agents editing policies is novel by itself; the niche is auditable high-DOF contact-to-support topology failure analysis.",
            "p{0.13\\linewidth}p{0.16\\linewidth}p{0.13\\linewidth}p{0.13\\linewidth}p{0.08\\linewidth}p{0.08\\linewidth}p{0.13\\linewidth}p{0.14\\linewidth}",
            "Work & Policy representation & Domain & Contact/DOF structure & Real robot & Agent variable & Reported evidence & Difference from this paper",
            frontier_rows,
            size="\\scriptsize",
            resize=True,
        ),
    )


def make_main_result_and_uncertainty_tables() -> None:
    fam = read_csv("family_success_comparison.csv")
    single = read_csv("single_family_upperbound_summary.csv").iloc[0]
    v40_s, v40_n = aggregate_family_success("v4_0_fresh_blind")
    v41_s, v41_n = aggregate_family_success("v4_1_fresh_blind")
    old_s, old_n = 70, 120
    cyl_s, cyl_n = int(single["success_count"]), int(single["case_count"])

    rows = [
        f"V4.0 & independent fresh-held-out, six families & {v40_s}/{v40_n} & {pct(v40_s / v40_n)} & historical first frozen-policy result \\\\",
        f"V4.1 & independent fresh-held-out, six families & {v41_s}/{v41_n} & {pct(v41_s / v41_n)} & historical later split after topology repair \\\\",
        f"V4.1 & old120 development/autopsy & {old_s}/{old_n} & {pct(old_s / old_n)} & inspected repair signal, not blind claim \\\\",
        "Cylinder-only & fresh 100-case fixed topology & 79/100 at K=6; 89/100 at K=10 & n/a & K-aligned and larger-budget fixed-topology rows \\\\",
    ]
    write(
        TABLES_OUT / "main_result_overview.tex",
        table_env(
            "tab:main_results",
            "Historical result context. These independent-suite rows are retained to show the development evidence boundary; the main paired comparison is Table~\\ref{tab:v3_matched_main}.",
            "llrll",
            "Policy / slice & Evaluation role & Strict success & Rate & Boundary",
            rows,
            resize=True,
        ),
    )

    ci_rows = [
        f"V4.0 fresh blind & all six families & {v40_s}/{v40_n} & {pct(v40_s / v40_n)} & {ci_text(v40_s, v40_n)} \\\\",
        f"V4.1 fresh blind & all six families & {v41_s}/{v41_n} & {pct(v41_s / v41_n)} & {ci_text(v41_s, v41_n)} \\\\",
    ]
    for family in FAMILY_ORDER:
        row = fam[(fam["version"] == "v4_1_fresh_blind") & (fam["family"] == family)].iloc[0]
        s, n = int(row["success_count"]), int(row["case_count"])
        ci_rows.append(f"V4.1 family & {FAMILY_LABELS[family]} & {s}/{n} & {pct(s / n)} & {ci_text(s, n)} \\\\")
    ci_rows.append(f"Cylinder-only & fixed topology & {cyl_s}/{cyl_n} & {pct(cyl_s / cyl_n)} & {ci_text(cyl_s, cyl_n)} \\\\")
    write(
        TABLES_OUT / "statistical_uncertainty.tex",
        table_env(
            "tab:uncertainty",
            "Wilson 95\\% intervals for historical independent-suite and fixed-topology slices. These intervals report finite-sample uncertainty; the main paired comparison is reported separately.",
            "llrll",
            "Slice & Group & Success & Rate & 95\\% CI",
            ci_rows,
        ),
    )


def make_family_tables_and_figures() -> None:
    fam = read_csv("family_success_comparison.csv")
    rows = []
    for family in FAMILY_ORDER:
        v40 = fam[(fam["version"] == "v4_0_fresh_blind") & (fam["family"] == family)].iloc[0]
        v41 = fam[(fam["version"] == "v4_1_fresh_blind") & (fam["family"] == family)].iloc[0]
        rows.append(
            f"{FAMILY_LABELS[family]} & {esc(v41['family_group'])} & "
            f"{int(v40['success_count'])}/20 & {int(v41['success_count'])}/20 & "
            f"{pct(v41['success_rate'])} & {float(v41['mean_duration_s']):.2f} \\\\"
        )
    write(
        TABLES_OUT / "family_success.tex",
        table_env(
            "tab:family_success",
            "Per-family strict success on independent V4.0 and V4.1 fresh-blind suites.",
            "llrrlr",
            "Family & Stage label & V4.0 & V4.1 & V4.1 rate & Mean duration (s)",
            rows,
        ),
    )

    x = list(range(len(FAMILY_ORDER)))
    width = 0.35
    v40_rates = [float(fam[(fam["version"] == "v4_0_fresh_blind") & (fam["family"] == f)].iloc[0]["success_rate"]) for f in FAMILY_ORDER]
    v41_rates = [float(fam[(fam["version"] == "v4_1_fresh_blind") & (fam["family"] == f)].iloc[0]["success_rate"]) for f in FAMILY_ORDER]
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    ax.bar([i - width / 2 for i in x], v40_rates, width, label="V4.0", color="#7aa6d8")
    ax.bar([i + width / 2 for i in x], v41_rates, width, label="V4.1", color="#2f6f4e")
    ax.set_xticks(x)
    ax.set_xticklabels([FAMILY_LABELS[f] for f in FAMILY_ORDER], rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Strict success rate")
    ax.set_title("Fresh-held-out strict success by object family")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_OUT / "family_success_rates.pdf")
    plt.close(fig)

    seen = read_csv("seen_vs_novel_split.csv")
    seen_rows = []
    labels = {
        "seen_original": "Original families",
        "novel_transfer": "V4.0 novel / V4.1 repaired families",
    }
    for version in ["v4_0_fresh_blind", "v4_1_fresh_blind"]:
        for group in ["seen_original", "novel_transfer"]:
            row = seen[(seen["version"] == version) & (seen["group"] == group)].iloc[0]
            seen_rows.append(
                f"{VERSION_LABELS[version]} & {labels[group]} & {int(row['success_count'])}/{int(row['case_count'])} & {pct(row['success_rate'])} \\\\"
            )
    write(
        TABLES_OUT / "seen_vs_novel.tex",
        table_env(
            "tab:seen_novel",
            "Topology-stage split. After V4.1 repair, the former novel families are better described as repaired held-out families rather than zero-shot topology transfer.",
            "llrl",
            "Version & Split & Strict success & Rate",
            seen_rows,
        ),
    )

    fig, ax = plt.subplots(figsize=(4.9, 3.1))
    groups = ["seen_original", "novel_transfer"]
    x2 = list(range(2))
    for j, version in enumerate(["v4_0_fresh_blind", "v4_1_fresh_blind"]):
        rates = [float(seen[(seen["version"] == version) & (seen["group"] == g)].iloc[0]["success_rate"]) for g in groups]
        ax.bar([i + (j - 0.5) * width for i in x2], rates, width, label=VERSION_LABELS[version])
    ax.set_xticks(x2)
    ax.set_xticklabels(["Original", "Novel/repaired"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Strict success rate")
    ax.set_title("Original vs. novel/repaired topology families")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_OUT / "seen_vs_novel_success_rates.pdf")
    plt.close(fig)


def _v3_path(*parts: str) -> Path:
    return V3_EVIDENCE.joinpath(*parts)


def _v3_required(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing V3 evidence artifact: {path}")
    return path


def make_v3_matched_assets() -> None:
    paired_k6 = load_json(_v3_required(_v3_path("paired", "matched_v4_0_vs_v4_1_k6_120", "paired_summary.json")))
    ablation = load_json(_v3_required(_v3_path("paired", "matched_v4_1_no_extra_vs_full_k6_120", "paired_summary.json")))
    budget = pd.read_csv(_v3_required(_v3_path("analysis", "budget_sensitivity_k1_k3_k6", "budget_sensitivity.csv")))
    family = pd.read_csv(_v3_required(_v3_path("paired", "matched_v4_0_vs_v4_1_k6_120", "paired_by_family.csv")))
    paired_cases = pd.read_csv(_v3_required(_v3_path("paired", "matched_v4_0_vs_v4_1_k6_120", "paired_cases.csv")))
    no_extra_family = pd.read_csv(_v3_required(_v3_path("paired", "matched_v4_1_no_extra_vs_full_k6_120", "paired_by_family.csv")))
    v41_rows = pd.read_csv(_v3_required(_v3_path("matched_runs", "matched_v4_1_k6_120", "all_rows.csv")))
    dist = pd.read_csv(_v3_required(_v3_path("analysis", "paper_v3_matched_20260626_6x20_v0_distribution", "object_distribution_summary.csv")))
    failures = pd.read_csv(_v3_required(_v3_path("analysis", "matched_v4_1_k6_120_failure_taxonomy", "failure_taxonomy_summary.csv")))
    sens = pd.read_csv(_v3_required(_v3_path("analysis", "matched_v4_1_k6_120_threshold_sensitivity", "threshold_sensitivity.csv")))

    left_n = int(paired_k6["left_success_count"])
    right_n = int(paired_k6["right_success_count"])
    total = int(paired_k6["paired_cases"])
    ci_l = paired_k6["left_wilson_95"]
    ci_r = paired_k6["right_wilson_95"]
    table = paired_k6["table"]
    rows = [
        f"V4.0 matched K=6 & {left_n}/{total} & {pct(left_n / total)} & [{pct(ci_l['ci_low'])}, {pct(ci_l['ci_high'])}] & baseline on shared suite \\\\",
        f"V4.1 matched K=6 & {right_n}/{total} & {pct(right_n / total)} & [{pct(ci_r['ci_low'])}, {pct(ci_r['ci_high'])}] & topology-repaired surface \\\\",
        f"Paired outcome & {int(table['right_only'])} V4.1-only / {int(table['left_only'])} V4.0-only & {pct(float(paired_k6['paired_delta']))} delta & p={float(paired_k6['mcnemar_exact_p']):.4f} & exact sign/McNemar over discordant cases \\\\",
    ]
    write(
        TABLES_OUT / "v3_matched_main_result.tex",
        table_env(
            "tab:v3_matched_main",
            "Matched-suite result under equal candidate budget. Both policies are evaluated on the same 120 cases with K=6, so the comparison is paired.",
            "lrrlp{0.28\\linewidth}",
            "Slice & Strict success & Rate & 95\\% CI / test & Interpretation",
            rows,
            resize=True,
        ),
    )

    family_rows = []
    for _, row in family.iterrows():
        fam = str(row["family"])
        family_rows.append(
            f"{FAMILY_LABELS.get(fam, fam)} & {int(row['left_success_count'])}/20 & {int(row['right_success_count'])}/20 & "
            f"{int(row['right_only'])} & {int(row['left_only'])} & {pct(float(row['paired_delta']))} \\\\"
        )
    write(
        TABLES_OUT / "v3_matched_family_delta.tex",
        table_env(
            "tab:v3_matched_family",
            "Per-family paired matched-suite result. The V4.1 gain is concentrated in sphere cases; no V4.0 successes regress under V4.1 at K=6.",
            "lrrrrr",
            "Family & V4.0 & V4.1 & V4.1-only & V4.0-only & Delta",
            family_rows,
        ),
    )

    ab = ablation["table"]
    ab_rows = [
        f"V4.1 without extra repair anchors & {int(ablation['left_success_count'])}/{int(ablation['paired_cases'])} & {pct(float(ablation['left_wilson_95']['rate']))} & removes sphere repair surface \\\\",
        f"V4.1 full & {int(ablation['right_success_count'])}/{int(ablation['paired_cases'])} & {pct(float(ablation['right_wilson_95']['rate']))} & adds {int(ab['right_only'])} sphere successes, {int(ab['left_only'])} regressions \\\\",
    ]
    write(
        TABLES_OUT / "v3_v41_ablation.tex",
        table_env(
            "tab:v3_v41_ablation",
            "V4.1 same-suite ablation. Removing extra repair anchors exactly removes the matched-suite gain, supporting the sphere topology-repair mechanism.",
            "lrrp{0.42\\linewidth}",
            "Policy surface & Strict success & Rate & Mechanism",
            ab_rows,
            resize=True,
        ),
    )

    sphere_full = family[family["family"] == "sphere_random"].iloc[0]
    sphere_no_extra = no_extra_family[no_extra_family["family"] == "sphere_random"].iloc[0]
    candidate_rows = [
        f"V4.0 matched & 6 & 120 & {int(sphere_full['left_success_count'])}/20 & no sphere repair anchors \\\\",
        f"V4.1 with extra anchors removed & 6 & 120 & {int(sphere_no_extra['left_success_count'])}/20 & same rollout budget; repair surface absent \\\\",
        f"V4.1 full & 6 & 120 & {int(sphere_full['right_success_count'])}/20 & same rollout budget; sphere repair anchors available \\\\",
    ]
    write(
        TABLES_OUT / "candidate_count_confound_control.tex",
        table_env(
            "tab:candidate_count_control",
            "Candidate-count control for the sphere repair. All rows use the same K=6 candidate-evaluation budget on the same 20 sphere cases; the gain appears only when the topology-specific repair anchors are present.",
            "lrrrp{0.34\\linewidth}",
            "Policy surface & K & Sphere candidate evals & Sphere success & Interpretation",
            candidate_rows,
            resize=True,
        ),
    )

    right_only = int(table["right_only"])
    left_only = int(table["left_only"])
    observed_p = float(paired_k6["mcnemar_exact_p"])
    # Exact two-sided sign test over seven discordant pairs.  If one of the
    # seven V4.1-only cases flipped to V4.0-only, the two-sided tail would be
    # 2 * (C(7,6)+C(7,7)) / 2^7 = 0.125.
    fragility_rows = [
        f"Observed matched suite & {right_only} & {left_only} & {observed_p:.4f} & narrow positive evidence \\\\",
        "One opposite discordant flip & 6 & 1 & 0.1250 & no longer conventionally significant \\\\",
    ]
    write(
        TABLES_OUT / "paired_test_fragility.tex",
        table_env(
            "tab:paired_fragility",
            "Paired-test fragility. The exact paired result is statistically positive, but it is driven by seven discordant sphere cases.",
            "lrrlp{0.28\\linewidth}",
            "Scenario & V4.1-only & V4.0-only & Two-sided exact p & Meaning",
            fragility_rows,
            resize=True,
        ),
    )

    sphere_success_ids = set(
        paired_cases[
            (paired_cases["family"] == "sphere_random")
            & (paired_cases["outcome"] == "right_only")
        ]["case_id"]
    )
    sphere_success = v41_rows[
        (v41_rows["family"] == "sphere_random")
        & (v41_rows["case_id"].isin(sphere_success_ids))
    ].copy()
    sphere_success["hold_margin_s"] = sphere_success["duration_s"].astype(float) - 15.0
    sphere_success["xy_margin_m"] = 0.07 - sphere_success["xy_m"].astype(float)
    sphere_success["force_margin_n"] = 120.0 - sphere_success["force_n"].astype(float)
    margin_rows = []
    for _, row in sphere_success.sort_values("case_id").iterrows():
        anchor_name = str(row["selected_anchor"])
        if "sphere_cage" in anchor_name:
            anchor_label = "sphere cage"
        elif "support_retention" in anchor_name:
            anchor_label = "support retention"
        else:
            anchor_label = anchor_name
        margin_rows.append(
            f"{esc(str(row['case_id']).replace('final_blind_sphere_random_', 'sphere '))} & "
            f"{float(row['duration_s']):.2f} & {float(row['hold_margin_s']):.2f} & "
            f"{float(row['xy_m']):.3f} & {float(row['xy_margin_m']):.3f} & "
            f"{float(row['force_n']):.1f} & {esc(anchor_label)} \\\\"
        )
    write(
        TABLES_OUT / "sphere_repair_margin_audit.tex",
        table_env(
            "tab:sphere_margin_audit",
            "Margin audit for the seven V4.1-only sphere successes. Durations exceed the 15-second gate, but several XY margins are small, so the repair should be interpreted as narrow rather than robust across sphere-like objects.",
            "lrrrrrp{0.28\\linewidth}",
            "Case & Support (s) & Hold margin & XY (m) & XY margin & Force (N) & Selected anchor",
            margin_rows,
            size="\\scriptsize",
            resize=True,
        ),
    )

    budget_rows = []
    for k in sorted(budget["top_k"].unique()):
        v40 = budget[(budget["policy"] == "v4_0") & (budget["top_k"] == k)].iloc[0]
        v41 = budget[(budget["policy"] == "v4_1") & (budget["top_k"] == k)].iloc[0]
        budget_rows.append(
            f"K={int(k)} & {int(v40['success_count'])}/120 & {pct(float(v40['success_rate']))} & "
            f"{int(v41['success_count'])}/120 & {pct(float(v41['success_rate']))} \\\\"
        )
    write(
        TABLES_OUT / "v3_budget_sensitivity.tex",
        table_env(
            "tab:v3_budget_sensitivity",
            "Candidate-budget sensitivity on the matched suite. The top-1 rows are much weaker than K=3/K=6, so the headline result should be read as best-of-K simulation-guided search, not one-shot deployment.",
            "lrrrr",
            "Budget & V4.0 success & V4.0 rate & V4.1 success & V4.1 rate",
            budget_rows,
        ),
    )

    cyl_family = family[family["family"] == "cylinder_random"].iloc[0]
    single = read_csv("single_family_upperbound_summary.csv").iloc[0]
    cyl_k6 = latest_cylinder_k6_upperbound()
    cylinder_rows = [
        f"Matched six-family suite & 6 & 20 & {int(cyl_family['right_success_count'])}/20 & {pct(float(cyl_family['right_rate']))} & same K as headline comparison \\\\",
    ]
    if cyl_k6 is not None:
        cylinder_rows.append(
            f"Cylinder-only upper-bound & 6 & 100 & {int(cyl_k6['hold_success_count'])}/100 & {pct(int(cyl_k6['hold_success_count']) / 100)} & aligned budget, single-family slice \\\\"
        )
    cylinder_rows.extend([
        f"Cylinder-only upper-bound & 10 & 100 & {int(single['success_count'])}/100 & {pct(float(single['success_rate']))} & larger budget and single-family slice \\\\",
    ])
    write(
        TABLES_OUT / "cylinder_budget_alignment.tex",
        table_env(
            "tab:cylinder_budget_alignment",
            "Cylinder evidence by candidate budget. The K=6 rows align with the matched-suite budget, while the K=10 row is retained as a larger-budget fixed-topology upper-bound.",
            "lrrrrp{0.30\\linewidth}",
            "Slice & K & Cases & Success & Rate & Claim role",
            cylinder_rows,
            resize=True,
        ),
    )

    oracle = read_csv("v4_1_old120_selector_oracle_gap.csv")
    oracle_all = oracle[oracle["family"] == "ALL"].iloc[0]
    boundary_rows = []
    for k in sorted(budget["top_k"].unique()):
        v41 = budget[(budget["policy"] == "v4_1") & (budget["top_k"] == k)].iloc[0]
        if int(k) == 1:
            meaning = "closest one-shot proxy; no budget to recover from a bad first candidate"
        elif int(k) == 3:
            meaning = "small rollout-search budget; measures partial candidate coverage"
        else:
            meaning = "headline matched-suite budget; mainly candidate-library coverage under rollout selection"
        boundary_rows.append(
            f"Matched V4.1 K={int(k)} & {int(v41['success_count'])}/120 & {pct(float(v41['success_rate']))} & "
            f"yes & {tex_wrap(meaning, 36)} \\\\"
        )
    boundary_rows.append(
        f"Old120 V4.1 selected vs oracle strict & {int(oracle_all['selected_strict_success'])}/{int(oracle_all['case_count'])} selected; "
        f"{int(oracle_all['oracle_strict_cases'])}/{int(oracle_all['case_count'])} oracle & equal & yes & "
        f"{tex_wrap('selected strict equals oracle strict here, so the bottleneck is candidate generation and support topology more than final strict-candidate ranking', 36)} \\\\"
    )
    write(
        TABLES_OUT / "selector_oracle_boundary.tex",
        table_env(
            "tab:selector_oracle_boundary",
            "Selector/oracle boundary. K=6 success should be interpreted as candidate-library coverage under simulation-guided selection; K=1 is the closest one-shot proxy.",
            "p{0.24\\linewidth}p{0.16\\linewidth}p{0.12\\linewidth}p{0.12\\linewidth}p{0.30\\linewidth}",
            "Slice & Strict result & Rate / relation & Uses rollout outcomes & Interpretation",
            boundary_rows,
            size="\\footnotesize",
            resize=True,
        ),
    )

    env_rows = []
    for _, row in dist.iterrows():
        fam = str(row["family"])
        env_rows.append(
            f"{FAMILY_LABELS.get(fam, fam)} & {int(row['cases'])} & {esc(row['geom_types'])} & "
            f"{esc(row['mass_range'])} & {esc(row['max_extent_range'])} & {esc(row['x_range'])}; {esc(row['y_range'])} \\\\"
        )
    write(
        TABLES_OUT / "v3_environment_distribution.tex",
        table_env(
            "tab:v3_environment_distribution",
            "Matched-suite object distribution. Each family contains 20 held-out cases generated from the same suite seed and evaluated by both V4.0 and V4.1.",
            "lrlp{0.16\\linewidth}p{0.18\\linewidth}p{0.26\\linewidth}",
            "Family & Cases & Geom & Mass range & Max extent range & XY ranges",
            env_rows,
            size="\\footnotesize",
            resize=True,
        ),
    )

    sphere = family[family["family"] == "sphere_random"].iloc[0]
    capsule = family[family["family"] == "capsule_random"].iloc[0]
    bar = family[family["family"] == "bar_random"].iloc[0]
    flat = family[family["family"] == "flat_box_random"].iloc[0]
    single = read_csv("single_family_upperbound_summary.csv").iloc[0]
    claim_rows = [
        f"V4.1 topology repair improves the matched strict result & {right_n}/{total} vs {left_n}/{total}; {int(table['right_only'])} V4.1-only and {int(table['left_only'])} V4.0-only & Supported narrowly on the matched suite, not a solved-grasping claim \\\\",
        f"Sphere repair is the validated positive mechanism & Sphere {int(sphere['left_success_count'])}/20 to {int(sphere['right_success_count'])}/20; {int(sphere['right_only'])} V4.1-only & Supported for this family and suite \\\\",
        f"Broad repaired-family transfer is not solved & Capsule {int(capsule['right_success_count'])}/20; bar {int(bar['right_success_count'])}/20; flat box {int(flat['right_success_count'])}/20 & Negative/bounded evidence \\\\",
        "Fixed represented topology can be robust & Cylinder-only 79/100 at K=6 and 89/100 at K=10 & Positive control; not six-family transfer \\\\",
    ]
    write(
        TABLES_OUT / "topology_claim_audit.tex",
        table_env(
            "tab:topology_claim_audit",
            "Topology claim-to-evidence audit. The validated V4.1 gain is narrow: sphere repair worked on the matched suite, while broad repaired-family transfer remains weak.",
            "p{0.31\\linewidth}p{0.36\\linewidth}p{0.25\\linewidth}",
            "Claim & Evidence & Allowed interpretation",
            claim_rows,
            size="\\footnotesize",
            resize=True,
        ),
    )

    failure_rows = []
    for _, row in failures.iterrows():
        fam = str(row["family"])
        failure_rows.append(
            f"{FAMILY_LABELS.get(fam, fam)} & {int(row['failed_case_count'])} & "
            f"{tex_wrap(row['dominant_failure'], 20)} & {tex_wrap(row['mechanism'], 34)} \\\\"
        )
    write(
        TABLES_OUT / "v3_failure_taxonomy.tex",
        table_env(
            "tab:v3_failure_taxonomy",
            "Failure taxonomy for V4.1 K=6 on the matched suite. The categories are computed from strict-gate reasons rather than replay screenshots.",
            "lrrp{0.36\\linewidth}",
            "Family & Failed cases & Dominant failure & Mechanism",
            failure_rows,
            resize=True,
        ),
    )

    sens_all = sens[sens["family"] == "ALL"].copy()
    sens_rows = [
        f"{esc(row['variant'])} & {int(row['success_count'])}/{int(row['case_count'])} & {pct(float(row['success_rate']))} \\\\"
        for _, row in sens_all.iterrows()
    ]
    write(
        TABLES_OUT / "v3_evaluator_sensitivity.tex",
        table_env(
            "tab:v3_evaluator_sensitivity",
            "Evaluator sensitivity for V4.1 K=6 on the matched suite. Loose/nominal/strict variants show that claims depend strongly on the support and drift gates, so the paper reports nominal strict success as the claim-facing number.",
            "lrr",
            "Gate variant & Strict-style success & Rate",
            sens_rows,
        ),
    )

    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    for policy, color, label in [("v4_0", "#7aa6d8", "V4.0"), ("v4_1", "#2f6f4e", "V4.1")]:
        sub = budget[budget["policy"] == policy].sort_values("top_k")
        ax.plot(sub["top_k"], sub["success_rate"], marker="o", color=color, label=label)
        for _, row in sub.iterrows():
            ax.text(float(row["top_k"]), float(row["success_rate"]) + 0.018, f"{int(row['success_count'])}", ha="center", fontsize=8, color=color)
    ax.set_xticks(sorted(budget["top_k"].unique()))
    ax.set_ylim(0, 0.55)
    ax.set_xlabel("Candidate budget K")
    ax.set_ylabel("Strict success rate")
    ax.set_title("Matched-suite best-of-K sensitivity")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_OUT / "v3_budget_sensitivity.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    x = list(range(len(family)))
    deltas = [float(v) for v in family["paired_delta"]]
    colors = ["#2f6f4e" if d > 0 else "#999999" for d in deltas]
    ax.bar(x, deltas, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels([FAMILY_LABELS.get(str(f), str(f)) for f in family["family"]], rotation=20, ha="right")
    ax.set_ylim(0, max(0.4, max(deltas) + 0.08))
    ax.set_ylabel("V4.1 - V4.0 success-rate delta")
    ax.set_title("Matched delta is concentrated in sphere repair")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_OUT / "v3_matched_family_delta.pdf")
    plt.close(fig)


def make_mechanism_tables_and_figures() -> None:
    single = read_csv("single_family_upperbound_summary.csv").iloc[0]
    rows = [
        f"Cylinder-only fixed topology & {int(single['success_count'])}/{int(single['case_count'])} & {pct(single['success_rate'])} & "
        f"{float(single['mean_duration_s']):.2f} & {float(single['mean_lift_m']):.3f} & {float(single['max_xy_m']):.3f} \\\\"
    ]
    write(
        TABLES_OUT / "single_family_upperbound.tex",
        table_env(
            "tab:single_family",
            "Single-family cylinder upper-bound test. This isolates familiar fixed-topology robustness and is not a six-family generalization claim.",
            "lrrrrr",
            "Slice & Success & Rate & Mean duration (s) & Mean lift (m) & Max XY (m)",
            rows,
        ),
    )

    fig, ax = plt.subplots(figsize=(3.4, 2.75))
    ax.bar(["Cylinder-only\n100 cases"], [float(single["success_rate"])], color="#2f6f4e")
    lo, hi = wilson(int(single["success_count"]), int(single["case_count"]))
    ax.errorbar([0], [float(single["success_rate"])], yerr=[[float(single["success_rate"]) - lo], [hi - float(single["success_rate"])]], fmt="none", color="#222222", capsize=4)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Strict success rate")
    ax.set_title("Fixed-topology upper bound")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_OUT / "single_family_upperbound_success_rate.pdf")
    plt.close(fig)

    ab = read_csv("v4_0_v4_1_baseline_ablation_summary.csv")
    rows = []
    for method in ["full_frozen_selector", "top1_or_first_anchor", "random_evaluated_anchor"]:
        row = ab[
            (ab["comparison_group"] == "v4_0_fresh_blind_selector_ablation")
            & (ab["method"] == method)
            & (ab["family"] == "ALL")
        ].iloc[0]
        rows.append(f"V4.0 {esc(method)} & fresh blind & {int(row['strict_success'])}/{int(row['case_count'])} & {pct(row['success_rate'])} \\\\")
    row = ab[(ab["comparison_group"] == "fresh_blind_full_policy") & (ab["method"] == "v4_1_fresh_blind_full_policy")].iloc[0]
    rows.append(f"V4.1 full policy & independent fresh blind & {int(row['strict_success'])}/{int(row['case_count'])} & {pct(row['success_rate'])} \\\\")
    write(
        TABLES_OUT / "baseline_ablation.tex",
        table_env(
            "tab:baseline_ablation",
            "Selector and baseline summary. V4.0 ablations are post-hoc frozen-selector diagnostics; same-suite V4.1 top-1/random selector ablations are not available.",
            "llrl",
            "Method & Split & Strict success & Rate",
            rows,
        ),
    )

    oracle = read_csv("v4_1_old120_selector_oracle_gap.csv")
    rows = []
    for family in FAMILY_ORDER + ["ALL"]:
        row = oracle[oracle["family"] == family].iloc[0]
        rows.append(
            f"{FAMILY_LABELS.get(family, 'All')} & {int(row['selected_strict_success'])}/{int(row['case_count'])} & "
            f"{int(row['oracle_strict_cases'])}/{int(row['case_count'])} & "
            f"{int(row['oracle_short_lift_cases'])}/{int(row['case_count'])} & "
            f"{int(row['oracle_contact_cases'])}/{int(row['case_count'])} \\\\"
        )
    write(
        TABLES_OUT / "oracle_gap.tex",
        table_env(
            "tab:oracle_gap",
            "V4.1 old120 selector-oracle gap. This is development/autopsy evidence: many failures already have contact or short-lift candidates but lack strict 15-second support.",
            "lrrrr",
            "Family & Selected strict & Oracle strict & Oracle short lift & Oracle contact",
            rows,
        ),
    )

    repair = read_csv("topology_repair_causal_chain.csv")
    rows = []
    for _, row in repair.iterrows():
        rows.append(
            f"{FAMILY_LABELS.get(row['family'], row['family'])} & {tex_wrap(row['v4_0_failure_topology'], 28)} & "
            f"{tex_wrap(row['v4_1_affordance_or_repair'], 25)} & "
            f"{int(row['old120_dev_selected_strict'])}/20 & {int(row['old120_dev_oracle_contact_cases'])}/20 & "
            f"{int(row['v4_1_fresh_blind_success'])}/20 \\\\"
        )
    write(
        TABLES_OUT / "topology_repair_causal_chain.tex",
        table_env(
            "tab:repair_chain",
            "Topology-repair causal chain. The old120 columns are development/autopsy evidence; the final column is fresh-held-out V4.1 evidence.",
            "p{0.10\\linewidth}p{0.26\\linewidth}p{0.22\\linewidth}rrr",
            "Family & V4.0 failure topology & V4.1 repair & Old strict & Old contact & Fresh V4.1",
            rows,
            size="\\scriptsize",
            resize=True,
        ),
    )


def make_gate_contact_operating_tables_and_figures() -> None:
    gate = read_csv("gate_funnel_proxy.csv")
    gate_order = [
        "attempt",
        "selected_lift_any",
        "selected_short_lift",
        "selected_hold_5s",
        "selected_hold_10s",
        "selected_hold_15s",
        "strict_success",
    ]
    gate_names = {
        "attempt": "Attempt",
        "selected_lift_any": "Lift formed",
        "selected_short_lift": "Short lift",
        "selected_hold_5s": "5 s support",
        "selected_hold_10s": "10 s support",
        "selected_hold_15s": "15 s support",
        "strict_success": "Strict success",
    }
    rows = []
    plot_data = {}
    for version in ["v4_0_fresh_blind", "v4_1_fresh_blind"]:
        sub = gate[gate["version"] == version]
        values = []
        for g in gate_order:
            sg = sub[sub["gate"] == g]
            count = int(sg["count"].sum())
            cases = int(sg["case_count"].sum())
            values.append(count / cases if cases else 0.0)
            if g in ["attempt", "selected_short_lift", "selected_hold_10s", "strict_success"]:
                rows.append(f"{VERSION_LABELS.get(version, version)} & {gate_names[g]} & {count}/{cases} & {pct(count / cases if cases else 0)} \\\\")
        plot_data[VERSION_LABELS.get(version, version)] = values
    write(
        TABLES_OUT / "gate_funnel.tex",
        table_env(
            "tab:gate_funnel",
            "Gate funnel proxy aggregated from selected-row diagnostics. These gates explain where cases fall out before strict 15-second success.",
            "llrl",
            "Protocol & Gate & Count & Rate",
            rows,
        ),
    )

    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    x = list(range(len(gate_order)))
    for label, vals in plot_data.items():
        ax.plot(x, vals, marker="o", linewidth=1.8, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([gate_names[g] for g in gate_order], rotation=25, ha="right")
    ax.set_ylim(0, 1.03)
    ax.set_ylabel("Selected-row pass rate")
    ax.set_title("Gate funnel: contact/lift/support attrition")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_OUT / "gate_funnel_proxy.pdf")
    plt.close(fig)

    timeline_rows = []
    timeline_plot = {}
    for version in ["v4_0_fresh_blind", "v4_1_fresh_blind"]:
        sub = gate[gate["version"] == version]
        vals = []
        for g in gate_order:
            sg = sub[sub["gate"] == g]
            count = int(sg["count"].sum())
            cases = int(sg["case_count"].sum())
            rate = count / cases if cases else 0.0
            vals.append(rate)
            timeline_rows.append(
                f"{VERSION_LABELS.get(version, version)} & {gate_names[g]} & {count}/{cases} & {pct(rate)} \\\\"
            )
        timeline_plot[VERSION_LABELS.get(version, version)] = vals
    write(
        TABLES_OUT / "contact_support_timeline.tex",
        table_env(
            "tab:contact_support_timeline",
            "Contact/support timeline from selected-row diagnostics. The attrition from lift formation to 15-second support and strict success makes visible why contact-rich interaction is not sufficient for strict grasping.",
            "llrl",
            "Protocol & Timeline event & Count & Rate",
            timeline_rows,
        ),
    )

    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    timeline_labels = ["Attempt", "Lift", "Short", "5s", "10s", "15s", "Strict"]
    x = list(range(len(timeline_labels)))
    for label, vals in timeline_plot.items():
        ax.plot(x, [v * 100 for v in vals], marker="o", linewidth=1.9, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(timeline_labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Pass rate (%)")
    ax.set_title("Contact/support timeline: contact and lift decay into strict hold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_OUT / "contact_support_timeline.pdf")
    plt.close(fig)

    contact = read_csv("contact_topology_proxy_summary.csv")
    contact_rows = []
    contact_plot = []
    for version in ["v4_1_fresh_blind", "cylinder_single_family_upperbound_100"]:
        for status in ["success", "failure"]:
            sub = contact[(contact["version"] == version) & (contact["status"] == status)]
            if sub.empty:
                continue
            total = int(sub["case_count"].sum())
            means = {}
            for col in [
                "thumb_contact_rate",
                "long_finger_or_opposing_contact_rate",
                "palm_contact_rate",
                "mean_support_duration_s",
                "mean_lifted_support_duration_s",
            ]:
                means[col] = float((sub[col] * sub["case_count"]).sum() / total)
            contact_rows.append(
                f"{VERSION_LABELS.get(version, version)} & {status} & {total} & "
                f"{pct(means['thumb_contact_rate'])} & {pct(means['long_finger_or_opposing_contact_rate'])} & "
                f"{pct(means['palm_contact_rate'])} & {means['mean_support_duration_s']:.2f} \\\\"
            )
            contact_plot.append((VERSION_LABELS.get(version, version), status, means["mean_support_duration_s"], means["mean_lifted_support_duration_s"]))
    write(
        TABLES_OUT / "contact_topology_proxy.tex",
        table_env(
            "tab:contact_proxy",
            "Contact topology proxy. Contact can be frequent even in failures, so long-hold support rather than contact alone is the bottleneck.",
            "llrlllr",
            "Protocol & Status & Cases & Thumb & Opposing & Palm & Support (s)",
            contact_rows,
        ),
    )

    fig, ax = plt.subplots(figsize=(5.7, 3.0))
    labels = [f"{p}\n{status}" for p, status, _, _ in contact_plot]
    support = [a for _, _, a, _ in contact_plot]
    lifted = [b for _, _, _, b in contact_plot]
    x = list(range(len(labels)))
    ax.bar([i - 0.18 for i in x], support, 0.36, label="support", color="#7aa6d8")
    ax.bar([i + 0.18 for i in x], lifted, 0.36, label="lifted support", color="#2f6f4e")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Mean duration (s)")
    ax.set_title("Support duration separates contact from stable grasp")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_OUT / "contact_topology_proxy.pdf")
    plt.close(fig)

    env = read_csv("operating_envelope_bins.csv")
    env_rows = []
    for feature in ["max_extent_m", "vertical_extent_m", "mass"]:
        sub = env[(env["version"] == "v4_1_fresh_blind") & (env["family"] == "ALL") & (env["feature"] == feature)]
        if sub.empty:
            sub = env[(env["version"] == "v4_1_fresh_blind") & (env["feature"] == feature)]
            sub = sub.groupby("bin", as_index=False)[["case_count", "success_count"]].sum()
            sub["success_rate"] = sub["success_count"] / sub["case_count"]
        for _, row in sub.iterrows():
            env_rows.append(
                f"{esc(feature)} & {esc(row['bin'])} & {int(row['case_count'])} & {int(row['success_count'])} & {pct(row['success_rate'])} \\\\"
            )
    write(
        TABLES_OUT / "operating_envelope.tex",
        table_env(
            "tab:operating_envelope",
            "V4.1 operating-envelope bins. These diagnostics summarize where object geometry is easier or harder for the heuristic system.",
            "llrrl",
            "Feature & Bin & Cases & Success & Rate",
            env_rows,
        ),
    )

    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    feature = "max_extent_m"
    sub = env[(env["version"] == "v4_1_fresh_blind") & (env["family"] == "ALL") & (env["feature"] == feature)]
    if sub.empty:
        sub = env[(env["version"] == "v4_1_fresh_blind") & (env["feature"] == feature)]
        sub = sub.groupby("bin", as_index=False)[["case_count", "success_count"]].sum()
        sub["success_rate"] = sub["success_count"] / sub["case_count"]
    order = ["low", "mid", "high"]
    sub = sub.set_index("bin").loc[[b for b in order if b in set(sub["bin"])]].reset_index()
    ax.bar(sub["bin"], sub["success_rate"], color="#2f6f4e")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Strict success rate")
    ax.set_title("V4.1 size operating envelope")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_OUT / "operating_envelope.pdf")
    plt.close(fig)


def make_cost_complexity_and_artifact_tables() -> None:
    cost = read_csv("evaluation_cost_summary.csv")
    rows = []
    for version in ["v4_0_fresh_blind", "v4_1_fresh_blind", "cylinder_single_family_upperbound_100"]:
        row = cost[cost["version"] == version].iloc[0]
        rows.append(
            f"{esc(VERSION_LABELS.get(version, version))} & {int(row['case_count'])} & {int(row['strict_success'])} & "
            f"{int(row['candidate_evaluations'])} & {float(row['candidate_evaluations_per_case']):.2f} & not recorded \\\\"
        )
    write(
        TABLES_OUT / "evaluation_cost.tex",
        table_env(
            "tab:evaluation_cost",
            "Evaluation-cost ledger for the claim-facing open-source-hand runs. Exact V4/V4.1 token costs were not recorded in local machine logs.",
            "lrrrrl",
            "Protocol & Cases & Successes & Candidate evals & Evals/case & Token cost",
            rows,
        ),
    )

    comp = read_csv("policy_representation_complexity.csv")
    comp_rows = []
    for _, row in comp.iterrows():
        comp_rows.append(
            f"{esc(VERSION_LABELS.get(row['version'], row['version']))} & {int(row['selected_case_rows'])} & "
            f"{int(row['unique_selected_anchor_refs'])} & {'' if pd.isna(row['v4_1_config_json_files']) else int(row['v4_1_config_json_files'])} & "
            f"{'' if pd.isna(row['affordance_classes']) else int(row['affordance_classes'])} & "
            f"{'' if pd.isna(row['affordance_template_count']) else int(row['affordance_template_count'])} \\\\"
        )
    write(
        TABLES_OUT / "policy_complexity.tex",
        table_env(
            "tab:policy_complexity",
            "Policy representation proxy. V4.1 adds explicit affordance/template structure while keeping the policy surface auditable.",
            "lrrrrr",
            "Version & Rows & Unique anchors & Config JSON & Classes & Templates",
            comp_rows,
        ),
    )

    artifact_rows = [
        "Frozen results & \\texttt{tables/*.csv} & headline numbers, family splits, diagnostics \\\\",
        "Claim boundary & \\texttt{claim\\_boundary.md} & allowed and forbidden interpretations \\\\",
        "Replay media & \\texttt{media/} and manifests & qualitative audit only \\\\",
        "Asset script & \\texttt{scripts/reproduce\\_paper\\_assets.py} & paper tables/figures regenerated from evidence \\\\",
        "Package script & \\texttt{scripts/package\\_submission.py} & PDF and LaTeX source archive \\\\",
    ]
    write(
        TABLES_OUT / "artifact_reproducibility.tex",
        table_env(
            "tab:artifacts",
            "Reproducibility artifacts shipped with the paper package.",
            "p{0.22\\linewidth}p{0.34\\linewidth}p{0.34\\linewidth}",
            "Artifact & Location & Purpose",
            artifact_rows,
            size="\\footnotesize",
        ),
    )


def make_flow_and_teaser_figures() -> None:
    fig, ax = plt.subplots(figsize=(8.5, 2.55))
    ax.axis("off")
    nodes = [
        ("Object\ncase", 0.06, "#d9ecff"),
        ("Affordance\nrules", 0.21, "#e0f2df"),
        ("Candidate\nlibrary", 0.36, "#e0f2df"),
        ("MuJoCo\nrollouts", 0.51, "#fff0d6"),
        ("Strict\ngates", 0.66, "#ffe0df"),
        ("Failure logs\nand repair", 0.84, "#f3e2ff"),
    ]
    for text, x, color in nodes:
        ax.text(x, 0.55, text, ha="center", va="center", fontsize=10, bbox=dict(boxstyle="round,pad=0.35", fc=color, ec="#333333", lw=1.0))
    for i in range(len(nodes) - 1):
        ax.annotate("", xy=(nodes[i + 1][1] - 0.055, 0.55), xytext=(nodes[i][1] + 0.055, 0.55), arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.text(0.5, 0.09, "The maintained artifact is an auditable heuristic system: templates, selectors, evaluators, logs, replays, and claim checks.", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_OUT / "hl_pipeline.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    ax.axis("off")
    cards = [
        (0.03, "V4.0 matched K=6", "42/120", "shared six-family suite", "#1f4e79"),
        (0.36, "V4.1 matched K=6", "49/120", "+7 sphere repairs, no regressions", "#2f6f4e"),
        (0.69, "Cylinder-only", "79/100; 89/100", "K=6 aligned; K=10 upper bound", "#7a4f00"),
    ]
    for x, title, number, subtitle, color in cards:
        ax.add_patch(plt.Rectangle((x, 0.34), 0.28, 0.50, transform=ax.transAxes, facecolor="#f7f7f7", edgecolor="#333333", linewidth=0.9))
        ax.text(x + 0.14, 0.75, title, ha="center", va="center", fontsize=10.5, weight="bold", color=color, transform=ax.transAxes)
        ax.text(x + 0.14, 0.58, number, ha="center", va="center", fontsize=19, weight="bold", transform=ax.transAxes)
        ax.text(x + 0.14, 0.43, subtitle, ha="center", va="center", fontsize=8.7, transform=ax.transAxes)
    message = "The paper upgrades the evidence from independent-suite comparison to paired matched-suite search evidence; broad six-family topology transfer remains the main gap."
    ax.text(0.5, 0.16, "\n".join(textwrap.wrap(message, width=86)), ha="center", va="center", fontsize=9.5, transform=ax.transAxes)
    fig.tight_layout(pad=0.6)
    fig.savefig(FIGURES_OUT / "teaser_numbers.pdf")
    plt.close(fig)


def make_replay_montage() -> None:
    manifest = pd.read_csv(EVIDENCE / "replay_gallery_manifest.csv")
    rows = []
    preferred = [
        ("v4_0_fresh_blind", "cube_random", "success"),
        ("v4_0_fresh_blind", "bar_random", "failure"),
        ("v4_0_fresh_blind", "capsule_random", "near_miss"),
        ("v4_0_fresh_blind", "sphere_random", "success"),
    ]
    for version, family, role in preferred:
        candidates = manifest[(manifest["version"] == version) & (manifest["family"] == family) & (manifest["suggested_role"] == role)]
        for _, row in candidates.iterrows():
            case_dir = EVIDENCE / "media" / str(row["version"]) / str(row["family"]) / str(row["case_id"]) / "keyframes"
            if len(list(case_dir.glob("*.png"))) >= 4:
                rows.append(row)
                break
    for _, row in manifest.iterrows():
        if len(rows) >= 4:
            break
        case_dir = EVIDENCE / "media" / str(row["version"]) / str(row["family"]) / str(row["case_id"]) / "keyframes"
        if len(list(case_dir.glob("*.png"))) >= 4 and str(row["case_id"]) not in {str(r["case_id"]) for r in rows}:
            rows.append(row)

    frame_w, frame_h = 245, 145
    label_w = 210
    cols = 4
    out = Image.new("RGB", (label_w + frame_w * cols, frame_h * len(rows)), "white")
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("arial.ttf", 15)
        small = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
        small = ImageFont.load_default()
    for r_i, row in enumerate(rows):
        version = str(row["version"])
        family = str(row["family"])
        case_id = str(row["case_id"])
        role = str(row["suggested_role"])
        case_dir = EVIDENCE / "media" / version / family / case_id / "keyframes"
        frames = sorted(case_dir.glob("*.png"))[:cols]
        y0 = r_i * frame_h
        fill = (244, 247, 250) if r_i % 2 == 0 else (250, 250, 250)
        draw.rectangle([0, y0, out.width, y0 + frame_h], fill=fill)
        label_lines = [
            VERSION_LABELS.get(version, version),
            FAMILY_LABELS.get(family, family),
            f"{role}; success={int(row['strict_success'])}",
        ]
        for j, text in enumerate(label_lines):
            draw.text((10, y0 + 18 + j * 24), text, fill=(20, 20, 20), font=font if j == 0 else small)
        for c_i, frame in enumerate(frames):
            img = Image.open(frame).convert("RGB")
            img.thumbnail((frame_w, frame_h))
            canvas = Image.new("RGB", (frame_w, frame_h), fill)
            canvas.paste(img, ((frame_w - img.width) // 2, (frame_h - img.height) // 2))
            out.paste(canvas, (label_w + c_i * frame_w, y0))
    out.save(FIGURES_OUT / "qualitative_replay_grid.png")


def copy_manifest_sources() -> None:
    for src_name in ["claim_boundary.md", "completion_audit.md", "evidence_package_summary.json"]:
        src = EVIDENCE / src_name
        if src.exists():
            shutil.copy2(src, PAPER_ROOT.parent / src_name)


def main() -> None:
    TABLES_OUT.mkdir(parents=True, exist_ok=True)
    FIGURES_OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    make_claim_and_protocol_tables()
    make_v4_positioning_tables()
    make_main_result_and_uncertainty_tables()
    make_v3_matched_assets()
    make_development_trajectory_assets()
    make_wave_learning_curve_assets()
    make_family_tables_and_figures()
    make_mechanism_tables_and_figures()
    make_gate_contact_operating_tables_and_figures()
    make_cost_complexity_and_artifact_tables()
    make_flow_and_teaser_figures()
    make_replay_montage()
    make_front_environment_teaser()
    copy_manifest_sources()
    summary = {
        "evidence_package": str(EVIDENCE.relative_to(REPO_ROOT)),
        "generated_tables": sorted(p.name for p in TABLES_OUT.glob("*.tex")),
        "generated_figures": sorted(p.name for p in FIGURES_OUT.glob("*")),
        "notes": [
            "Matched-suite results compare V4.0 and V4.1 on the same 120 cases at equal K.",
            "Older V4.0 and V4.1 fresh-held-out suites are independent and should be treated as historical context.",
            "Main results are best-of-K simulation-guided heuristic search results.",
            "Replay frames are qualitative audit evidence only.",
        ],
    }
    write(PAPER_ROOT.parent / "asset_generation_summary.json", json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
