from __future__ import annotations

import shutil
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
DIST = ROOT / "dist"

VERSION = "v5_1"
SOURCE_ZIP = DIST / f"open_hand_hl_grasping_paper_{VERSION}_latex_source.zip"
PDF_COPY = DIST / f"open_hand_hl_grasping_paper_{VERSION}.pdf"


def add_file(zipf: zipfile.ZipFile, path: Path, arcname: str | None = None) -> None:
    if not path.exists():
        raise FileNotFoundError(path)
    zipf.write(path, arcname or path.relative_to(PAPER).as_posix())


def main() -> None:
    DIST.mkdir(parents=True, exist_ok=True)

    if not (PAPER / "main.pdf").exists():
        raise FileNotFoundError("Compile paper/main.tex before packaging.")

    shutil.copy2(PAPER / "main.pdf", PDF_COPY)

    with zipfile.ZipFile(SOURCE_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        for filename in ["main.tex", "arxiv.sty", "references.bib", "main.bbl"]:
            add_file(zipf, PAPER / filename)

        for folder in ["sections", "tables", "figures"]:
            for path in sorted((PAPER / folder).glob("*")):
                if path.is_file():
                    add_file(zipf, path)

        for filename in [
            "README.md",
            "claim_boundary_source.md",
            "completion_audit_source.md",
            "evidence_package_summary.json",
            "asset_generation_summary.json",
        ]:
            path = ROOT / filename
            if path.exists():
                zipf.write(path, f"metadata/{filename}")

    print(f"Wrote {PDF_COPY}")
    print(f"Wrote {SOURCE_ZIP}")


if __name__ == "__main__":
    main()
