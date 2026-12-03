"""One-command updater to insert a persistent Zenodo DOI or repository URL
into the manuscript and rebuttal, rebuild all PDFs/DOCX/Archive, and refresh
D:\\zero-shot2\\paper\\submission_package\\.

Usage examples:
  1) Insert reserved Zenodo DOI and rebuild entire submission package:
       python D:\\zero-shot2\\scripts\\revision\\set_zenodo_doi.py --doi "10.5281/zenodo.XXXXXXX"
  2) Insert GitHub / OSF repository URL instead (or alongside DOI):
       python D:\\zero-shot2\\scripts\\revision\\set_zenodo_doi.py --url "https://github.com/user/repo"
  3) Rebuild all submission deliverables without changing Data Availability:
       python D:\\zero-shot2\\scripts\\revision\\set_zenodo_doi.py --refresh-only
"""

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"D:\zero-shot2")
SCRIPTS = ROOT / "scripts" / "revision"
PAPER = ROOT / "paper"
PKG = PAPER / "submission_package"
MASTER_TEX = PAPER / "main_geocarto_revised_master.tex"
REBUTTAL_PY = SCRIPTS / "build_rebuttal.py"


def update_identifiers(doi: str | None, url: str | None):
    if doi:
        doi = doi.strip()
        if doi.lower().startswith("https://doi.org/"):
            doi = doi[len("https://doi.org/"):]
        if doi.lower().startswith("doi:"):
            doi = doi[4:].strip()
        doi_url = f"https://doi.org/{doi}"
    else:
        doi_url = None

    # 1. Update main_geocarto_revised_master.tex Data Availability
    raw_tex = MASTER_TEX.read_text(encoding="utf-8")
    had_crlf = "\r\n" in raw_tex
    tex = raw_tex.replace("\r\n", "\n")

    if doi and url:
        tex_tail = (
            f"have been archived in a persistent reproducibility repository at "
            f"\\url{{{doi_url}}} (DOI: \\texttt{{{doi}}}; mirror: \\url{{{url}}}) "
            f"and submitted alongside this revision.}}"
        )
        reb_tail = (
            f"This archive has been deposited in a persistent repository at {doi_url} "
            f"(DOI: {doi}; mirror: {url}) and cited in the revised Data Availability statement."
        )
    elif doi:
        tex_tail = (
            f"have been archived in a persistent Zenodo reproducibility record at "
            f"\\url{{{doi_url}}} (DOI: \\texttt{{{doi}}}) and submitted alongside this revision.}}"
        )
        reb_tail = (
            f"This archive has been deposited in Zenodo at {doi_url} (DOI: {doi}) "
            f"and cited directly in the revised Data Availability statement."
        )
    elif url:
        tex_tail = (
            f"have been archived in a persistent reproducibility repository at "
            f"\\url{{{url}}} and submitted alongside this revision.}}"
        )
        reb_tail = (
            f"This archive is publicly accessible at {url} "
            f"and cited directly in the revised Data Availability statement."
        )
    else:
        return

    tex_pat = r"have been (?:packaged into a self-contained reproducibility archive|archived in a persistent).*?\.\}"
    new_tex, n1 = re.subn(tex_pat, lambda _: tex_tail, tex, count=1, flags=re.DOTALL)
    assert n1 == 1, "Could not locate Data Availability archival clause in main_geocarto_revised_master.tex!"
    MASTER_TEX.write_text(new_tex.replace("\n", "\r\n") if had_crlf else new_tex, encoding="utf-8")
    print(f"[OK] Updated Data Availability in {MASTER_TEX.name}")

    # 2. Update build_rebuttal.py Major 14
    raw_reb = REBUTTAL_PY.read_text(encoding="utf-8")
    reb_crlf = "\r\n" in raw_reb
    reb = raw_reb.replace("\r\n", "\n")
    reb_pat = r"This archive (?:is referenced in the revised Data Availability statement|has been deposited|is publicly accessible).*?Data Availability statement\."
    reb_pat_alt = r"This archive is referenced in the revised Data Availability statement with a Zenodo/GitHub DOI placeholder ready to be finalized upon acceptance\."
    if re.search(reb_pat_alt, reb):
        new_reb, n2 = re.subn(reb_pat_alt, lambda _: reb_tail, reb, count=1)
    else:
        new_reb, n2 = re.subn(reb_pat, lambda _: reb_tail, reb, count=1)
    assert n2 == 1, "Could not locate Major 14 archival sentence in build_rebuttal.py!"
    REBUTTAL_PY.write_text(new_reb.replace("\n", "\r\n") if reb_crlf else new_reb, encoding="utf-8")
    print(f"[OK] Updated Major 14 in {REBUTTAL_PY.name}")


def run_cmd(cmd, cwd=None):
    print(f"\n>>> Running: {' '.join(str(c) for c in cmd)}")
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.stdout.strip():
        print(proc.stdout.strip())
    if proc.returncode != 0:
        print(proc.stderr)
        raise RuntimeError(f"Command failed ({proc.returncode}): {cmd}")


def rebuild_all():
    py = sys.executable

    # 1. Manuscript Clean / Highlighted / Anonymous
    run_cmd([py, str(SCRIPTS / "build_manuscript_variants.py")])

    # 2. Supplementary Material (.tex -> 2x pdflatex -> .pdf)
    run_cmd([py, str(SCRIPTS / "build_supplementary_tex.py")])
    for p in range(2):
        run_cmd(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplementary_material.tex"], cwd=str(PAPER))

    # 3. Point-by-Point Rebuttal (.docx & .md)
    run_cmd([py, str(SCRIPTS / "build_rebuttal.py")])

    # 4. Self-contained Reproducibility Archive (.zip)
    run_cmd([py, str(SCRIPTS / "build_release_archive.py")])

    # 5. Refresh submission_package/
    PKG.mkdir(parents=True, exist_ok=True)
    (PKG / "latex_source").mkdir(parents=True, exist_ok=True)
    copies = [
        (PAPER / "Response_to_Reviewers.docx", PKG / "1_Response_to_Reviewers.docx"),
        (PAPER / "Response_to_Reviewers.md", PKG / "1_Response_to_Reviewers.md"),
        (PAPER / "main_geocarto_revised_highlighted.pdf", PKG / "2_Manuscript_Revised_Highlighted.pdf"),
        (PAPER / "main_geocarto_revised_clean.pdf", PKG / "3_Manuscript_Revised_Clean.pdf"),
        (PAPER / "main_geocarto_revised_anonymous.pdf", PKG / "4_Manuscript_Revised_Anonymous.pdf"),
        (PAPER / "supplementary_material.pdf", PKG / "5_Supplementary_Material.pdf"),
        (ROOT / "PCF_SPCGAN_Reproducibility_Archive.zip", PKG / "7_Reproducibility_Archive.zip"),
        (PAPER / "main_geocarto_revised_highlighted.tex", PKG / "latex_source" / "main_geocarto_revised_highlighted.tex"),
        (PAPER / "main_geocarto_revised_clean.tex", PKG / "latex_source" / "main_geocarto_revised_clean.tex"),
        (PAPER / "main_geocarto_revised_anonymous.tex", PKG / "latex_source" / "main_geocarto_revised_anonymous.tex"),
        (PAPER / "supplementary_material.tex", PKG / "latex_source" / "supplementary_material.tex"),
    ]
    print("\n>>> Refreshing submission_package/")
    for src, dst in copies:
        assert src.exists(), f"Missing expected build output: {src}"
        shutil.copy2(src, dst)
        print(f"  Copied {src.name} -> {dst.relative_to(PKG)} ({dst.stat().st_size / 1e3:.1f} KB)")

    print("\nALL DELIVERABLES REBUILT AND REFRESHED SUCCESSFULLY!")


def main():
    ap = argparse.ArgumentParser(description="Insert persistent DOI/URL and rebuild all Geocarto International submission deliverables.")
    ap.add_argument("--doi", type=str, default=None, help="Reserved Zenodo DOI, e.g. 10.5281/zenodo.12345678")
    ap.add_argument("--url", type=str, default=None, help="Persistent repository URL, e.g. https://github.com/user/pcf-spcgan")
    ap.add_argument("--refresh-only", action="store_true", help="Rebuild all deliverables without modifying DOI/URL.")
    args = ap.parse_args()

    if not args.refresh_only and not (args.doi or args.url):
        ap.error("Provide --doi, --url, or --refresh-only.")

    if args.doi or args.url:
        update_identifiers(args.doi, args.url)

    rebuild_all()


if __name__ == "__main__":
    main()
