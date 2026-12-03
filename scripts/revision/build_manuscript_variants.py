"""Build Clean, Highlighted (blue revised text), and Anonymous LaTeX & PDF variants from main_geocarto_revised_master.tex."""

import re
import subprocess
from pathlib import Path

PAPER = Path(r"D:\zero-shot2\paper")
MASTER = PAPER / "main_geocarto_revised_master.tex"

REV_CLEAN = """%%REV_MODE_START%%
\\newcommand{\\rev}[1]{#1}
\\newcommand{\\revcol}{}
\\newenvironment{revblock}{}{}
%%REV_MODE_END%%"""

REV_HIGHLIGHT = """%%REV_MODE_START%%
\\newcommand{\\rev}[1]{{\\color{revblue}#1}}
\\newcommand{\\revcol}{\\color{revblue}}
\\newenvironment{revblock}{\\begingroup\\color{revblue}}{\\endgroup}
%%REV_MODE_END%%"""


def replace_block(text: str, start_marker: str, end_marker: str, replacement: str) -> str:
    pattern = re.escape(start_marker) + r".*?" + re.escape(end_marker)
    res, n = re.subn(pattern, lambda _: replacement, text, flags=re.DOTALL)
    assert n == 1, f"Expected 1 occurrence of {start_marker}..{end_marker}, got {n}"
    return res


def compile_tex(tex_path: Path):
    for pass_i in range(2):
        proc = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
            cwd=str(PAPER),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            print(f"ERROR compiling {tex_path.name} (pass {pass_i+1}):")
            print("\n".join(proc.stdout.splitlines()[-40:]))
            raise RuntimeError(f"pdflatex failed on {tex_path.name}")
    # Check for undefined references / citations
    log_text = tex_path.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
    undef = [ln for ln in log_text.splitlines() if "Undefined" in ln or "undefined" in ln]
    overfull = [ln for ln in log_text.splitlines() if "Overfull \\hbox" in ln]
    print(f"Compiled {tex_path.with_suffix('.pdf').name} OK | undefined={len(undef)} | overfull_hbox={len(overfull)}")
    if undef:
        for ln in undef[:10]:
            print("  WARN:", ln)


def main():
    master_text = MASTER.read_text(encoding="utf-8")

    # 1. Clean copy (author-identified, standard black text)
    clean_text = replace_block(master_text, "%%REV_MODE_START%%", "%%REV_MODE_END%%", REV_CLEAN)
    clean_tex = PAPER / "main_geocarto_revised_clean.tex"
    clean_tex.write_text(clean_text, encoding="utf-8")

    # 2. Highlighted copy (author-identified, all revised/added text in blue)
    hi_text = replace_block(master_text, "%%REV_MODE_START%%", "%%REV_MODE_END%%", REV_HIGHLIGHT)
    hi_tex = PAPER / "main_geocarto_revised_highlighted.tex"
    hi_tex.write_text(hi_text, encoding="utf-8")

    # 3. Anonymous copy (clean black text, author & funding stripped for double-blind review)
    anon_text = replace_block(clean_text, "%%AUTHOR_BLOCK_START%%", "%%AUTHOR_BLOCK_END%%", "\\author{}")
    anon_text = replace_block(anon_text, "%%FUNDING_BLOCK_START%%", "%%FUNDING_BLOCK_END%%", "")
    anon_tex = PAPER / "main_geocarto_revised_anonymous.tex"
    anon_tex.write_text(anon_text, encoding="utf-8")

    for t in [clean_tex, hi_tex, anon_tex]:
        compile_tex(t)


if __name__ == "__main__":
    main()
