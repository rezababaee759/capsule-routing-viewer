#!/usr/bin/env python3
"""
The revised manuscript with its changes against the submitted version marked.

Each version's \\V{key} is replaced by the value its own generated/numbers.tex prints, so a
number that changed is marked even where its key did not. latexdiff then marks added text
(underlined, blue) and deleted text (struck through, red), and the result is built next to
the revised manuscript, whose figures and references it uses.

    python scripts/make_diff.py

Writes paper/revision/manuscript_diff.tex and paper/revision/manuscript_diff.pdf.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
OUT = PAPER / "revision" / "manuscript_diff.tex"


def values(numbers_tex):
    """key -> the text that \\V{key} prints, read from a generated numbers.tex."""
    out = {}
    for line in numbers_tex.read_text().splitlines():
        m = re.match(r"\\expandafter\\def\\csname num@(.+?)\\endcsname\{(.*)\}$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def expand(version):
    """The manuscript of a version with every \\V{key} replaced by its printed value."""
    lines = (PAPER / version / "manuscript.tex").read_text().splitlines(keepends=True)
    printed = values(PAPER / version / "generated" / "numbers.tex")
    text = [line for line in lines if not line.lstrip().startswith("%")]
    missing = sorted(set(re.findall(r"\\V\{([^}]*)\}", "".join(text))) - set(printed))
    if missing:
        sys.exit(f"{version}: keys without a value: {', '.join(missing[:5])}")
    return "".join(line if line.lstrip().startswith("%") else
                   re.sub(r"\\V\{([^}]*)\}", lambda m: printed[m.group(1)], line) for line in lines)


def argument(tex, command):
    """Start and end of the braced argument of the first \\command{...} that begins a line."""
    start = re.search(r"^\\" + command + r"\{", tex, re.M).end()
    depth, i = 1, start
    while depth:
        depth += {"{": 1, "}": -1}.get(tex[i], 0) if tex[i - 1] != "\\" else 0
        i += 1
    return start, i - 1


def latexdiff(old, new, tmp, options=()):
    a, b = Path(tmp) / "a.tex", Path(tmp) / "b.tex"
    a.write_text(old)
    b.write_text(new)
    return subprocess.run(["latexdiff", "--encoding=utf8", *options, str(a), str(b)],
                          check=True, capture_output=True, text=True).stdout


def main():
    old, new = expand("submitted"), expand("revision")
    with tempfile.TemporaryDirectory() as tmp:
        # tables are compared as whole blocks and headings as whole commands: marks inside table
        # rules and inside a deleted heading do not compile
        diff = latexdiff(old, new, tmp, ("--config=PICTUREENV=(?:picture|DIFnomarkup|table)[\\w\\d*@]*",
                                         "--exclude-textcmd=section,subsection,subsubsection,paragraph"))
        # the template sets the abstract in the preamble, which latexdiff leaves unmarked
        body = lambda tex: tex[slice(*argument(tex, "abstract"))]
        page = "\\documentclass{article}\n\\begin{document}\n%s\n\\end{document}\n"
        marked = latexdiff(page % body(old), page % body(new), tmp)
        marked = marked[marked.index("\\begin{document}") + len("\\begin{document}"):marked.index("\\end{document}")]
        start, end = argument(diff, "abstract")
        diff = diff[:start] + marked.strip() + diff[end:]
    OUT.write_text(diff)
    build = ["pdflatex", "-interaction=nonstopmode", OUT.name]
    for cmd in (build, ["bibtex", OUT.stem], build, build):
        subprocess.run(cmd, cwd=OUT.parent, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    log = OUT.with_suffix(".log").read_text(errors="replace")
    errors = [line for line in log.splitlines() if line.startswith("!")]
    if errors or not OUT.with_suffix(".pdf").exists():
        sys.exit(f"{OUT.with_suffix('.pdf')} not built: {errors[:3]}")
    print(f"wrote {OUT.with_suffix('.pdf').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
