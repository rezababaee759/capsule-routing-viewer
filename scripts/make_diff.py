#!/usr/bin/env python3
"""
The revised manuscript with its changes against the submitted version marked.

Each version's \\V{key} is replaced by the value its own generated/numbers.tex prints, so a
number that changed is marked even where its key did not; in running text the value is
written as plain text, which latexdiff marks like any other word. A reference in the
submitted text to a label that the revision no longer has, and a citation of a work that the
revision no longer cites, are replaced by the number they printed in the submitted
manuscript. latexdiff then marks added text (underlined, blue) and deleted text (struck
through, red), in the body and in the title, authors, addresses, abstract and keywords of the
preamble. The name of the tool is written out in both versions, so that text which names it
by its macro in one version and in words in the other is not marked as changed. A heading
shown deleted keeps its submitted number, struck through with it. Each table is compared
with the table of the other version that shares a label with it, cell by cell where its
columns are unchanged; a table whose columns changed is shown deleted and then added, and so
is a table that is new, gone or moved. A table shown deleted keeps its submitted number,
marked "(submitted)", and so do the struck caption of a figure that was removed or moved and
a reference to a table or figure that the revision no longer has. A table that the marks
make wider than the page is scaled down to it. Long formulas and URLs in marked text are
only coloured, as underlining or striking them through would keep them from breaking across
lines, and a space separates a deleted one from the text added right after it. The
bibliography is that of the revised manuscript, so every citation prints the revision's
number, with each entry marked against the submitted entry of the same key and the entries
the revision dropped shown deleted after it. The result is built next to the revised
manuscript, whose figures it uses.

    python scripts/make_diff.py

Writes paper/revision/manuscript_diff.tex and paper/revision/manuscript_diff.pdf, and exits
with an error if the PDF has LaTeX errors or undefined references.
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
OUT = PAPER / "revision" / "manuscript_diff.tex"

# commands of the template whose argument is running text: in the preamble and in the back matter
PREAMBLE = ("Title", "Author", "AuthorNames", "address", "abstract", "keyword")
BACK = ("authorcontributions", "funding", "institutionalreview", "informedconsent",
        "dataavailability", "acknowledgments", "conflictsofinterest")
OPTIONS = ("--append-textcmd=" + ",".join(BACK), "--append-safecmd=url")
PAGE = "\\documentclass{article}\n\\begin{document}\n%s\\end{document}\n"

MATHENV = re.compile(r"(?:equation|align|alignat|gather|multline|flalign|eqnarray|displaymath|math)\*?")
TEXTCMD = re.compile(r"text(?:rm|it|bf|sf|tt|up|sl|sc|normal)?|mbox|hbox|intertext")
TOKEN = re.compile(r"\\\\|\\[%$&#_{}]|%[^\n]*|\\V\{(?P<key>[^}]*)\}|\$\$?|\\[][()]"
                   r"|\\(?P<be>begin|end)\{(?P<env>[^}]*)\}|\\(?P<cmd>[A-Za-z@]+)\*?(?P<arg>\s*\{)?|[{}]")
TABLE = re.compile(r"^\\begin\{table\}.*?^\\end\{table\}", re.S | re.M)
FIGURE = re.compile(r"^\\begin\{figure\}.*?^\\end\{figure\}", re.S | re.M)
LONG = 20   # glyphs of a formula above which underlining or striking it would keep it from breaking


def values(numbers_tex):
    """key -> the text that \\V{key} prints, read from a generated numbers.tex."""
    out = {}
    for line in numbers_tex.read_text().splitlines():
        m = re.match(r"\\expandafter\\def\\csname num@(.+?)\\endcsname\{(.*)\}$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def printed(value, math):
    """A value as it is written in math mode or in running text, where it is plain text unless
    it needs math (a sign, a power of ten)."""
    m = re.fullmatch(r"\\ensuremath\{(.*)\}", value)
    if math:
        return m.group(1) if m else "\\text{%s}" % value
    body = m.group(1) if m else value
    text = body.replace("{,}", ",").replace("\\text{--}", "--")
    return text if re.fullmatch(r"(?:[\w ,.+]|--|\\%)*", text) else f"${body}$"


def expand(tex, printed_values):
    """tex with every \\V{key} replaced by its printed value, in the form that its place, math
    mode or running text, needs."""
    out, last, stack = [], 0, []    # open groups: (the token that closes it, math mode inside)
    math = lambda: bool(stack) and stack[-1][1]
    for m in TOKEN.finditer(tex):
        tok = m.group()
        if m.group("key") is not None:
            if m.group("key") not in printed_values:
                sys.exit(f"key without a value: {m.group('key')}")
            out += [tex[last:m.start()], printed(printed_values[m.group("key")], math())]
            last = m.end()
        elif tok in ("$", "$$"):
            if stack and stack[-1][0] == tok:
                stack.pop()
            else:
                stack.append((tok, True))
        elif tok in ("\\(", "\\["):
            stack.append((")]"["([".index(tok[1])], True))
        elif tok in ("\\)", "\\]"):
            if stack and stack[-1][0] == tok[1]:
                stack.pop()
        elif m.group("env") and MATHENV.fullmatch(m.group("env")):
            if m.group("be") == "begin":
                stack.append((m.group("env"), True))
            elif stack and stack[-1][0] == m.group("env"):
                stack.pop()
        elif m.group("arg"):
            cmd = m.group("cmd")
            stack.append(("}", False if TEXTCMD.fullmatch(cmd) else cmd == "ensuremath" or math()))
        elif tok == "{":
            stack.append(("}", math()))
        elif tok == "}" and stack and stack[-1][0] == "}":
            stack.pop()
    return "".join(out) + tex[last:]


def source(version):
    """The manuscript of a version with every \\V{key} replaced by its printed value."""
    tex = (PAPER / version / "manuscript.tex").read_text()
    name = re.search(r"\\newcommand\{\\tool\}\{([^}]*)\}", tex).group(1)
    return expand(tex.replace("\\tool{}", name), values(PAPER / version / "generated" / "numbers.tex"))


def built(version, tmp):
    """The .aux and .bbl of a version's manuscript, built in a copy of its folder."""
    build = Path(tmp) / version
    shutil.copytree(PAPER / version, build, ignore=shutil.ignore_patterns("*.pdf", "*.aux", "*.bbl", "*_diff.*"))
    latex = ["pdflatex", "-interaction=nonstopmode", "-draftmode", "manuscript.tex"]
    for cmd in (latex, ["bibtex", "manuscript"], latex):
        subprocess.run(cmd, cwd=build, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return [(build / f"manuscript.{ext}").read_text(errors="replace") for ext in ("aux", "bbl")]


def labels(tex):
    """The labels that tex defines, in order."""
    return re.findall(r"\\label\{([^}]*)\}", tex)


def resolve(old, new, numbers):
    """old with each reference to a label that new does not define replaced by its number; the
    number of a table or figure that keeps none of its labels, and so is shown deleted, is
    marked as that of the submitted version."""
    kept = set(labels(new))
    gone = {label for float_ in TABLE.findall(old) + FIGURE.findall(old) if not kept & set(labels(float_))
            for label in labels(float_)}

    def number(m):
        if m.group(2) in kept:
            return m.group()
        if m.group(2) not in numbers:
            sys.exit(f"submitted: no number for label {m.group(2)}")
        panel = m.group(3) or ""
        printed = numbers[m.group(2)] + panel + (" (submitted)" if m.group(2) in gone else "")
        return f"({printed})" if m.group(1) else printed
    return re.sub(r"\\(eq)?ref\{([^}]*)\}([a-z](?![A-Za-z]))?", number, old)


def cite(old, keys, cited):
    """old with each citation of a key that the revision, citing keys in this order, no longer
    cites written out as it reads: the revision's numbers, and for such a key its submitted
    number, marked as that."""
    number = {key: str(i + 1) for i, key in enumerate(keys)}

    def written(m):
        cites = [key.strip() for key in m.group(2).split(",")]
        if all(key in number for key in cites):
            return m.group()
        if not all(key in number or key in cited for key in cites):
            sys.exit(f"submitted: no number for citation {m.group(2)}")
        text = "[%s]" % ",".join(number.get(key) or cited[key][0] + " (submitted)" for key in cites)
        return f"{cited[cites[0]][1]}~{text}" if m.group(1) else text
    return re.sub(r"\\cite(t?)\{([^}]*)\}", written, old)


def closing(tex, start):
    """Index of the brace that closes the group whose content begins at start, comments skipped."""
    depth, i = 1, start
    while depth:
        if tex[i - 1] != "\\":
            if tex[i] == "%":
                i = tex.index("\n", i)
            depth += {"{": 1, "}": -1}.get(tex[i], 0)
        i += 1
    return i - 1


def argument(tex, command):
    """Start and end of the braced argument of the first \\command{...} that begins a line."""
    start = re.search(r"^\\" + command + r"\{", tex, re.M).end()
    return start, closing(tex, start)


def latexdiff(old, new, tmp):
    a, b = Path(tmp) / "a.tex", Path(tmp) / "b.tex"
    a.write_text(old)
    b.write_text(new)
    return subprocess.run(["latexdiff", "--encoding=utf8", *OPTIONS, str(a), str(b)],
                          check=True, capture_output=True, text=True).stdout


def marked_text(old, new, tmp):
    """Text new with the changes from old marked, both compared on a page of their own."""
    page = lambda text: PAGE % (text.strip() + "\n" if text.strip() else "")
    marked = latexdiff(page(old), page(new), tmp)
    return marked[marked.index("\\begin{document}") + len("\\begin{document}"):marked.index("\\end{document}")].strip()


def split_tables(old, new):
    """old and new with each table replaced by \\difftable{name}, and the tables of each by name.
    A table of new is named by its first label, and a table of old by the name of the table of
    new that has one of its labels, unless an earlier table of old took that name."""
    def split(tex, name):
        found = {}

        def place(m):
            key = name(m.group(), found)
            found[key] = m.group()
            return "\\difftable{%s}" % key
        return TABLE.sub(place, tex), found

    new, new_tables = split(new, lambda table, found: (labels(table) or [f"revision{len(found)}"])[0])
    owner = {label: key for key, table in new_tables.items() for label in labels(table)}

    def old_name(table, found):
        shared = [owner[label] for label in labels(table) if label in owner and owner[label] not in found]
        return shared[0] if shared else "submitted:" + (labels(table) or [str(len(found))])[0]
    old, old_tables = split(old, old_name)
    return old, new, old_tables, new_tables


def table_diff(old, new, tmp):
    """Table new with the changes from table old marked, a thin space between a deleted and an
    added word in the same cell; either table may be empty."""
    # latexdiff takes the trim of \cmidrule(lr){2-5} for text
    rule = lambda table: re.sub(r"\\cmidrule\(([^)]*)\)", r"\\diffcmidrule{\1}", table)
    marked = re.sub(r"\\diffcmidrule\{([^}]*)\}", r"\\cmidrule(\1)", marked_text(rule(old), rule(new), tmp))
    return re.sub(r"(\\DIFdelFL\{(?:[^{}]|\{[^{}]*\})*?[^\s{}]\}\\DIFdelendFL \\DIFaddbeginFL )(?=\\DIFaddFL\{)",
                  r"\1\\,", marked)


def deleted_text(old, tmp):
    """Text old marked as deleted, with its commands kept as they are."""
    return marked_text("", old, tmp).replace("\\DIFadd", "\\DIFdel")


def struck(table, number, tmp):
    """A table of the submitted version shown deleted, numbered as it was there and marked as
    such."""
    marked = table_diff("", re.sub(r"\\label\{[^}]*\}", "", table), tmp).replace("\\DIFadd", "\\DIFdel")
    keep = "\\addtocounter{table}{-1}"
    if number:
        keep += "\\def\\thetable{%s (submitted)}\\def\\theHtable{submitted.%s}" % (number, number)
    return re.sub(r"\\begin\{table\}(?:\[[^]]*\])?", lambda m: m.group() + keep, marked, count=1)


def place_tables(diff, old_tables, new_tables, numbers, tmp):
    """diff with each \\difftable{name} replaced by its table: deleted where the table left its
    place, added where it is new or moved to, and else compared with its submitted version, cell
    by cell if its columns are unchanged and shown deleted and added if not."""
    deletion = r"%DIFDELCMD < \\difftable\{([^}]*)\}.*"
    gone = set(re.findall(deletion, diff))
    columns = lambda table: re.findall(r"\\begin\{tabular\w*\}.*", table)
    old_number = lambda table: numbers.get(next(iter(labels(table)), None))

    def deleted(m):
        return "\n" + struck(old_tables[m.group(1)], old_number(old_tables[m.group(1)]), tmp)

    def kept(m):
        new, old = new_tables[m.group(1)], old_tables.get(m.group(1))
        if old is None or m.group(1) in gone:
            return table_diff("", new, tmp)
        if columns(old) == columns(new):
            return table_diff(old, new, tmp)
        return struck(old, old_number(old), tmp) + "\n" + table_diff("", new, tmp)
    diff = re.sub(deletion, deleted, diff)
    return re.sub(r"\\difftable\{([^}]*)\}", kept, diff)


def glyphs(formula):
    """Roughly the number of symbols that a formula prints."""
    return len(re.sub(r"[{}_^\s]", "", re.sub(r"\\[A-Za-z]+", "x", formula)))


def unboxed(diff):
    """diff with each long inline formula and each URL in marked text taken out of its underline
    or strike-through, which would keep it from breaking across lines, and only coloured."""
    out, last = [], 0
    for m in re.finditer(r"\\DIF(add|del)(?:FL)?\{", diff):
        if m.start() < last:
            continue
        end = closing(diff, m.end())
        arg, pieces, depth, begin, i = diff[m.end():end], [], 0, None, 0
        while i < len(arg):
            escaped = arg[i - 1:i] == "\\"
            if arg.startswith("\\url{", i) and depth == 0 and begin is None:
                stop = closing(arg, i + 5) + 1
                pieces.append((i, stop, "\\nolinkurl" + arg[i + 4:stop]))
                i = stop
                continue
            if arg[i] in "{}" and not escaped:
                depth += 1 if arg[i] == "{" else -1
            elif arg[i] == "$" and depth == 0 and not escaped:
                if begin is None:
                    begin = i
                else:
                    if glyphs(arg[begin + 1:i]) > LONG:
                        pieces.append((begin, i + 1, arg[begin:i + 1]))
                    begin = None
            i += 1
        if not pieces:
            continue
        colour = "blue" if m.group(1) == "add" else "red"
        command, at = diff[m.start():m.end()], 0
        out.append(diff[last:m.start()])
        for a, b, plain in pieces + [(len(arg), len(arg), "")]:
            out.append(command + arg[at:a] + "}" if arg[at:a].strip() else arg[at:a])
            out.append("{\\protect\\color{%s}%s}" % (colour, plain) if plain else "")
            if plain and colour == "red" and not arg[b:].strip() and \
                    re.match(r"\\DIFdelend(?:FL)? *\\DIFaddbegin", diff[end + 1:]):
                out.append("\\ ")
            at = b
        last = end + 1
    return "".join(out) + diff[last:]


def headings(diff, toc):
    """diff with each heading shown deleted numbered as in the submitted version, whose table of
    contents is toc, the number struck through with the title."""
    number = {title: n for n, title in toc}

    def numbered(m):
        if m.group(2) not in number:
            return m.group()
        return "\\%s*{\\DIFdel{%s. %s}}" % (m.group(1), number[m.group(2)], m.group(2))
    return re.sub(r"\\((?:sub)*section)\{\\DIFdel\{([^{}]*)\}\}\n%DIFAUXCMD\n\\addtocounter\{\1\}\{-1\}%DIFAUXCMD",
                  numbered, diff)


def captions(diff, numbers):
    """diff with the struck caption of each figure shown deleted numbered as in the submitted
    version and marked as that."""
    def numbered(m):
        label = re.search(r"%DIFDELCMD < \\label\{(fig:[^}]*)\}", m.group(2))
        if not label or label.group(1) not in numbers:
            return m.group()
        return m.group(1) + "\\DIFdelFL{Figure %s (submitted).} " % numbers[label.group(1)] + m.group(2)
    return re.sub(r"(%DIFDELCMD < \\caption\{%\n\{%DIFAUXCMD\n)((?:(?!\\caption)(?!\n\}\n).)*?%DIFDELCMD < \\label\{[^}]*\})",
                  numbered, diff, flags=re.S)


def fitted(diff):
    """diff with each tabular of a table scaled down to the line width where the marks make it
    wider."""
    def fit(table):
        return re.sub(r"(\\begin\{tabular\}.*?\\end\{tabular\})",
                      r"\\begin{adjustbox}{max width=\\linewidth}\1\\end{adjustbox}", table.group(), flags=re.S)
    diff = re.sub(r"\\begin\{table\}.*?\\end\{table\}", fit, diff, flags=re.S)
    return diff.replace("\\begin{document}", "\\usepackage{adjustbox}\n\\begin{document}", 1)


def entries(bbl):
    """key -> (\\bibitem, text) of each entry of a .bbl, in its order."""
    out = {}
    for item in re.split(r"^(?=\\bibitem)", bbl[:bbl.index("\\end{thebibliography}")], flags=re.M)[1:]:
        head = re.match(r"\\bibitem(?:\[.*?\])?\{([^}]*)\}", item, re.S)
        out[head.group(1)] = (head.group(), item[head.end():].strip())
    return out


def bibliography(old_bbl, new_bbl, cited, tmp):
    """The revision's bibliography, each entry marked against the submitted entry of the same
    key, followed by the submitted entries that it no longer has, shown deleted under their
    submitted numbers."""
    old, new = entries(old_bbl), entries(new_bbl)
    words = lambda text: " ".join(text.split())
    out = [new_bbl[:new_bbl.index("\\bibitem")]]
    for key, (head, text) in new.items():
        if key not in old:
            text = marked_text("", text, tmp)
        elif words(old[key][1]) != words(text):
            text = marked_text(old[key][1], text, tmp)
        out.append(f"{head}\n{text}\n\n")
    for key in [key for key in old if key not in new]:
        out.append("\\item[] \\DIFdel{[%s (submitted)]} %s\n\n" % (cited[key][0], deleted_text(old[key][1], tmp)))
    return "".join(out) + "\\end{thebibliography}\n"


def mark(old, new, numbers, toc, references, tmp):
    """The marked document: new with the changes from old, and references as its bibliography."""
    old, new, old_tables, new_tables = split_tables(old, new)
    diff = latexdiff(old, new, tmp)
    # latexdiff leaves the preamble unmarked, where the template sets the title, authors and abstract
    for command in PREAMBLE:
        before, after = old[slice(*argument(old, command))], new[slice(*argument(new, command))]
        if before != after:
            start, end = argument(diff, command)
            diff = diff[:start] + marked_text(before, after, tmp) + diff[end:]
    diff = re.sub(r"^\\bibliography\{[^}]*\}", lambda m: references, diff, flags=re.M)
    diff = captions(headings(diff, toc), numbers)
    return fitted(unboxed(place_tables(diff, old_tables, new_tables, numbers, tmp)))


def build(tex):
    """Builds tex, whose bibliography it holds, into a PDF next to it; the LaTeX errors and
    undefined references of the build."""
    run = ["pdflatex", "-interaction=nonstopmode", tex.name]
    for cmd in (run, run, run):
        try:
            subprocess.run(cmd, cwd=tex.parent, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=600)
        except subprocess.TimeoutExpired:
            return [f"{' '.join(cmd)} did not finish"]
    log = tex.with_suffix(".log").read_text(errors="replace")
    return ([line for line in log.splitlines() if line.startswith("!")] +
            re.findall(r"LaTeX Warning: (?:Reference|Citation) `[^']*' .*? undefined", log, re.S))


def main():
    old, new = source("submitted"), source("revision")
    with tempfile.TemporaryDirectory() as tmp:
        (old_aux, old_bbl), (_, new_bbl) = built("submitted", tmp), built("revision", tmp)
        numbers = dict(re.findall(r"\\newlabel\{([^}]*)\}\{\{([^{}]*)\}", old_aux))
        toc = re.findall(r"\\contentsline \{(?:sub)*section\}\{\\numberline \{([^}]*)\}([^{}]*)\}", old_aux)
        cited = {key: (number, author) for key, number, author in
                 re.findall(r"\\bibcite\{([^}]*)\}\{\{(\d+)\}\{[^{}]*\}\{\{([^{}]*)\}\}", old_aux)}
        old = cite(resolve(old, new, numbers), list(entries(new_bbl)), cited)
        references = bibliography(old_bbl, new_bbl, cited, tmp)
        OUT.write_text(mark(old, new, numbers, toc, references, tmp))
    problems = build(OUT)
    if problems or not OUT.with_suffix(".pdf").exists():
        sys.exit(f"{OUT.with_suffix('.pdf')} not built cleanly: {problems[:5]}")
    print(f"wrote {OUT.with_suffix('.pdf').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
