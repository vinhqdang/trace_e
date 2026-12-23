"""Response letter (LaTeX) and paste-ready replies (plain text) from comments.json and replies.md.

    python paper/dajour-defer/response/build.py [output folder]
"""
import json
import os
import re
import sys

H = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else H
C = json.load(open(os.path.join(H, "comments.json"), encoding="utf8"))
T = open(os.path.join(H, "replies.md"), encoding="utf8").read()
R = {k: v.strip() for k, v in re.findall(r"^## (\S+)\n(.*?)(?=^## |\Z)", T, re.S | re.M)}
assert list(R) == list(C), set(C) ^ set(R)
left = re.findall(r"\{\{(\w+)\}\}", T)
if left:
    print("unfilled:", left)
SETS = [("E", "Editor-in-Chief", "Point"), ("A", "Associate Editor", "Point"), ("R1.", "Reviewer 1", "Comment"), ("R2.", "Reviewer 2", "Comment")]
SYM = {"√": r"$\surd$", "≤": r"$\le$", "≥": r"$\ge$", "→": r"$\to$", "∞": r"$\infty$", "×": r"$\times$", "−": r"$-$", "–": "--", "—": "---", "“": "``", "”": "''", "’": "'", "‘": "`",
       "²": r"\textsuperscript{2}", "₀": r"\textsubscript{0}", "·": r"$\cdot$", "Σ": r"$\Sigma$", "α": r"$\alpha$", "β": r"$\beta$", "δ": r"$\delta$", "θ": r"$\theta$", "κ": r"$\kappa$",
       "λ": r"$\lambda$", "σ": r"$\sigma$", "τ": r"$\tau$", "Δ": r"$\Delta$", "…": r"\ldots{}", "ő": r"{\H o}", "ı": r"{\i}", "ş": r"{\c s}"}


def esc(s):
    s = re.sub(r"([&%$#_{}])", r"\\\1", s.replace("\\", r"\textbackslash "))
    for a, b in SYM.items():
        s = s.replace(a, b)
    s = re.sub(r'"([^"]*)"', r"``\1''", s)
    return s.encode("latin1", "strict").decode("latin1")


def block(s):
    out, inlist = [], False
    for l in s.split("\n"):
        it = l.startswith("- ")
        if it and not inlist:
            out.append(r"\begin{itemize}")
        if inlist and not it:
            out.append(r"\end{itemize}")
        inlist = it
        out.append((r"\item " + esc(l[2:])) if it else esc(l))
    return "\n".join(out + ([r"\end{itemize}"] if inlist else []))


L = [r"""\documentclass[11pt]{article}
\usepackage[a4paper,margin=2.4cm]{geometry}
\usepackage[utf8]{inputenc}\usepackage[T1]{fontenc}\usepackage{lmodern,xcolor,enumitem}
\setlength{\parindent}{0pt}\setlength{\parskip}{.55em}\setlist{topsep=.2em,itemsep=.2em}\emergencystretch=3em
\newcommand{\com}[3]{\medskip\par{\bfseries #1 #2}\par{\color{black!62}\itshape #3\par}\smallskip{\bfseries Reply.}\ }
\begin{document}
\begin{center}{\Large\bfseries Response to the Editors and Reviewers}\\[.5em]
Manuscript DAJOUR-D-26-00787\\ \emph{A Deferred Frontier Blocking Framework for Adaptive Influence Minimization and Network Decision-Making}\end{center}
"""]
intro = os.path.join(H, "intro.md")
if os.path.exists(intro):
    L.append(block(open(intro, encoding="utf8").read().strip()))
P = ["Replies for the reviewer-response form, manuscript DAJOUR-D-26-00787. Each block is the reply to one comment.\n"]
for pre, who, word in SETS:
    L.append(rf"\section*{{{who}}}")
    for k in C:
        if k.startswith(pre) and (len(pre) > 1 or k[1:].isdigit()):
            n = k[len(pre):]
            body = block(R[k])
            L.append(rf"\com{{{word}}}{{{n}}}{{{block(C[k])}}}" + ("\\par\n" if body.startswith(r"\begin") else "") + body)
            P.append(f"{'=' * 78}\n{who.upper()}, {word.upper()} {n}\n{'=' * 78}\n{R[k]}\n")
L.append(r"\end{document}")
os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, "Response_letter.tex"), "w", encoding="utf8").write("\n\n".join(L) + "\n")
open(os.path.join(OUT, "Replies_to_paste.txt"), "w", encoding="utf8").write("\n".join(P))
print("comments", len(C), "longest reply", max((len(v), k) for k, v in R.items()))
