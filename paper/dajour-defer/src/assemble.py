"""Assemble defer_dajour.tex and the blinded manuscript from the section files."""
import os, re
H = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(H)
r = lambda n: open(os.path.join(H, n), encoding="utf8").read().rstrip() + "\n"
body = "\n".join(r(n) for n in ("sec1.tex", "sec2.tex", "sec3.tex", "sec4.tex", "sec5a.tex", "sec5b.tex", "sec6a.tex", "sec6b.tex", "back.tex", "appA.tex", "appB.tex"))
if not os.environ.get("DRAFT"): body = re.sub(r"\\input\{tables/(\w+)\}", lambda m: open(os.path.join(P, "tables", m[1] + ".tex"), encoding="utf8").read().rstrip(), body)
bib = {}
for b in re.split(r"(?=\\bibitem)", r("bib.tex")):
    m = re.match(r"\\bibitem\[.*?\]\{(\w+)\}", b, re.S)
    if m:
        bib[m[1]] = b.strip()
order = []
for m in re.finditer(r"\\cite\w*(?:\[[^\]]*\])*\{([^}]*)\}", body):
    for k in m[1].split(","):
        if k.strip() not in order:
            order.append(k.strip())
miss, unused = [k for k in order if k not in bib], [k for k in bib if k not in order]
print("refs", len(order), "missing", miss, "unused", unused)
os.makedirs(os.path.join(P, "package"), exist_ok=True)
full = r("head.tex") + "\n" + body + "\n\\clearpage\n\\begin{thebibliography}{99}\n\\providecommand{\\natexlab}[1]{#1}\n\\providecommand{\\url}[1]{\\texttt{#1}}\n" + "\n".join(bib[k] for k in order if k in bib) + "\n\\end{thebibliography}\n\n\\end{document}\n"
open(os.path.join(P, "defer_dajour.tex"), "w", encoding="utf8").write(re.sub(r"%%REPO-BEGIN\n|%%REPO-END", "", full))
a, b = full.index("\\author[a]"), full.index("\\begin{abstract}")
bl = full[:a] + full[b:]
a = bl.index("\\section*{CRediT"); b = bl.index("\\section*", a + 5)
bl = bl[:a] + bl[b:]
bl = re.sub(r"%%REPO-BEGIN.*?%%REPO-END", lambda m: "in a public repository; the link is given on the title page, and an anonymized copy is supplied with the submission, to preserve anonymity during review", bl, flags=re.S)
open(os.path.join(P, "package", "Manuscript_blinded.tex"), "w", encoding="utf8").write(bl)
