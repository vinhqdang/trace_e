"""Build the submission files of the DEFER paper: PDFs, LaTeX archives and the anonymized reproduction archive.

    python scripts/package_dajour.py [--no-test]
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "paper", "dajour-defer")
SUB = os.path.join(P, "submission")
PKG = os.path.join(SUB, "revision_package")
W = tempfile.mkdtemp()
IDENT = re.compile(r"vinh|dang\b|datla|dat le\b|minh ngoc|minh\.dinh|buv\.edu|british university|millennia|claude|anthropic|github\.com/v", re.I)


def tex(src, figs=True):
    d = tempfile.mkdtemp(dir=W)
    shutil.copy(src, d)
    if figs:
        shutil.copytree(os.path.join(P, "figures"), os.path.join(d, "figures"))
    n = os.path.basename(src)
    for _ in range(3):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", n], cwd=d, capture_output=True)
    log = r.stdout.decode("latin1")
    bad = [l for l in log.split("\n") if l.startswith("!") or "undefined" in l]
    assert not bad, (n, bad[:5])
    print(n, re.findall(r"\((\d+ pages)", log))
    return os.path.join(d, n[:-4] + ".pdf")


def latex_zip(src, out):
    s = open(src, encoding="utf8").read()
    figs = sorted(set(re.findall(r"\{figures/([\w.]+)\}", s)))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(src, os.path.basename(src))
        for f in figs:
            z.write(os.path.join(P, "figures", f), "figures/" + f)
    print(os.path.basename(out), len(figs), "figures")


def repo_zip(out, test=True):
    """Code, networks, raw results and guide without names; the package name is neutral so that a search does not lead to the authors."""
    d = os.path.join(W, "reproduction")
    keep = ["REPRODUCE.md", "requirements-defer.txt", "trace_e/__init__.py", "trace_e/graphs.py", "trace_e/metrics.py", "trace_e/logging_utils.py", "trace_e/blocking/imin.py",
            "trace_e/sequential/containers.py", "trace_e/sequential/dominators.py", "trace_e/sequential/simulator.py", "scripts/adaptivity_gap.py",
            "scripts/run_revision_suite.py", "scripts/revision_extra.py", "scripts/revision_report.py", "scripts/fetch_networks.py",
            "tests/test_adaptive_engine.py", "tests/test_adaptive_delayed.py", "tests/test_adaptive_stats.py"]
    keep += ["trace_e/adaptive/" + f for f in os.listdir(os.path.join(ROOT, "trace_e", "adaptive")) if f.endswith(".py")]
    keep += [f"data/networks/{n}.csv" for n in "cagrqc cahepth gnutella08 wikivote facebook emaileucore lastfmasia euroroad internetas powergrid karate dolphin iceland highschool2013".split()]
    for b, _, fs in os.walk(os.path.join(ROOT, "results", "adaptive3")):
        if ".partial" not in b:
            keep += [os.path.relpath(os.path.join(b, f), ROOT) for f in fs]
    for b in ("tables", "figures"):
        src = "".join(open(os.path.join(P, "src", f), encoding="utf8").read() for f in os.listdir(os.path.join(P, "src")) if f.endswith(".tex"))
        used = lambda f: re.search(r"\{%s/%s(\.pdf)?\}" % (b, re.escape(os.path.splitext(f)[0])), src)  # files of the first version stay out
        keep += [f"paper/dajour-defer/{b}/{f}" for f in os.listdir(os.path.join(P, b)) if used(f)]
    ren = lambda s: s.replace("trace_e", "deferlib").replace("paper/dajour-defer", "paper").replace('"paper", "dajour-defer"', '"paper"')
    for f in keep:
        t = os.path.join(d, ren(f))
        os.makedirs(os.path.dirname(t), exist_ok=True)
        if f.endswith((".py", ".md", ".txt")):
            s = ren(open(os.path.join(ROOT, f), encoding="utf8").read())
            assert not IDENT.search(s), (f, IDENT.search(s))
            open(t, "w", encoding="utf8").write(s)
        else:
            shutil.copy(os.path.join(ROOT, f), t)
    for f in ("deferlib/blocking", "deferlib/sequential"):
        open(os.path.join(d, f, "__init__.py"), "w").close()
    if test:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=d, capture_output=True, text=True)
        print("tests in the archive:", r.stdout.strip().split("\n")[-1])
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-1000:]
        before = open(os.path.join(d, "paper/tables/main_pooled.tex")).read()
        r = subprocess.run([sys.executable, "scripts/revision_report.py"], cwd=d, capture_output=True, text=True, env=dict(os.environ, FIGPNG=W))
        assert r.returncode == 0, r.stderr[-2000:]
        diff = [f for f in os.listdir(os.path.join(d, "paper/tables")) if open(os.path.join(d, "paper/tables", f)).read() != open(os.path.join(P, "tables", f)).read()]
        print("report rebuilt from the archive; tables that differ:", diff)
        assert not diff and before
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for b, ds, fs in os.walk(d):
            ds[:] = [x for x in ds if x not in ("__pycache__", ".pytest_cache")]
            for f in fs:
                z.write(os.path.join(b, f), os.path.join("reproduction", os.path.relpath(os.path.join(b, f), d)))
    print(os.path.basename(out), f"{os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    os.makedirs(PKG, exist_ok=True)
    subprocess.run([sys.executable, os.path.join(P, "src", "assemble.py")], check=True)
    subprocess.run([sys.executable, os.path.join(P, "response", "build.py"), W], check=True)
    blind = os.path.join(P, "package", "Manuscript_blinded.tex")
    assert not re.search(r"vinh|datla|minh ngoc|buv|millennia", open(blind).read(), re.I)
    for src, figs, name in ((os.path.join(W, "Response_letter.tex"), False, "1_Response_to_reviewers.pdf"), (os.path.join(P, "package", "Cover_letter.tex"), False, "2_Cover_letter.pdf"),
                            (os.path.join(P, "package", "Title_page.tex"), False, "3_Title_page_with_author_details.pdf"), (blind, True, "4_Manuscript_without_author_details.pdf")):
        shutil.copy(tex(src, figs), os.path.join(PKG, name))
    shutil.copy(tex(os.path.join(P, "defer_dajour.tex")), os.path.join(SUB, "defer_dajour_with_authors.pdf"))
    shutil.copy(os.path.join(P, "package", "Highlights.docx"), os.path.join(PKG, "5_Highlights.docx"))
    for i in (1, 2):
        shutil.copy(os.path.join(W, f"Paste_Reviewer_{i}.txt"), os.path.join(PKG, f"0_Paste_in_box_Reviewer_{i}.txt"))
    t = " ".join(re.search(r"Data and code availability\}\n(.*?)\n\n", open(blind, encoding="utf8").read(), re.S).group(1).split())  # anonymized link: reviewers may see this field
    open(os.path.join(PKG, "7_Data_statement_for_Editorial_Manager.txt"), "w", encoding="utf8").write(re.sub(r"\\url\{([^}]*)\}", r"\1", t) + "\n")
    latex_zip(blind, os.path.join(PKG, "6_LaTeX_source_blinded.zip"))
    latex_zip(os.path.join(P, "defer_dajour.tex"), os.path.join(SUB, "defer_dajour_latex.zip"))
    new, dep = os.path.join(W, "reproduction_archive.zip"), os.path.join(SUB, "zenodo_reproduction_archive.zip")
    repo_zip(new, "--no-test" not in sys.argv)
    a, b = ({n: z.read(n) for n in z.namelist()} for z in map(zipfile.ZipFile, (new, dep)))
    print("files that differ from the archive deposited on Zenodo:", [n for n in sorted(set(a) | set(b)) if a.get(n) != b.get(n)])
    shutil.rmtree(W)
