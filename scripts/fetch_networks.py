"""Download the additional real networks of the revised study and convert them to data/networks/<name>.csv.

    python scripts/fetch_networks.py            # all
    python scripts/fetch_networks.py wikivote   # selected

Every network is used as a simple undirected graph (self-loops and parallel edges dropped, nodes relabelled
0..N-1 in order of first appearance); each undirected edge carries two independent activation trials.
"""
import gzip
import io
import os
import sys
import urllib.request
import zipfile

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "networks")
SNAP = "https://snap.stanford.edu/data/"
NZ = "https://networks.skewed.de/net/"
SOURCES = {
    "cagrqc": SNAP + "ca-GrQc.txt.gz",
    "cahepth": SNAP + "ca-HepTh.txt.gz",
    "gnutella08": SNAP + "p2p-Gnutella08.txt.gz",
    "wikivote": SNAP + "wiki-Vote.txt.gz",
    "facebook": SNAP + "facebook_combined.txt.gz",
    "emaileucore": SNAP + "email-Eu-core.txt.gz",
    "lastfmasia": SNAP + "lastfm_asia.zip",
    "socepinions1": SNAP + "soc-Epinions1.txt.gz",
    "comdblp": SNAP + "bigdata/communities/com-dblp.ungraph.txt.gz",
    "euroroad": NZ + "euroroad/files/euroroad.csv.zip",
    "internetas": NZ + "internet_as/files/internet_as.csv.zip",
}


def lines(raw, url):
    if url.endswith(".gz"):
        return gzip.open(io.BytesIO(raw), "rt").read().splitlines()
    z = zipfile.ZipFile(io.BytesIO(raw))
    name = [n for n in z.namelist() if n.endswith("edges.csv")][0]
    return z.read(name).decode().splitlines()


def convert(name, src_dir=None):
    url = SOURCES[name]
    if src_dir:
        raw = open(os.path.join(src_dir, os.path.basename(url)), "rb").read()
    else:
        raw = urllib.request.urlopen(url, timeout=300).read()
    ids, edges = {}, set()
    for ln in lines(raw, url):
        tok = ln.replace(",", " ").split()
        if len(tok) < 2 or not (tok[0].isdigit() and tok[1].isdigit()) or tok[0] == tok[1]:
            continue
        u, v = ids.setdefault(tok[0], len(ids)), ids.setdefault(tok[1], len(ids))
        edges.add((min(u, v), max(u, v)))
    with open(os.path.join(OUT, name + ".csv"), "w") as f:
        f.writelines(f"{u} {v}\n" for u, v in sorted(edges))
    print(f"{name}: {len(ids)} nodes, {len(edges)} edges")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--from=")]
    src = next((a[7:] for a in sys.argv[1:] if a.startswith("--from=")), None)
    for n in args or SOURCES:
        convert(n, src)
