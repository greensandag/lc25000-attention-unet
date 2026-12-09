"""Fill the numbers of the manuscript from results.json.

The revised manuscript contains placeholders such as {{table5.cancer.dice:.2f}} (highlighted in cyan).
Each placeholder names a value of outputs/report/results.json and a number format. This script replaces
every placeholder with its value, turns the cyan highlight into the yellow revision highlight (or removes it
with --plain, for the response letter and the supplement), and can replace the result figures with the figures
of the same run.

    python scripts/fill_manuscript.py manuscript.docx outputs/report/results.json filled.docx \
        --figures outputs/report
    python scripts/fill_manuscript.py response.docx outputs/report/results.json response_filled.docx --plain

Formats: Python format specs (.2f, .1f, ,d, +.2f, .3f), "p" for p values (2.31e-56 style), "pct1" for a
fraction shown as a percentage with one decimal. Placeholders whose value is missing are left in place
and listed at the end, so nothing is filled silently.
"""
import argparse
import html
import json
import math
import os
import re
import shutil
import sys
import tempfile
import zipfile
from xml.sax.saxutils import escape

TOKEN = re.compile(r"\{\{([^{}:]+)(?::([^{}]*))?\}\}")
FIG_NAME = re.compile(r'name="lcseg:([^"]+)"')


def lookup(R, path):
    cur = R
    for part in path.strip().split("."):
        if isinstance(cur, dict):
            if part in cur:
                cur = cur[part]
            elif part.isdigit() and int(part) in cur:
                cur = cur[int(part)]
            else:
                return None
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return None
    return cur


def fmt(v, spec):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, (list, dict)):
        return None
    spec = (spec or "").strip()
    if isinstance(v, str):
        return v
    if spec == "p":
        if v == 0:
            return "< 1e−300"
        if v >= 0.001:
            return f"{v:.3f}"
        m, e = f"{v:.2e}".split("e")
        return f"{m}e−{abs(int(e))}"
    if spec == "pct1":
        return f"{100 * v:.1f}"
    out = format(v, spec) if spec else str(v)
    return out.replace("-", "−")


def fill_xml(xml, R, missing, plain=False):
    def rep(m):
        val = fmt(lookup(R, html.unescape(m.group(1))), html.unescape(m.group(2) or ""))
        if val is None:
            missing.append(html.unescape(m.group(0)))
            return m.group(0)
        return escape(val)
    # replace inside text nodes only
    def text_node(m):
        return m.group(1) + TOKEN.sub(rep, m.group(2)) + m.group(3)
    xml = re.sub(r"(<w:t(?: [^>]*)?>)([^<]*)(</w:t>)", text_node, xml)
    # runs whose text no longer contains a placeholder: cyan highlight -> yellow
    def run(m):
        r = m.group(0)
        if 'w:highlight w:val="cyan"' in r and not TOKEN.search(r):
            r = r.replace('<w:highlight w:val="cyan"/>', "") if plain else \
                r.replace('w:highlight w:val="cyan"', 'w:highlight w:val="yellow"')
        return r
    return re.sub(r"<w:r>.*?</w:r>|<w:r [^>]*>.*?</w:r>", run, xml, flags=re.S)


def png_size(path):
    import struct
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


def fix_extent(xml, name, w, h):
    """Keep the figure width and set the height to the aspect ratio of the new image."""
    i = xml.find(f'name="lcseg:{name}"')
    s = xml.rfind("<wp:inline", 0, i)
    e = xml.find("</wp:inline>", i)
    block = xml[s:e]
    m = re.search(r'<wp:extent cx="(\d+)" cy="(\d+)"/>', block)
    if not m:
        return xml
    cx = int(m.group(1))
    cy = int(round(cx * h / w))
    block = re.sub(r'(<wp:extent cx="\d+" cy=")\d+(")', rf"\g<1>{cy}\2", block)
    block = re.sub(r'(<a:ext cx="\d+" cy=")\d+(")', rf"\g<1>{cy}\2", block)
    return xml[:s] + block + xml[e:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("docx")
    ap.add_argument("results")
    ap.add_argument("out")
    ap.add_argument("--plain", action="store_true",
                    help="remove the highlight of filled values (letters) instead of marking them as revised")
    ap.add_argument("--figures", help="folder with the figures written by lcseg report and draw_static_figures.py")
    a = ap.parse_args()
    R = json.load(open(a.results))
    tmp = tempfile.mkdtemp()
    with zipfile.ZipFile(a.docx) as z:
        z.extractall(tmp)
    doc = os.path.join(tmp, "word", "document.xml")
    xml = open(doc, encoding="utf8").read()
    missing = []
    xml = fill_xml(xml, R, missing, a.plain)
    open(doc, "w", encoding="utf8").write(xml)
    replaced = []
    if a.figures:
        rels = open(os.path.join(tmp, "word", "_rels", "document.xml.rels"), encoding="utf8").read()
        for m in re.finditer(r'<wp:docPr [^>]*name="lcseg:([^"]+)"[^>]*/>.*?r:embed="(rId\d+)"', xml, flags=re.S):
            name, rid = m.group(1), m.group(2)
            src = os.path.join(a.figures, name)
            t = re.search(rf'Id="{rid}"[^>]*Target="([^"]+)"', rels) or re.search(rf'Target="([^"]+)"[^>]*Id="{rid}"', rels)
            if os.path.exists(src) and t and t.group(1).endswith(".png"):
                shutil.copy(src, os.path.join(tmp, "word", t.group(1)))
                replaced.append(name)
                w, h = png_size(src)
                xml = fix_extent(xml, name, w, h)
        open(doc, "w", encoding="utf8").write(xml)
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(tmp):
            for f in files:
                p = os.path.join(root, f)
                z.write(p, os.path.relpath(p, tmp))
    shutil.rmtree(tmp)
    print(f"filled placeholders; figures replaced: {replaced}")
    if missing:
        print(f"{len(missing)} placeholders without a value (left in the document):")
        for t in sorted(set(missing)):
            print("  ", t)
        sys.exit(1)


if __name__ == "__main__":
    main()
