# -*- coding: utf-8 -*-
"""Static checks on the generated deck: page count, media wiring, step pages
and leftover placeholder copy. Run after render.py."""
import json
import os
import re
import sys

sys.path.insert(0, os.getcwd())
import paths
import config as C

BUILD = os.getcwd()
OUT = paths.OUT
HTML = os.path.join(OUT, "index.html")

fail = []


def check(name, ok, detail=""):
    print(("  ok   " if ok else "  FAIL ") + name + ("  " + detail if detail else ""))
    if not ok:
        fail.append(name)


def segment(doc, page):
    i = doc.find('data-page="%d"' % page)
    if i < 0:
        return ""
    j = doc.find('data-page="%d"' % (page + 1))
    return doc[i:j if j > 0 else len(doc)]


def main():
    doc = open(HTML, encoding="utf-8").read()
    deck = json.load(open(os.path.join(BUILD, "deck.json"), encoding="utf-8"))

    n_pages = len(deck["slides"])
    pages = re.findall(r'<section class="slide" data-page="(\d+)"', doc)
    check("%d pages" % n_pages, len(pages) == n_pages == len(set(pages)),
          "%d sections" % len(pages))

    cards = re.findall(r'class="vwrap" data-src="([^"]+)" data-poster="([^"]+)"', doc)
    check("%d video cards" % len(C.VIDEOS), len(cards) == len(C.VIDEOS), "%d cards" % len(cards))
    for i, (src, _poster) in enumerate(cards):
        path = os.path.join(OUT, src.replace("/", os.sep))
        ok = os.path.exists(path)
        check("video %d exists" % (i + 1), ok,
              "%s %.1f MB" % (os.path.basename(src), os.path.getsize(path) / 1048576.0)
              if ok else src)

    found = [p for p, cfg in sorted(C.VIDEOS.items())
             if 'data-src="%s"' % cfg["src"] in segment(doc, p)]
    check("cards on %s" % sorted(C.VIDEOS), found == sorted(C.VIDEOS), str(found))

    check("no placeholder copy", "视频在文件夹中打开" not in doc)
    check("click-to-play prompt", doc.count("点击画面，放大播放") >= len(C.TEXT_FIX))

    steps = len(re.findall(r'data-step="\d+"', doc))
    check("step shapes present", steps >= len(C.STEPS),
          "%d step elements on %d pages" % (steps, len(C.STEPS)))

    missing = []
    for ref in set(re.findall(r'(?:href|xlink:href|src)="(assets/[^"]+)"', doc)):
        if not os.path.exists(os.path.join(OUT, ref.replace("/", os.sep))):
            missing.append(ref)
    for ref in set(re.findall(r"url\(['\"]?(assets/[^'\")]+)", doc)):
        if not os.path.exists(os.path.join(OUT, ref.replace("/", os.sep))):
            missing.append(ref)
    check("media files resolve", not missing, "%d missing" % len(missing))

    dups = []
    for s in deck["slides"]:
        seen = set()
        for sh in s["shapes"]:
            sid = str(sh.get("id"))
            if sid in seen:
                dups.append("p%d:%s" % (s["index"], sid))
            seen.add(sid)
    check("unique shape ids", not dups, ", ".join(dups[:4]))

    print("\n%d checks failed" % len(fail))


if __name__ == "__main__":
    main()
