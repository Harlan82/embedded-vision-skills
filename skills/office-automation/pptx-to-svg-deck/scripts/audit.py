# -*- coding: utf-8 -*-
"""Occlusion audit: later opaque shapes that cover an earlier text block.

The user asked for a deck where nothing hides anything else, so this flags any
picture / filled shape drawn after a text block whose box overlaps it.
"""
import json
import os

BUILD = os.getcwd()


def area(b):
    return max(0.0, b["w"]) * max(0.0, b["h"])


def overlap(a, b):
    w = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
    h = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
    return max(0.0, w) * max(0.0, h)


def opaque(sh):
    if sh.get("alpha", 1) < 0.9:
        return False
    if sh["kind"] == "pic":
        return True
    f = sh.get("fill") or {}
    return f.get("type") in ("solid", "grad")


def main():
    deck = json.load(open(os.path.join(BUILD, "deck.json"), encoding="utf-8"))
    total = 0
    for s in deck["slides"]:
        shapes = [x for x in s["shapes"] if not x.get("hidden")]
        for i, t in enumerate(shapes):
            txt = t.get("text")
            if not txt or not any(r.get("t", "").strip() for p in txt["paras"] for r in p["runs"]):
                continue
            if area(t["box"]) <= 0:
                continue
            for u in shapes[i + 1:]:
                if not opaque(u):
                    continue
                ov = overlap(t["box"], u["box"])
                if ov / area(t["box"]) > 0.25:
                    print("p%-2d text id%-5s %-14s covered by %s id%s  %.0f%%"
                          % (s["index"], t.get("id"), (t.get("name") or "")[:12],
                             u["kind"], u.get("id"), 100.0 * ov / area(t["box"])))
                    total += 1
    print("flagged", total)


if __name__ == "__main__":
    main()
