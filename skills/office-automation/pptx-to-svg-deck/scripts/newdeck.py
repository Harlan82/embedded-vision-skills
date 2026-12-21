# -*- coding: utf-8 -*-
"""Bootstrap a new deck build directory.

    python newdeck.py --pptx "<work>/xx-课件.pptx" --out "<work>/xx-SVG演示" [--build DIR]

Creates the build dir with paths.py + a config.py skeleton and prints the
pipeline commands. The scripts themselves stay in this skill folder and are
run with the build dir as the working directory.
"""
import argparse, io, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))

CONFIG_TPL = '''# -*- coding: utf-8 -*-
"""Per-deck editorial decisions: videos, reveal steps, text fixes, flip game."""
TITLE = "%(title)s"

# page -> video card. poster_id is the shape on the slide that becomes the card.
# fit: "land" (16:9) | "portrait" (9:16) | "square" (1:1)
VIDEOS = {
    # 8: {"poster_id": "3", "src": "assets/media/v_p8.mp4", "portrait": False, "fit": "square"},
}

# Pages with no poster shape in the PPTX: render.py injects the card itself.
EXTRA_CARDS = {
    # 2: {"id": "901", "box": [924, 205, 186, 331], "poster": "assets/media/warm_cover.png",
    #     "src": "assets/media/v_warm.mp4", "portrait": True, "caption": "备选热身操（站）"},
}

# page -> {shape_id: {"para": i, "text": "..."}} (replaces the placeholder line)
TEXT_FIX = {
    # 8: {"6": {"para": 1, "text": "点击画面，放大播放"}},
}

# page -> ordered reveal groups (shape ids). Group 1 is visible on entry,
# the rest appear on click. Question first, answer after.
STEPS = {
    # 6: [[], ["100"], ["9"], ["11"]],
}

TABLE_STEPS = {}
LINKS = {}

# Interactive memory game (翻翻乐). Cards start face up with a countdown; at 0
# they all flip to numbered backs; clicking one flips it back.
# "hide" lists shapes taken over by HTML; each card's "ids" are its PPT shapes.
GAME = {
    # 5: {"sec": 30, "hide": ["161"], "cards": [
    #     {"no": 1, "box": [x, y, w, h], "img": "assets/media/m08.png", "label": "创口贴",
    #      "ids": ["7", "138", "139"]},
    # ]},
}

# Shapes that only exist for a PowerPoint click animation (e.g. a curtain with
# an exit animation) and would otherwise cover the page.
DROP = {}

for _p, _c in EXTRA_CARDS.items():
    VIDEOS[_p] = {"poster_id": str(_c["id"]), "src": _c["src"],
                  "portrait": bool(_c.get("portrait"))}
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pptx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--build", default="")
    ap.add_argument("--title", default="")
    a = ap.parse_args()

    src = os.path.abspath(a.pptx)
    out = os.path.abspath(a.out)
    build = os.path.abspath(a.build) if a.build else os.path.join(os.path.dirname(out), ".build")
    title = a.title or os.path.splitext(os.path.basename(src))[0]

    os.makedirs(build, exist_ok=True)
    os.makedirs(os.path.join(out, "assets", "media"), exist_ok=True)
    os.makedirs(os.path.join(build, "ref"), exist_ok=True)
    os.makedirs(os.path.join(build, "shots"), exist_ok=True)

    with io.open(os.path.join(build, "paths.py"), "w", encoding="utf-8") as f:
        f.write("# -*- coding: utf-8 -*-\n")
        f.write("SRC = r'''%s'''\n" % src)
        f.write("OUT = r'''%s'''\n" % out)
        f.write("SHOT = r'''%s'''\n" % os.path.join(build, "shots"))

    cfg = os.path.join(build, "config.py")
    if not os.path.exists(cfg):
        with io.open(cfg, "w", encoding="utf-8") as f:
            f.write(CONFIG_TPL % {"title": title})

    print("build dir :", build)
    print("output dir:", out)
    print()
    print("Next steps (run from the build dir):")
    print("  1. python %s" % os.path.join(HERE, "pptx_deck.py"))
    print("  2. edit config.py: VIDEOS / STEPS / TEXT_FIX / GAME / DROP")
    print("  3. python %s" % os.path.join(HERE, "render.py"))
    print("  4. python %s   &&   python %s" % (os.path.join(HERE, "verify.py"), os.path.join(HERE, "audit.py")))
    print("  5. slidep screenshot --from-disk <pptx> --page-index N --out ref/pNN.png")
    print("  6. python %s   (headless shots + per-page diff)" % os.path.join(HERE, "shots.py"))


if __name__ == "__main__":
    main()
