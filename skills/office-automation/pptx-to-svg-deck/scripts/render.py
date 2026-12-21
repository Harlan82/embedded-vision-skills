# -*- coding: utf-8 -*-
"""deck.json -> index.html  (SVG deck, step reveals, in-place video cards)."""
import html, json, math, os, re, sys
import copy
from PIL import Image

sys.path.insert(0, os.getcwd())
import paths
import config as C

BUILD = os.getcwd()
OUT = paths.OUT
MEDIA = os.path.join(OUT, "assets", "media")
FIT = os.path.join(BUILD, "textfit.json")

DECK = json.load(open(os.path.join(BUILD, "deck.json"), encoding="utf-8"))
W, H = DECK["size"]["w"], DECK["size"]["h"]
FITMAP = json.load(open(FIT, encoding="utf-8")) if os.path.exists(FIT) else {}

PT = 4.0 / 3.0
FONT_STACK = {
    "微软雅黑": "'Microsoft YaHei','微软雅黑','PingFang SC',sans-serif",
    "楷体": "KaiTi,'楷体',STKaiti,serif",
    "黑体": "SimHei,'黑体',sans-serif",
    "腾讯体 W7": "'Microsoft YaHei','微软雅黑',sans-serif",
}


def esc(s):
    return html.escape(str(s), quote=True)


def n(v):
    return ("%.2f" % float(v)).rstrip("0").rstrip(".")


def hex_rgba(h, a):
    h = h.lstrip("#")
    return "rgba(%d,%d,%d,%s)" % (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), n(a))


GRAD_DEFS = {}
SLIDE_NO = 1


def grad_def(fill):
    """Stable id per gradient so identical fills share one <defs> entry."""
    sig = "|".join("%s:%s:%s" % (s["pos"], s["color"], s.get("alpha", 1)) for s in fill["stops"])
    sig += "@%s" % fill.get("angle", 90)
    # the id must be unique per slide: two <svg> roots in one HTML document
    # cannot share a paint server, Chrome resolves url(#id) document-wide.
    gid = "gr%d_%s" % (SLIDE_NO, hex(abs(hash(sig)) & 0xFFFFF)[2:])
    if gid not in GRAD_DEFS:
        a = math.radians(fill.get("angle", 90))
        dx, dy = math.sin(a), -math.cos(a)
        stops = "".join(
            '<stop offset="%s" stop-color="%s"%s/>'
            % (n(s["pos"]), s["color"],
               (' stop-opacity="%s"' % n(s.get("alpha", 1)))
               if s.get("alpha", 1) < 0.999 else "")
            for s in fill["stops"])
        GRAD_DEFS[gid] = ('<linearGradient id="%s" x1="%s" y1="%s" x2="%s" y2="%s">%s</linearGradient>'
                          % (gid, n(0.5 - 0.5 * dx), n(0.5 - 0.5 * dy),
                             n(0.5 + 0.5 * dx), n(0.5 + 0.5 * dy), stops))
    return gid


def fill_attr(fill):
    if not fill or fill.get("type") == "none":
        return 'fill="none"'
    if fill["type"] == "solid":
        s = 'fill="%s"' % fill["color"]
        if fill.get("alpha", 1) < 0.999:
            s += ' fill-opacity="%s"' % n(fill["alpha"])
        return s
    if fill["type"] == "grad" and fill.get("stops"):
        return 'fill="url(#%s)"' % grad_def(fill)
    return 'fill="none"'


def stroke_attr(sh):
    ln = sh.get("line")
    if not ln or not ln.get("w"):
        return ""
    s = 'stroke="%s" stroke-width="%s"' % (ln["color"], n(ln["w"]))
    if ln.get("alpha", 1) < 0.999:
        s += ' stroke-opacity="%s"' % n(ln["alpha"])
    return s


# --------------------------------------------------------------- image prep --
def white_key(src, dst, thr=236, full=250):
    im = Image.open(src).convert("RGBA")
    px = im.load()
    w, h = im.size
    for y in range(h):
        for x in range(w):
            r, g, b, a = px[x, y]
            v = min(r, g, b)
            neutral = (max(r, g, b) - v) <= 12
            if not neutral:
                continue
            if v >= full:
                px[x, y] = (r, g, b, 0)
            elif v >= thr:
                px[x, y] = (r, g, b, int(a * (full - v) / float(full - thr)))
    im.save(dst)


def border_white(path):
    im = Image.open(path).convert("RGB")
    im.thumbnail((200, 200))
    w, h = im.size
    px = im.load()
    ring = max(2, int(min(w, h) * 0.02))
    tot = wht = 0
    for y in range(h):
        for x in range(w):
            if x < ring or y < ring or x >= w - ring or y >= h - ring:
                tot += 1
                if min(px[x, y]) >= 242:
                    wht += 1
    return wht / float(max(tot, 1))


def prepare_images(slides):
    done = {}
    area = W * H
    for s in slides:
        for sh in s["shapes"]:
            if not sh.get("image"):
                continue
            b = sh["box"]
            if b["w"] * b["h"] > area * 0.72:
                continue
            name = os.path.basename(sh["image"])
            if name in done:
                if done[name]:
                    sh["image"] = "assets/media/" + done[name]
                continue
            src = os.path.join(MEDIA, name)
            if not os.path.exists(src):
                continue
            if border_white(src) < 0.62:
                done[name] = None
                continue
            dst_name = os.path.splitext(name)[0] + "_k.png"
            try:
                white_key(src, os.path.join(MEDIA, dst_name))
            except Exception as e:
                print("  key fail", name, e)
                done[name] = None
                continue
            done[name] = dst_name
            sh["image"] = "assets/media/" + dst_name
            sh["keyed"] = True
    print("white-keyed illustrations:", sum(1 for v in done.values() if v))


# -------------------------------------------------------------------- text ---
def run_html(r, scale=1.0):
    st = ["font-size:%spx" % n(r["sz"] * PT * scale)]
    st.append("font-family:%s" % FONT_STACK.get(r.get("font") or "", FONT_STACK["微软雅黑"]))
    if r.get("b"):
        st.append("font-weight:700")
    if r.get("i"):
        st.append("font-style:italic")
    if r.get("u"):
        st.append("text-decoration:underline")
    st.append("color:%s" % r.get("color", "#222222"))
    if r.get("alpha", 1) < 0.999:
        st.append("opacity:%s" % n(r["alpha"]))
    ol = r.get("outline")
    if ol and ol.get("w"):
        # CSS strokes are centred on the glyph edge like PowerPoint's, but a
        # full-width stroke fattens the letterform; half width reads closer.
        r["_stroke"] = "-webkit-text-stroke:%.2fpx %s;paint-order:stroke fill;" % (
            max(0.4, ol["w"]), hex_rgba(ol["color"], ol.get("alpha", 1)))
        st.append(r["_stroke"])
    sh = r.get("shadow")
    if sh:
        a = math.radians(sh["dir"])
        st.append("text-shadow:%spx %spx %spx %s"
                  % (n(sh["dist"] * math.cos(a)), n(sh["dist"] * math.sin(a)),
                     n(sh["blur"]), hex_rgba(sh["color"], sh["alpha"])))
    if r.get("baseline"):
        st.append("vertical-align:%s" % ("super" if r["baseline"] > 0 else "sub"))
        st.append("font-size:%spx" % n(r["sz"] * PT * 0.7 * scale))
    txt = esc(r.get("t", "")).replace("\n", "<br/>")
    return '<span style="%s">%s</span>' % (";".join(st), txt)


# Wingdings squares are drawn as CSS boxes: the Unicode substitutes (U+25A1)
# come from a CJK font and sit too small and too low next to the text.
WINGDING = {"p": "\x00sq", "n": "\x00sqf", "o": "\x00cir", "q": "\x00sq",
            "l": "\u25cf", "u": "\x00dia", "\u00a7": "\u2022", "\u00d8": "\u27a2",
            "\u00fc": "\u2713"}


def bullet_glyph(ch, font=None):
    if font and "wingding" in font.lower():
        return WINGDING.get(ch, "\x00sq")
    return ch


def para_html(p, scale=1.0):
    # The paragraph itself needs the run's font size: with the default 16px
    # strut, line-height:1.8 resolved to 28.8px and the first line of every
    # block sat far too low (and every line pitch came out wrong).
    base = max([(r.get("sz") or 18) for r in p["runs"]] or [18]) * PT * scale
    st = ["font-size:%spx" % n(base),
          "text-align:%s" % {"l": "left", "ctr": "center", "r": "right",
                             "just": "justify"}.get(p["algn"], "left")]
    if p.get("marL"):
        st.append("margin-left:%spx" % n(p["marL"]))
    if p.get("indent"):
        st.append("text-indent:%spx" % n(p["indent"]))
    ls = p.get("lnSpc", 1.0)
    if isinstance(ls, list):
        st.append("line-height:%spx" % n(ls[1] * PT))
    else:
        st.append("line-height:%.3f" % (1.2 * float(ls)))
    if p.get("spcBef"):
        st.append("margin-top:%spx" % n(p["spcBef"]))
    if p.get("spcAft"):
        st.append("margin-bottom:%spx" % n(p["spcAft"]))
    body = "".join(run_html(r, scale) for r in p["runs"])
    if p.get("bullet") and body.strip():
        g = bullet_glyph(p["bullet"], p.get("bfont"))
        bsz = (p["runs"][0].get("sz") or 18) * PT * scale if p["runs"] else 24.0
        hang = -min(0.0, p.get("indent") or 0.0)
        if g[0] == "\x00":
            cls = {"\x00sq": " sq", "\x00sqf": " sq fill", "\x00cir": " cir",
                   "\x00arr": " arr", "\x00dia": " dia"}[g]
            txt = ""
        else:
            cls, txt = "", esc(g)
        style = "font-size:%spx" % n(bsz)
        if hang:
            # the bullet owns the hanging indent: its advance is fixed by the
            # paragraph indent, so the glyph must live inside a fixed-width box
            style += ";width:%spx" % n(hang)
            cls += " hang"
        body = '<span class="bu%s" style="%s">%s</span>' % (cls, style, txt) + body
    return '<p style="%s">%s</p>' % (";".join(st), body)


def _ascii_only(t):
    txt = "".join(r.get("t", "") for p in t["paras"] for r in p["runs"])
    return bool(txt.strip()) and all(ord(c) < 128 or c in "āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜüńňǹ"
                                     for c in txt)



CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
ROMAN = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"),
         (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"),
         (5, "V"), (4, "IV"), (1, "I")]


def _roman(nv, upper=True):
    out = ""
    for v, s in ROMAN:
        while nv >= v:
            out += s
            nv -= v
    return out if upper else out.lower()


def autonum_glyph(kind, idx):
    """DrawingML buAutoNum type -> the literal text PowerPoint would draw."""
    if kind.startswith("circleNum"):
        return CIRCLED[idx - 1] if 0 < idx <= len(CIRCLED) else "%d" % idx
    if kind.startswith("arabicParenR"):
        return "%d)" % idx
    if kind.startswith("arabicParenBoth"):
        return "(%d)" % idx
    if kind.startswith("arabicPlain"):
        return "%d" % idx
    if kind.startswith("romanUc"):
        return _roman(idx) + ("." if kind.endswith("Period") else "")
    if kind.startswith("romanLc"):
        return _roman(idx, False) + ("." if kind.endswith("Period") else "")
    if kind.startswith("alphaUc"):
        return chr(ord("A") + idx - 1) + ("." if kind.endswith("Period") else "")
    if kind.startswith("alphaLc"):
        return chr(ord("a") + idx - 1) + ("." if kind.endswith("Period") else "")
    return "%d." % idx


def resolve_autonum(paras):
    """Turn 'num:type' placeholders into real glyphs, one counter per list."""
    counters = {}
    for p in paras:
        b = p.get("bullet")
        if not b or not str(b).startswith("num:"):
            continue
        kind = str(b)[4:]
        counters[kind] = counters.get(kind, 0) + 1
        p["bullet"] = autonum_glyph(kind, counters[kind])
    return paras


def text_block(t, scale=1.0, dy=0.0, dx=0.0):
    ins = t["insets"]
    just = {"t": "flex-start", "ctr": "center", "b": "flex-end"}.get(t["anchor"], "flex-start")
    pad = "padding:%spx %spx %spx %spx" % (n(ins["t"]), n(ins["r"]), n(ins["b"]), n(ins["l"]))
    nowrap = "white-space:nowrap;" if _ascii_only(t) else ""
    if dy or dx:
        nowrap += "transform:translate(%spx,%spx);" % (n(dx), n(dy))
    paras = [para_html(p, scale) for p in resolve_autonum(t["paras"])]
    return ('<div class="tb" style="%s;justify-content:%s"><div class="tbi" style="%s">%s</div></div>'
            % (pad, just, nowrap, "".join(paras)))


def fo(sh, key):
    b = sh["box"]
    t = sh["text"]
    cfg = FITMAP.get(key, {})
    grow = cfg.get("grow", 0)
    scale = cfg.get("scale", 1.0)
    grow = max(grow, 0)
    if t["anchor"] == "ctr":
        y = b["y"] - grow / 2.0
    elif t["anchor"] == "b":
        y = b["y"] - grow
    else:
        y = b["y"]
    return ('<foreignObject class="fo" data-k="%s" x="%s" y="%s" width="%s" height="%s">%s</foreignObject>'
            % (key, n(b["x"]), n(y), n(b["w"]), n(b["h"] + grow),
               text_block(t, scale, cfg.get("dy", 0), cfg.get("dx", 0))))


# ------------------------------------------------------------------ shapes ---
def radius(sh):
    try:
        a = float(str(sh["geom"].get("adj", {}).get("adj", "16667")).replace("val", "").strip())
    except Exception:
        a = 16667.0
    return min(sh["box"]["w"], sh["box"]["h"]) * a / 100000.0


def callout(sh):
    b = sh["box"]
    adj = sh["geom"].get("adj", {})

    def val(k):
        try:
            return float(str(adj.get(k, "0")).replace("val", "").strip()) / 100000.0
        except Exception:
            return 0.0

    a1, a2 = val("adj1"), val("adj2")
    cx, cy = b["x"] + b["w"] / 2, b["y"] + b["h"] / 2
    rx, ry = b["w"] / 2, b["h"] / 2
    # OOXML: adj1/adj2 are offsets from the centre measured in full width/height
    # (default -20833 / 62500 puts the tip just below-left of the bubble).
    tx, ty = cx + a1 * b["w"], cy + a2 * b["h"]
    ang = math.atan2((ty - cy) / max(ry, 1e-6), (tx - cx) / max(rx, 1e-6))
    sp = 0.36
    p1 = (cx + rx * math.cos(ang - sp), cy + ry * math.sin(ang - sp))
    p2 = (cx + rx * math.cos(ang + sp), cy + ry * math.sin(ang + sp))
    f = fill_attr(sh["fill"])
    st = stroke_attr(sh)
    ell = ('<ellipse cx="%s" cy="%s" rx="%s" ry="%s" %s %s/>'
           % (n(cx), n(cy), n(rx), n(ry), f, st))
    if not sh.get("_tail", True):
        return ell
    return (ell + '<path d="M%s %s L%s %s L%s %s Z" %s %s/>'
            % (n(p1[0]), n(p1[1]), n(tx), n(ty), n(p2[0]), n(p2[1]), f, st))


def table(sh, row_steps, page):
    b = sh["box"]
    xs = [b["x"]]
    for c in sh["cols"]:
        xs.append(xs[-1] + c)
    ys = [b["y"]]
    for r in sh["rows"]:
        ys.append(ys[-1] + r)
    rows = {}
    for cell in sh["cells"]:
        rows.setdefault(cell["row"], []).append(cell)
    out = []
    for ri in sorted(rows):
        step = row_steps.get(ri, 1)
        cls = "sh" + (" step" if step > 1 else "")
        parts = []
        for cell in rows[ri]:
            x0 = xs[cell["col"]]
            x1 = xs[min(cell["col"] + cell["span"], len(xs) - 1)]
            y0 = ys[cell["row"]]
            y1 = ys[min(cell["row"] + cell["hspan"], len(ys) - 1)]
            parts.append('<rect x="%s" y="%s" width="%s" height="%s" %s/>'
                         % (n(x0), n(y0), n(x1 - x0), n(y1 - y0), fill_attr(cell["fill"])))
            for side, co in (("l", (x0, y0, x0, y1)), ("r", (x1, y0, x1, y1)),
                             ("t", (x0, y0, x1, y0)), ("b", (x0, y1, x1, y1))):
                bd = cell["borders"].get(side)
                if bd:
                    parts.append('<line x1="%s" y1="%s" x2="%s" y2="%s" stroke="%s" stroke-width="%s"/>'
                                 % (n(co[0]), n(co[1]), n(co[2]), n(co[3]), bd["color"], n(bd["w"])))
            if cell.get("text"):
                parts.append('<foreignObject class="fo" x="%s" y="%s" width="%s" height="%s">%s</foreignObject>'
                             % (n(x0 + cell["marL"]), n(y0 + cell["marT"]),
                                n(max(4, x1 - x0 - cell["marL"] - cell["marR"])),
                                n(max(4, y1 - y0 - cell["marT"] - cell["marB"])),
                                text_block(cell["text"])))
        out.append('<g class="%s" data-step="%d" style="--d:%d">%s</g>'
                   % (cls, step, 80 + ri * 70, "".join(parts)))
    return "".join(out)


def picture(sh, page):
    b = sh["box"]
    crop = sh.get("crop") or {}
    l, t, r, bo = (crop.get(k, 0) for k in ("l", "t", "r", "b"))
    vw = b["w"] / max(1e-6, 1 - l - r)
    vh = b["h"] / max(1e-6, 1 - t - bo)
    x = b["x"] - l * vw
    y = b["y"] - t * vh
    tf = []
    if b.get("flipH"):
        tf.append("translate(%s,0) scale(-1,1)" % n(2 * b["x"] + b["w"]))
    if b.get("flipV"):
        tf.append("translate(0,%s) scale(1,-1)" % n(2 * b["y"] + b["h"]))
    tr = ' transform="%s"' % " ".join(tf) if tf else ""
    op = ' opacity="%s"' % n(sh["alpha"]) if sh.get("alpha", 1) < 0.999 else ""
    geo = sh.get("geom", {}).get("type")
    cid = "cp%d_%s" % (page, sh.get("id"))
    if geo == "roundRect":
        rad = radius(sh)
        clip_shape = '<rect x="%s" y="%s" width="%s" height="%s" rx="%s" ry="%s"/>' % (
            n(b["x"]), n(b["y"]), n(b["w"]), n(b["h"]), n(rad), n(rad))
    elif geo == "ellipse":
        clip_shape = '<ellipse cx="%s" cy="%s" rx="%s" ry="%s"/>' % (
            n(b["x"] + b["w"] / 2), n(b["y"] + b["h"] / 2), n(b["w"] / 2), n(b["h"] / 2))
    else:
        clip_shape = '<rect x="%s" y="%s" width="%s" height="%s"/>' % (
            n(b["x"]), n(b["y"]), n(b["w"]), n(b["h"]))
    defs = '<defs><clipPath id="%s">%s</clipPath></defs>' % (cid, clip_shape)
    return ('%s<image x="%s" y="%s" width="%s" height="%s"%s%s clip-path="url(#%s)"'
            ' preserveAspectRatio="none" href="%s" xlink:href="%s"/>'
            % (defs, n(x), n(y), n(vw), n(vh), tr, op, cid,
               esc(sh["image"]), esc(sh["image"])))


def video_card(sh, cfg):
    b = sh["box"]
    poster = sh.get("image", "")
    return ('<foreignObject class="fo" x="%s" y="%s" width="%s" height="%s">'
            '<div xmlns="http://www.w3.org/1999/xhtml" class="vwrap" data-src="%s"'
            ' data-poster="%s" data-portrait="%s" data-fit="%s"%s style="background-image:url(&quot;%s&quot;)">'
            '<video class="v-inline" controls playsinline preload="none" poster="%s">'
            '<source src="%s" type="video/mp4"/></video>'
            '<button class="v-open" type="button" aria-label="播放视频">'
            '<span class="v-playico"></span><span class="v-playtxt">点击播放视频</span>'
            '</button></div></foreignObject>'
            % (n(b["x"]), n(b["y"]), n(b["w"]), n(b["h"]), cfg["src"], esc(poster),
               "1" if cfg.get("portrait") else "0",
               cfg.get("fit") or ("portrait" if cfg.get("portrait") else "land"),
               ' data-narrow="1"' if b["w"] < 420 else "",
               esc(poster), esc(poster), cfg["src"]))


def connector(sh):
    b = sh["box"]
    ln = sh["line"] or {}
    if not ln.get("w"):
        return ""
    fh, fv = b.get("flipH"), b.get("flipV")
    x1 = b["x"] + (b["w"] if fh else 0)
    y1 = b["y"] + (b["h"] if fv else 0)
    x2 = b["x"] + (0 if fh else b["w"])
    y2 = b["y"] + (0 if fv else b["h"])
    dash = ' stroke-dasharray="6 5"' if ln.get("dash") not in (None, "solid") else ""
    return ('<line x1="%s" y1="%s" x2="%s" y2="%s" stroke="%s" stroke-width="%s"'
            ' stroke-opacity="%s" stroke-linecap="round"%s/>'
            % (n(x1), n(y1), n(x2), n(y2), ln["color"], n(ln["w"]),
               n(ln.get("alpha", 1)), dash))


def shadow_css(sh):
    s = sh.get("shadow")
    if not s:
        return ""
    return "filter:drop-shadow(%spx %spx %spx %s)" % (
        n(s["dx"]), n(s["dy"]), n(s["blur"]),
        hex_rgba(s["color"], min(1.0, s.get("alpha", 0.4) + 0.3)))


HEART_D = ("M10800 21600C10800 21600 0 13800 0 7800C0 3400 3200 0 6800 0"
           "C9200 0 10800 1800 10800 3800C10800 1800 12400 0 14800 0"
           "C18400 0 21600 3400 21600 7800C21600 13800 10800 21600 10800 21600Z")


def preset_shape(sh, geo):
    """Preset geometries that are not plain rect/ellipse/roundRect."""
    b = sh["box"]
    x, y, w, h = b["x"], b["y"], b["w"], b["h"]
    fa, sa = fill_attr(sh["fill"]), stroke_attr(sh)
    if geo == "heart":
        return ('<g transform="translate(%s,%s) scale(%.8f,%.8f)">'
                '<path d="%s" %s %s vector-effect="non-scaling-stroke"/></g>'
                % (n(x), n(y), w / 21600.0, h / 21600.0, HEART_D, fa, sa))
    if geo == "mathMultiply":
        # two rounded bars at +-45 deg; the X fills the middle ~67% of the box
        s = min(w, h)
        L, t, r = s * 0.725, s * 0.227, s * 0.040
        cx, cy = x + w / 2, y + h / 2
        bar = ('<rect x="%s" y="%s" width="%s" height="%s" rx="%s" ry="%s" %s/>'
               % (n(-L / 2), n(-t / 2), n(L), n(t), n(r), n(r), fa))
        return ('<g transform="translate(%s,%s) rotate(45)">%s</g>'
                '<g transform="translate(%s,%s) rotate(-45)">%s</g>'
                % (n(cx), n(cy), bar, n(cx), n(cy), bar))
    if geo == "rightArrow":
        adj = sh["geom"].get("adj") or {}
        a1 = float(adj.get("adj1", 50000))
        a2 = float(adj.get("adj2", 50000))
        ss = min(w, h)
        dy = h * a1 / 200000.0
        dx = ss * a2 / 100000.0
        hc = y + h / 2
        d = ("M%s %s L%s %s L%s %s L%s %s L%s %s L%s %s L%s %s Z"
             % (n(x), n(hc - dy), n(x + w - dx), n(hc - dy), n(x + w - dx), n(y),
                n(x + w), n(hc), n(x + w - dx), n(y + h), n(x + w - dx), n(hc + dy),
                n(x), n(hc + dy)))
        return '<path d="%s" %s %s/>' % (d, fa, sa)
    return None


def shape(sh, page, step):
    b = sh["box"]
    key = "p%d:%s" % (page, sh.get("id"))
    cls = "sh" + (" step" if step > 1 else "") + (" title" if sh.get("_title") else "")
    body = ""
    if sh["kind"] == "pic":
        cfg = C.VIDEOS.get(page)
        if cfg and str(cfg.get("poster_id")) == str(sh.get("id")):
            body = video_card(sh, cfg)
        else:
            body = picture(sh, page)
    elif sh["kind"] == "sp":
        geo = sh["geom"]["type"]
        if geo == "line":
            body = connector(sh)
        elif geo == "wedgeEllipseCallout":
            body = callout(sh)
        elif geo == "ellipse":
            body = '<ellipse cx="%s" cy="%s" rx="%s" ry="%s" %s %s/>' % (
                n(b["x"] + b["w"] / 2), n(b["y"] + b["h"] / 2), n(b["w"] / 2), n(b["h"] / 2),
                fill_attr(sh["fill"]), stroke_attr(sh))
        elif geo == "custom":
            g = sh["geom"]
            pw = g.get("pw") or b["w"] or 1
            ph = g.get("ph") or b["h"] or 1
            sx, sy = (b["w"] / pw), (b["h"] / ph)
            body = ('<g transform="translate(%s,%s) scale(%s,%s)">'
                    '<path d="%s" %s %s vector-effect="non-scaling-stroke"/></g>'
                    % (n(b["x"]), n(b["y"]), "%.8f" % sx, "%.8f" % sy, g["d"],
                       fill_attr(sh["fill"]), stroke_attr(sh)))
        elif geo == "roundRect":
            rad = radius(sh)
            body = '<rect x="%s" y="%s" width="%s" height="%s" rx="%s" ry="%s" %s %s/>' % (
                n(b["x"]), n(b["y"]), n(b["w"]), n(b["h"]), n(rad), n(rad),
                fill_attr(sh["fill"]), stroke_attr(sh))
        else:
            body = preset_shape(sh, geo)
            if body is None:
                body = '<rect x="%s" y="%s" width="%s" height="%s" %s %s/>' % (
                    n(b["x"]), n(b["y"]), n(b["w"]), n(b["h"]),
                    fill_attr(sh["fill"]), stroke_attr(sh))
        if sh.get("text") and any(r.get("t", "").strip()
                                  for p in sh["text"]["paras"] for r in p["runs"]):
            body += fo(sh, key)
    elif sh["kind"] == "cxn":
        body = connector(sh)
    if not body:
        return ""
    style = ' style="--d:%d%s"' % (sh.get("_d", 0), (";" + sh["_css"]) if sh.get("_css") else "")
    dstep = ' data-step="%d"' % step if step > 1 else ""
    inner = '<g class="%s"%s%s>%s</g>' % (cls, dstep, style, body)
    rot = b.get("rot") or 0
    if rot:
        return ('<g transform="rotate(%s %s %s)">%s</g>'
                % (n(rot), n(b["x"] + b["w"] / 2), n(b["y"] + b["h"] / 2), inner))
    return inner


def render_slide(s):
    global SLIDE_NO
    page = s["index"]
    SLIDE_NO = page
    plan = C.STEPS.get(page)
    step_of = {}
    if plan:
        for i, group in enumerate(plan, 1):
            for sid in group:
                step_of[str(sid)] = i
    calls = [x for x in s["shapes"] if x.get("geom", {}).get("type") == "wedgeEllipseCallout"]
    for k, c in enumerate(calls):
        c["_tail"] = not any(abs(d["box"]["x"] - c["box"]["x"]) + abs(d["box"]["y"] - c["box"]["y"]) < 30
                             for d in calls[k + 1:])
    gcfg = C.GAME.get(page)
    hide_ids = set(str(x) for x in getattr(C, "DROP", {}).get(page, []))
    if gcfg:
        hide_ids |= set(str(x) for x in gcfg.get("hide", []))
        for c in gcfg["cards"]:
            hide_ids |= set(str(x) for x in c["ids"])
    parts = []
    i = 0
    for sh in s["shapes"]:
        if sh.get("hidden") or str(sh.get("id")) in hide_ids:
            continue
        i += 1
        sh["_d"] = min(620, 40 + i * 55)
        css = shadow_css(sh)
        sh["_css"] = css
        if sh["kind"] == "table":
            parts.append(table(sh, C.TABLE_STEPS.get(page, {}), page))
            continue
        step = step_of.get(str(sh.get("id")), 1)
        parts.append(shape(sh, page, step))
    body = "".join(parts)
    # gradient ids are document-scoped: every slide needs its own copy of the
    # defs it references, even when the same gradient was already emitted before.
    used = set(re.findall(r"url\(#(gr\d+_[0-9a-fA-F]+)\)", body))
    defs = "".join(GRAD_DEFS[k] for k in used if k in GRAD_DEFS)
    defs = "<defs>" + defs + "</defs>" if defs else ""
    game = game_html(page, gcfg) if gcfg else ""
    return ('<section class="slide" data-page="%d" id="p%d">'
            '<svg class="cv" viewBox="0 0 %s %s" width="%s" height="%s">%s%s</svg>%s</section>'
            % (page, page, n(W), n(H), n(W), n(H), defs, body, game))


def game_html(page, cfg):
    sec = int(cfg.get("sec", 30))
    cards = []
    for i, c in enumerate(cfg["cards"]):
        x, y, w, h = c["box"]
        cards.append(
            '<div class="fgcard" data-no="%d" style="left:%spx;top:%spx;width:%spx;'
            'height:%spx;--i:%d"><div class="fgin">'
            '<div class="fgface fgfront"><img src="%s" alt="%s"/><span>%s</span></div>'
            '<div class="fgface fgback"><b>%d</b></div>'
            '</div></div>'
            % (c["no"], n(x), n(y), n(w), n(h), i,
               esc(c["img"]), esc(c["label"]), esc(c["label"]), c["no"]))
    return ('<div class="fgame" data-page="%d" data-sec="%d">'
            '<div class="fgtimer" aria-hidden="true">'
            '<svg viewBox="0 0 44 44"><circle class="fgr-bg" cx="22" cy="22" r="18"/>'
            '<circle class="fgr" cx="22" cy="22" r="18"/></svg>'
            '<span class="fgnum">%d</span><i>秒</i></div>'
            '<button class="fgreset" type="button" title="重新计时" aria-label="重新计时">&#8635;</button>'
            '%s</div>' % (page, sec, sec, "".join(cards)))


CSS = r"""
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:#161110;overflow:hidden;
  font-family:"Microsoft YaHei","微软雅黑",sans-serif}
#stage{position:fixed;inset:0;display:flex;align-items:center;justify-content:center}
.slide{position:absolute;width:1280px;height:720px;display:none;overflow:hidden;
  transform-origin:50% 50%;background:#fff}
.slide.active{display:block}
.cv{display:block;width:1280px;height:720px}
.fo{overflow:visible}
.tb{position:relative;width:100%;height:100%;display:flex;flex-direction:column;overflow:visible;
  word-break:normal;overflow-wrap:break-word;line-break:strict}
.tbi{width:100%}
.tb p{margin:0}
.tb .bu{display:inline-block;margin-right:.26em;text-align:center}
/* PowerPoint right-aligns the bullet inside its hanging indent, so a wide
   marL does not push the glyph away from the text */
.tb .bu.hang{margin-right:0}
.tb .bu.sq::before,.tb .bu.cir::before{content:"";display:inline-block;box-sizing:border-box;
  width:.64em;height:.64em;border:.1em solid currentColor;vertical-align:.11em}
.tb .bu.cir::before{border-radius:50%}
.tb .bu.fill::before{background:currentColor}
.tb .bu.dia::before{content:"";display:inline-block;width:.56em;height:.56em;
  background:currentColor;transform:rotate(45deg);vertical-align:.04em}
.tb .bu.arr{font-size:.82em;line-height:1}
html.js .slide.active .sh{animation:riseIn .5s cubic-bezier(.18,.9,.28,1.05) both;
  animation-delay:calc(var(--d,0) * 1ms);transform-box:fill-box;transform-origin:50% 50%}
html.js .slide.active .sh.title{animation:tpop .6s cubic-bezier(.2,1.05,.3,1.16) both}
@keyframes riseIn{from{opacity:0;transform:translateY(13px) scale(.988)}to{opacity:1;transform:none}}
@keyframes tpop{0%{opacity:0;transform:translateY(16px) scale(.95)}
  62%{opacity:1;transform:translateY(-3px) scale(1.012)}100%{opacity:1;transform:none}}
/* the riseIn keyframes are more specific than .sh.step and would reveal
   the answer groups on page entry; kill the animation for step shapes */
html.js .slide.active .sh.step{animation:none;opacity:0;visibility:hidden;pointer-events:none}
html.js .slide.active .sh.step.shown{opacity:1;visibility:visible;pointer-events:auto;
  animation:popStep .44s cubic-bezier(.2,1.1,.3,1.12) both}
@keyframes popStep{0%{opacity:0;transform:scale(.92) translateY(9px)}
  60%{opacity:1;transform:scale(1.015)}100%{opacity:1;transform:none}}
#bar{position:fixed;left:0;right:0;bottom:0;height:44px;display:flex;align-items:center;gap:8px;
  padding:0 16px;background:linear-gradient(to top,rgba(24,14,10,.5),transparent);
  opacity:.25;transition:opacity .25s;z-index:40}
#bar:hover{opacity:1}
#bar button{border:0;background:rgba(255,255,255,.92);color:#5a3327;border-radius:8px;
  width:32px;height:26px;font:600 14px/1 system-ui;cursor:pointer}
#bar button:hover{background:#fff}
#bar #mag{display:flex;align-items:center;justify-content:center;padding:0}
#bar #mag.on{background:#E2562A;color:#fff}
body.magon #stage,body.magon #stage *{cursor:zoom-in}
.tb .mgc{display:inline-block;text-indent:0;transform-origin:50% 78%;
  transition:transform .1s cubic-bezier(.2,.9,.3,1.22)}
#dots{display:flex;gap:5px;margin-left:8px}
.dot{width:6px;height:6px;border-radius:50%;background:rgba(255,255,255,.42);transition:.2s}
.dot.on{background:#fff;transform:scale(1.4)}
#count{color:#fff;font:600 12px/1 ui-monospace,monospace;letter-spacing:.05em;margin-left:auto}
#hint{position:fixed;right:22px;bottom:56px;z-index:41;display:flex;align-items:center;gap:8px;
  padding:8px 14px;border-radius:999px;background:rgba(34,20,15,.66);color:#fff;
  font:600 13px/1 "Microsoft YaHei",sans-serif;backdrop-filter:blur(6px);
  opacity:0;transform:translateY(6px);transition:.28s;pointer-events:none}
#hint.on{opacity:1;transform:none}
#hint .k{padding:2px 6px;border-radius:5px;background:rgba(255,255,255,.2);font-size:11px}
.vwrap{position:relative;width:100%;height:100%;border-radius:10px;overflow:hidden;
  background-color:#000;background-size:cover;background-position:center;cursor:pointer;
  box-shadow:0 10px 30px rgba(60,25,10,.26)}
.vwrap:after{content:"";position:absolute;inset:0;border-radius:10px;pointer-events:none;
  box-shadow:inset 0 0 0 2px rgba(255,255,255,.34)}
.v-inline{display:none;width:100%;height:100%;object-fit:cover}
.v-open{position:absolute;right:16px;bottom:16px;display:flex;align-items:center;
  padding:0;border:0;border-radius:50%;background:transparent;color:#fff;cursor:pointer;
  transition:transform .18s,filter .18s}
.vwrap:hover .v-open{transform:scale(1.08);filter:brightness(1.06)}
.v-playico{width:58px;height:58px;border-radius:50%;background:rgba(255,255,255,.94);
  flex:0 0 58px;display:flex;align-items:center;justify-content:center;
  box-shadow:0 6px 20px rgba(0,0,0,.38)}
.v-playico:after{content:"";width:0;height:0;border-left:18px solid #e2562a;
  border-top:12px solid transparent;border-bottom:12px solid transparent;margin-left:6px}
.v-playtxt{display:none}
html:not(.js) .v-open{display:none}
html:not(.js) .v-inline{display:block}
#vmask{position:fixed;inset:0;z-index:90;display:none;align-items:center;justify-content:center;
  background:rgba(14,8,5,.84);backdrop-filter:blur(4px)}
#vmask.on{display:flex}
.vmodal{position:relative;background:#000;border-radius:14px;overflow:hidden;
  box-shadow:0 30px 90px rgba(0,0,0,.62);will-change:transform,opacity;
  display:flex;align-items:center;justify-content:center}
.vmodal.land{width:min(92vw,1120px);aspect-ratio:16/9}
.vmodal.portrait{height:min(86vh,900px);aspect-ratio:9/16}
.vmodal.square{height:min(86vh,820px);aspect-ratio:1/1}
#vmask.enter .vmodal{animation:vpopIn .56s cubic-bezier(.18,.9,.3,1.24) both}
#vmask.exit .vmodal{animation:vpopOut .38s ease-in both}
@keyframes vpopIn{0%{transform:scale(.55) translateY(56px);opacity:0}
  58%{transform:scale(1.035) translateY(-5px);opacity:1}100%{transform:none;opacity:1}}
@keyframes vpopOut{0%{transform:none;opacity:1}45%{transform:scale(1.04)}
  100%{transform:scale(.6) translateY(46px);opacity:0}}
#vmovie{width:100%;height:100%;background:#000;display:block}
.vbar{position:absolute;top:10px;right:10px;display:flex;gap:8px;z-index:3}
.vbar button{width:38px;height:38px;border-radius:50%;border:0;cursor:pointer;
  background:rgba(30,18,14,.62);color:#fff;font:600 17px/1 system-ui;backdrop-filter:blur(4px)}
.vbar button:hover{background:rgba(226,86,42,.9)}
#vload{position:absolute;inset:0;display:none;align-items:center;justify-content:center;
  flex-direction:column;gap:14px;color:#fff;font:600 14px/1.4 "Microsoft YaHei",sans-serif;z-index:2}
#vload.on{display:flex}
.spin{width:36px;height:36px;border-radius:50%;border:3px solid rgba(255,255,255,.26);
  border-top-color:#fff;animation:sp .9s linear infinite}
@keyframes sp{to{transform:rotate(360deg)}}
#vfull:fullscreen,.vmodal:fullscreen{width:100vw;height:100vh;border-radius:0}
.vmodal:fullscreen #vmovie{object-fit:contain;width:100%;height:100%}
@media(prefers-reduced-motion:reduce){
  html.js .slide.active .sh,html.js .sh.step.shown{animation-duration:.01ms!important}
  #vmask.enter .vmodal,#vmask.exit .vmodal{animation-duration:.01ms}
}
html.safe:not(.ready) .sh{opacity:1!important;visibility:visible!important;animation:none!important}
/* ---------------- 翻翻乐：可交互记忆翻牌 ---------------- */
.fgame{position:absolute;inset:0;z-index:3;pointer-events:none}
.fgtimer{position:absolute;left:960px;top:96px;width:168px;height:56px;border-radius:28px;
  background:linear-gradient(180deg,#fff,#FFF3EA);color:#D2480E;font-weight:700;
  box-shadow:0 5px 14px rgba(160,90,50,.16),inset 0 0 0 2px #F7C6A6;
  display:flex;align-items:center;justify-content:center;gap:7px}
.fgtimer svg{width:38px;height:38px;transform:rotate(-90deg)}
.fgr-bg{fill:none;stroke:#F6D8C4;stroke-width:5}
.fgr{fill:none;stroke:#E8663B;stroke-width:5;stroke-linecap:round;
  stroke-dasharray:113.1;stroke-dashoffset:0;
  transition:stroke-dashoffset .45s linear,stroke .3s}
.fgnum{font-size:27px;line-height:1;min-width:1.5em;text-align:right;
  font-variant-numeric:tabular-nums}
.fgtimer i{font-style:normal;font-size:15px;opacity:.72;margin-left:-3px}
.fgame.warn .fgtimer{animation:fgPulse .5s ease-in-out infinite alternate}
.fgame.warn .fgr{stroke:#E03131}
.fgame.warn .fgnum{color:#E03131}
@keyframes fgPulse{from{transform:scale(1)}to{transform:scale(1.06)}}
.fgreset{position:absolute;left:1136px;top:102px;width:44px;height:44px;border-radius:50%;
  border:2px solid #F0A87E;background:#fff;color:#C2501F;cursor:pointer;pointer-events:auto;
  font:700 21px/1 system-ui;padding:0;
  box-shadow:0 3px 8px rgba(160,90,50,.14);
  transition:transform .18s,box-shadow .15s,background .15s}
.fgreset:hover{transform:rotate(-45deg);background:#FFF6EE;box-shadow:0 6px 14px rgba(160,90,50,.22)}
.fgreset:active{transform:scale(.92)}
.fgcard{position:absolute;perspective:1000px;cursor:default;pointer-events:auto;
  animation:fgIn .52s cubic-bezier(.2,1.1,.3,1.1) backwards;
  animation-delay:calc(var(--i) * 65ms)}
@keyframes fgIn{from{opacity:0;transform:translateY(14px) scale(.94)}to{opacity:1;transform:none}}
.fgame.over .fgcard{cursor:pointer}
.fgame.over .fgcard:hover{transform:translateY(-4px)}
.fgame.over .fgcard:active{transform:translateY(-1px) scale(.985)}
.fgin{position:relative;width:100%;height:100%;transform-style:preserve-3d;
  transition:transform .62s cubic-bezier(.45,.05,.25,1);will-change:transform}
.fgcard.flip .fgin{transform:rotateY(180deg)}
.fgface{position:absolute;inset:0;border-radius:24px;overflow:hidden;
  backface-visibility:hidden;-webkit-backface-visibility:hidden;
  box-shadow:0 9px 18px rgba(31,58,110,.26),inset 0 1px 0 rgba(255,255,255,.55)}
.fgfront{background:linear-gradient(160deg,#6C9BE8 0%,#4A79C8 46%,#3961AE 100%);
  display:flex;align-items:center;justify-content:center}
.fgfront::before{content:"";position:absolute;inset:0;
  background:radial-gradient(120% 62% at 18% -4%,rgba(255,255,255,.38),transparent 62%),
    radial-gradient(90% 50% at 100% 100%,rgba(16,40,96,.22),transparent 70%);
  pointer-events:none}
.fgfront img{width:116px;height:116px;object-fit:contain;margin-top:-24px;
  filter:drop-shadow(0 5px 6px rgba(20,40,90,.28));pointer-events:none}
.fgfront span{position:absolute;left:0;right:0;bottom:14px;text-align:center;color:#fff;
  font-weight:700;font-size:20px;letter-spacing:.5px;text-shadow:0 1px 2px rgba(20,40,90,.5)}
.fgback{transform:rotateY(180deg);display:flex;align-items:center;justify-content:center;
  background:
    radial-gradient(circle at 50% 46%,rgba(255,255,255,.16),transparent 56%),
    repeating-linear-gradient(45deg,rgba(255,255,255,.06) 0 6px,transparent 6px 12px),
    linear-gradient(160deg,#4E7CCE 0%,#2F5597 68%,#274480 100%);
  box-shadow:0 9px 20px rgba(31,58,110,.32),inset 0 0 0 3px rgba(255,255,255,.55)}
.fgback b{color:#fff;font-size:80px;line-height:1;font-weight:800;
  text-shadow:0 4px 0 rgba(18,40,92,.45),0 8px 14px rgba(10,25,60,.35)}
@media(prefers-reduced-motion:reduce){
  .fgcard{animation:none}
  .fgin{transition-duration:.01ms}
}
"""

JS = r"""
var slides=[].slice.call(document.querySelectorAll('.slide'));
var steps=window.__steps||{};
var cur=0, step=1, vlock=0, vcache={}, vurl=null, vtimer=null;
var hint=document.getElementById('hint');

function fit(){
  var s=Math.min(innerWidth/1280,innerHeight/720);
  for(var i=0;i<slides.length;i++) slides[i].style.transform='scale('+s+')';
}
addEventListener('resize',fit);

function total(){return steps[cur+1]||1}

function paint(){
  var sl=slides[cur];
  sl.querySelectorAll('.sh.step').forEach(function(el){
    var k=+el.getAttribute('data-step')||1;
    el.classList.toggle('shown',k<=step);
  });
  var ds=dots.children;
  for(var i=0;i<ds.length;i++) ds[i].className='dot'+(i===cur?' on':'');
  document.getElementById('count').textContent=(cur+1)+' / '+slides.length;
  var t=total();
  if(gameHint(cur+1)) return;
  if(step<t){hint.innerHTML='<span class="k">点击</span>展开 '+step+'/'+t;hint.classList.add('on')}
  else if(cur<slides.length-1){hint.innerHTML='<span class="k">点击</span>下一页';hint.classList.add('on')}
  else hint.classList.remove('on');
}

function go(n){
  n=Math.max(1,Math.min(slides.length,n));
  if(n===cur+1) return;
  var back=n<cur+1;
  var old=slides[cur];
  old.querySelectorAll('video').forEach(function(v){v.pause()});
  if(games[cur+1]) games[cur+1].stop();
  old.classList.remove('active');
  cur=n-1;
  step=back?total():1;
  slides[cur].classList.add('active');
  if(games[n]) games[n].start();
  if(magOn) magOff();
  paint();
  if(location.hash!=='#page/'+n) history.replaceState(null,'','#page/'+n);
}

function next(){
  if(Date.now()<vlock) return;
  if(step<total()){step++;paint();return}
  if(cur<slides.length-1) go(cur+2);
}
function prev(){
  if(step>1){step=1;paint();return}
  if(cur>0) go(cur);
}

document.getElementById('stage').addEventListener('click',function(e){
  if(e.target.closest('.vwrap')||e.target.closest('a')||e.target.closest('.fgame')) return;
  next();
});
document.addEventListener('keydown',function(e){
  if(e.key==='ArrowRight'||e.key===' '||e.key==='PageDown'){e.preventDefault();next()}
  else if(e.key==='ArrowLeft'||e.key==='PageUp'){e.preventDefault();prev()}
  else if(e.key==='Home'){go(1)}
  else if(e.key==='End'){go(slides.length)}
  else if(e.key.toLowerCase()==='f'){document.getElementById('full').click()}
  else if(e.key.toLowerCase()==='m'){magSet(!magOn)}
  else if(e.key==='Escape'){closeVideo()}
});
/* ---------------- 放大镜：点按钮开启，光标处的字放大，同一行两侧渐次变小 ---------------- */
var magOn=false, magBtn=document.getElementById('mag'),
    magTb=null, magRaf=0, magX=0, magY=0, MAG_AMP=0.34, MAG_SIG=86, MAG_EXTRA=0.14, MAG_PUSH=5;
function magRestore(){
  if(magTb){
    if(magTb._magHTML!=null){ magTb.innerHTML=magTb._magHTML; magTb._magHTML=null; }
    magTb=null;
  }
}
function magSplit(tb){
  if(tb._magHTML!=null) return;
  tb._magHTML=tb.innerHTML;
  var w=document.createTreeWalker(tb, NodeFilter.SHOW_TEXT, null), ns=[], n;
  while(n=w.nextNode()) ns.push(n);
  ns.forEach(function(t){
    var p=t.parentNode;
    if(!p||p.closest('.bu')||p.closest('.mgc')) return;
    var v=t.nodeValue;
    if(!v||!v.trim()) return;
    var f=document.createDocumentFragment(), ws='';
    for(var i=0;i<v.length;i++){
      var ch=v.charAt(i);
      if(/\s/.test(ch)){ ws+=ch; continue; }
      if(ws){ f.appendChild(document.createTextNode(ws)); ws=''; }
      var sp=document.createElement('span'); sp.className='mgc'; sp.textContent=ch; f.appendChild(sp);
    }
    if(ws) f.appendChild(document.createTextNode(ws));
    p.replaceChild(f,t);
  });
}
function magErf(x){
  var sgn=x<0?-1:1; x=Math.abs(x);
  var t=1/(1+0.3275911*x);
  var y=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-x*x);
  return sgn*y;
}
function magApply(){
  magRaf=0;
  if(!magOn||!magTb) return;
  var tb=magTb, sl=slides[cur], s=sl.getBoundingClientRect().width/1280||1;
  var tr=tb.getBoundingClientRect();
  var mx=(magX-tr.left)/s, my=(magY-tr.top)/s;
  var cs=tb.querySelectorAll('.mgc'), n=cs.length;
  if(!n) return;
  var m=[], i, c, k, it, j, r;
  /* 只读：布局坐标（transform 不影响 offset*，不会随动画漂移） */
  for(i=0;i<n;i++){
    c=cs[i];
    var w=c.offsetWidth, h=c.offsetHeight;
    m.push({c:c, x:c.offsetLeft+w/2, y:c.offsetTop+h/2, w:w, h:h, k:1, tx:0, ty:0});
  }
  /* 按行分组（中心 y 相近者同一行） */
  var rows=[];
  for(i=0;i<n;i++){
    it=m[i]; r=null;
    for(j=0;j<rows.length;j++){ if(Math.abs(rows[j].y-it.y)<it.h*0.55){ r=rows[j]; break; } }
    if(!r){ r={y:it.y, h:it.h, items:[]}; rows.push(r); }
    r.items.push(it);
  }
  for(var ri=0;ri<rows.length;ri++){
    r=rows[ri];
    var its=r.items, maxk=1, dy=r.y-my, sy=Math.max(r.h*0.9,26);
    var ay=Math.exp(-(dy*dy)/(2*sy*sy));
    for(i=0;i<its.length;i++){
      var dx=its[i].x-mx;
      var ax=Math.exp(-(dx*dx)/(2*MAG_SIG*MAG_SIG));
      its[i].k=1+MAG_AMP*ax*ay;
      if(its[i].k>maxk) maxk=its[i].k;
    }
    if(maxk<1.006) continue;
    /* 整行上下推开，避免压到相邻行 */
    var ty=(dy<0?-1:1)*MAG_PUSH*ay*magErf(Math.abs(dy)/(sy*1.41421356));
    for(i=0;i<its.length;i++) its[i].ty=ty;
    /* 锚点：光标落在某字内则该字中心不动；否则以光标 x 为界 */
    var anchor=-1, p=0;
    for(i=0;i<its.length;i++){
      if(mx>=its[i].x-its[i].w/2 && mx<=its[i].x+its[i].w/2){ anchor=i; break; }
      if(its[i].x<mx) p=i+1;
    }
    var prev=null, nc;
    /* 右侧：从左往右逐字累积，字宽按 k 放大，字距按 k 放宽 —— 相邻框恒不重叠 */
    var startR=(anchor>=0)?anchor+1:p;
    if(anchor>=0){
      prev=its[anchor];
      prev._nl=prev.x-prev.w*prev.k/2; prev._nr=prev.x+prev.w*prev.k/2;
      prev.tx=0;
    }
    for(i=startR;i<its.length;i++){
      it=its[i];
      if(prev===null){
        var d=Math.max(0,(it.x-it.w/2)-mx);
        nc=mx+d*it.k+it.w*it.k/2;
      }else{
        var gap=Math.max(0,(it.x-it.w/2)-(prev.x+prev.w/2));
        var ng=gap*(it.k+prev.k)/2 + MAG_EXTRA*prev.w*((it.k+prev.k)/2-1);
        nc=prev._nr+ng+it.w*it.k/2;
      }
      it._nl=nc-it.w*it.k/2; it._nr=nc+it.w*it.k/2; it.tx=nc-it.x;
      prev=it;
    }
    /* 左侧：从右往左逐字累积 */
    prev=null;
    var startL=(anchor>=0)?anchor-1:p-1;
    if(anchor>=0){ prev=its[anchor]; }
    for(i=startL;i>=0;i--){
      it=its[i];
      if(prev===null){
        var d2=Math.max(0,mx-(it.x+it.w/2));
        nc=mx-d2*it.k-it.w*it.k/2;
      }else{
        var gap2=Math.max(0,(prev.x-prev.w/2)-(it.x+it.w/2));
        var ng2=gap2*(it.k+prev.k)/2 + MAG_EXTRA*prev.w*((it.k+prev.k)/2-1);
        nc=prev._nl-ng2-it.w*it.k/2;
      }
      it._nl=nc-it.w*it.k/2; it._nr=nc+it.w*it.k/2; it.tx=nc-it.x;
      prev=it;
    }
  }
  /* 写：只写 transform */
  for(i=0;i<n;i++){
    c=m[i].c;
    if(m[i].k<1.004 && Math.abs(m[i].ty)<0.05){ if(c.style.transform) c.style.transform=''; continue; }
    c.style.transform='translate('+m[i].tx.toFixed(2)+'px,'+m[i].ty.toFixed(2)+'px) scale('+m[i].k.toFixed(3)+')';
  }
}
function magOff(){ magRestore(); }
function magSet(on){
  magOn=on; magBtn.classList.toggle('on',on);
  document.body.classList.toggle('magon',on);
  if(!on) magRestore();
}
document.addEventListener('mousemove',function(e){
  if(!magOn) return;
  magX=e.clientX; magY=e.clientY;
  var el=document.elementFromPoint(e.clientX,e.clientY);
  var tb=el&&el.closest?el.closest('.tb'):null;
  if(!tb||!tb.closest('.slide.active')||!(tb.textContent||'').trim()){ magRestore(); return; }
  if(tb!==magTb){ magRestore(); magTb=tb; magSplit(tb); }
  if(!magRaf) magRaf=requestAnimationFrame(magApply);
});
document.addEventListener('mouseleave',magRestore);
magBtn.onclick=function(e){ e.stopPropagation(); magSet(!magOn); };

document.getElementById('prev').onclick=function(e){e.stopPropagation();prev()};
document.getElementById('next').onclick=function(e){e.stopPropagation();next()};
document.getElementById('full').onclick=function(e){
  e.stopPropagation();
  if(document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen();
};

var dots=document.getElementById('dots');
for(var i=0;i<slides.length;i++){var d=document.createElement('i');d.className='dot';dots.appendChild(d)}

var vmask=document.getElementById('vmask'), vmovie=document.getElementById('vmovie'),
    vload=document.getElementById('vload'), vmsg=document.getElementById('vmsg'),
    vmodal=document.querySelector('.vmodal');

function play(){ try{vmovie.currentTime=0}catch(e){} var p=vmovie.play(); if(p&&p.catch) p.catch(function(){}) }

function loadVideo(src){
  vload.classList.add('on'); vmsg.textContent='正在打开视频…';
  if(vcache[src]){ vmovie.src=vcache[src]; vload.classList.remove('on'); play(); return }
  fetch(src).then(function(r){
    if(!r.ok) throw new Error('http '+r.status);
    var len=+r.headers.get('Content-Length')||0, got=0;
    if(!r.body||!r.body.getReader) return r.blob();
    var reader=r.body.getReader(), chunks=[];
    return new Promise(function(res,rej){
      (function pump(){
        reader.read().then(function(d){
          if(d.done){res(new Blob(chunks,{type:'video/mp4'}));return}
          chunks.push(d.value); got+=d.value.length;
          if(len) vmsg.textContent='正在打开视频… '+Math.round(got*100/len)+'%';
          pump();
        }).catch(rej);
      })();
    });
  }).then(function(blob){
    if(vurl){try{URL.revokeObjectURL(vurl)}catch(e){}}
    vurl=URL.createObjectURL(blob); vcache[src]=vurl;
    vmovie.src=vurl; vload.classList.remove('on'); play();
  }).catch(function(){
    vmovie.src=src; vload.classList.remove('on'); play();
  });
}

function openVideo(w){
  vlock=Date.now()+420;
  vmovie.poster=w.dataset.poster||'';
  vmodal.className='vmodal '+(w.dataset.fit||(w.dataset.portrait==='1'?'portrait':'land'));
  if(magOn) magOff();
  vmask.className='on enter';
  loadVideo(w.dataset.src);
}
function closeVideo(){
  if(!vmask.classList.contains('on')) return;
  vmask.className='on exit';
  try{vmovie.pause()}catch(e){}
  clearTimeout(vtimer);
  vtimer=setTimeout(function(){vmask.className='';vmovie.removeAttribute('src');vmovie.load()},400);
}
document.querySelectorAll('.vwrap').forEach(function(w){
  w.addEventListener('click',function(e){e.stopPropagation();openVideo(w)});
});
document.getElementById('vclose').onclick=function(e){e.stopPropagation();closeVideo()};
document.getElementById('vfull').onclick=function(e){
  e.stopPropagation();
  if(document.fullscreenElement) document.exitFullscreen();
  else if(vmodal.requestFullscreen) vmodal.requestFullscreen();
};
vmovie.addEventListener('dblclick',function(){
  if(document.fullscreenElement) document.exitFullscreen();
  else if(vmodal.requestFullscreen) vmodal.requestFullscreen();
});
vmask.addEventListener('click',function(e){if(e.target===vmask)closeVideo()});

/* ---------------- 翻翻乐：30s 记忆 → 全部翻面 → 点一张翻一张 ---------------- */
var games={};
document.querySelectorAll('.fgame').forEach(function(g){
  var cards=[].slice.call(g.querySelectorAll('.fgcard'));
  var num=g.querySelector('.fgnum'), ring=g.querySelector('.fgr');
  var sec=+g.dataset.sec||30;
  var st={left:sec, timer:null, over:false};
  function ringSet(frac){ if(ring) ring.style.strokeDashoffset=(113.1*(1-frac)).toFixed(2); }
  function finish(){
    clearInterval(st.timer); st.timer=null; st.over=true;
    g.classList.remove('warn'); g.classList.add('over');
    cards.forEach(function(c,i){ setTimeout(function(){ c.classList.add('flip'); }, i*70); });
    sync();
  }
  function sync(){ if(cur===+g.dataset.page-1) gameHint(+g.dataset.page); }
  function tick(){
    st.left--;
    if(st.left<=0){ st.left=0; num.textContent='0'; ringSet(0); finish(); return; }
    num.textContent=st.left; ringSet(st.left/sec);
    g.classList.toggle('warn', st.left<=10);
    sync();
  }
  function start(){
    clearInterval(st.timer); st.timer=null;
    st.left=sec; st.over=false;
    g.classList.remove('over','warn');
    cards.forEach(function(c){ c.classList.remove('flip') });
    num.textContent=sec; ringSet(1);
    st.timer=setInterval(tick,1000);
  }
  function stop(){ clearInterval(st.timer); st.timer=null; }
  g.querySelector('.fgreset').addEventListener('click',function(e){e.stopPropagation();start()});
  g.addEventListener('click',function(e){
    e.stopPropagation();
    if(!st.over) return;
    var c=e.target.closest('.fgcard'); if(!c) return;
    if(c.classList.contains('flip')) c.classList.remove('flip');
  });
  games[g.dataset.page]={start:start,stop:stop,state:function(){return {left:st.left,over:st.over}}};
});
function gameHint(page){
  var g=games[page]; if(!g) return false;
  var st=g.state();
  if(st.over) hint.innerHTML='<span class="k">点击</span>卡片翻开 · 空白处下一页';
  else hint.innerHTML='<span class="k">记忆</span>剩余 '+st.left+' 秒';
  hint.classList.add('on');
  return true;
}

fit();
var m=/#page\/(\d+)/.exec(location.hash);
slides[(m?Math.max(1,Math.min(slides.length,+m[1])):1)-1].classList.add('active');
cur=(m?Math.max(1,Math.min(slides.length,+m[1])):1)-1;
if(games[cur+1]) games[cur+1].start();
paint();
document.documentElement.classList.add('ready');
window.__deckReady=true;
window.Deck={go:function(n){go(n)},next:next,prev:prev,current:function(){return cur+1},
  stepTotal:total,stepsTaken:function(){return step},
  openVideo:function(){var w=slides[cur].querySelector('.vwrap');if(w)openVideo(w)}};
"""

PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>__TITLE__</title>
<style>__CSS__</style>
<script>document.documentElement.className+=' js';
setTimeout(function(){document.documentElement.classList.add('safe')},1600);</script>
</head>
<body>
<div id="stage">__SLIDES__</div>
<div id="bar">
  <button id="prev" title="上一页（←）">‹</button>
  <button id="next" title="下一页（→ / 空格）">›</button>
  <button id="mag" title="放大镜（M）"><svg viewBox="0 0 24 24" width="15" height="15" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6.1" fill="none" stroke="currentColor" stroke-width="2.2"/><path d="M15.3 15.3 21 21" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"/></svg></button>
  <button id="full" title="全屏（F）">⛶</button>
  <div id="dots"></div>
  <div id="count">1 / __N__</div>
</div>
<div id="hint"></div>
<div id="vmask" aria-hidden="true"><div class="vmodal land">
  <div class="vbar"><button id="vfull" title="全屏">⛶</button><button id="vclose" title="关闭">×</button></div>
  <video id="vmovie" controls playsinline preload="metadata"></video>
  <div id="vload"><div class="spin"></div><div id="vmsg">正在打开视频…</div></div>
</div></div>
<script>window.__steps=__STEPS__;</script>
<script>__JS__</script>
</body>
</html>
"""


def apply_text_fix():
    for page, fixes in C.TEXT_FIX.items():
        s = DECK["slides"][page - 1]
        for sh in s["shapes"]:
            if sh.get("text") and str(sh.get("id")) in fixes:
                new = fixes[str(sh["id"])]
                paras = sh["text"]["paras"]
                pi = 0
                if isinstance(new, dict):
                    pi = int(new.get("para", 0))
                    new = new.get("text", "")
                    if pi >= len(paras):
                        continue
                runs = paras[pi]["runs"]
                if runs:
                    runs[0]["t"] = new
                    runs[0]["sz"] = max(runs[0]["sz"], 11)
                    for extra in runs[1:]:
                        extra["t"] = ""


def mark_titles():
    for s in DECK["slides"]:
        best = None
        for sh in s["shapes"]:
            if not sh.get("text"):
                continue
            sz = max((r.get("sz", 18) for p in sh["text"]["paras"] for r in p["runs"]), default=0)
            if sz >= 40 and (best is None or sz > best[0]):
                best = (sz, sh)
        if best:
            best[1]["_title"] = True


def inject_cards():
    """Pages whose PPTX has no poster shape get a synthetic card + caption.

    Runs after mark_titles() so the caption never competes for the title slot.
    """
    for page, cfg in C.EXTRA_CARDS.items():
        s = next((x for x in DECK["slides"] if x["index"] == page), None)
        if s is None:
            print("WARN extra card: page %d not found" % page)
            continue
        vid = str(cfg["id"])
        x, y, w, h = cfg["box"]
        s["shapes"].append({
            "kind": "pic", "id": vid, "name": "视频卡",
            "box": {"x": x, "y": y, "w": w, "h": h, "rot": 0.0,
                    "flipH": False, "flipV": False},
            "image": cfg["poster"],
            "crop": {"l": 0.0, "t": 0.0, "r": 0.0, "b": 0.0},
            "alpha": 1.0, "geom": {"type": "rect", "adj": {}},
            "line": None, "shadow": None, "hidden": False,
            "pxW": int(cfg.get("pxW", 540)), "pxH": int(cfg.get("pxH", 960))})
        C.VIDEOS[page] = {"poster_id": vid, "src": cfg["src"],
                          "portrait": bool(cfg.get("portrait"))}
        cap = cfg.get("caption")
        if not cap:
            continue
        tpl = next((q for q in s["shapes"]
                    if q["kind"] == "sp" and q.get("text")), None)
        if tpl is None:
            print("WARN extra card: no text template on page %d" % page)
            continue
        cs = copy.deepcopy(tpl)
        cs["id"] = vid + "t"
        cs["name"] = "视频卡标题"
        cs["box"] = {"x": x - 20, "y": y + h + 8, "w": w + 40, "h": 30,
                     "rot": 0.0, "flipH": False, "flipV": False}
        cs["shadow"] = None
        for k in ("_title", "_d", "_css"):
            cs.pop(k, None)
        t = cs["text"]
        t["anchor"] = "t"
        t["autofit"] = "none"
        t["wrap"] = True
        t["insets"] = {"l": 0.0, "t": 0.0, "r": 0.0, "b": 0.0}
        p = t["paras"][0]
        p["algn"] = "ctr"
        p["marL"] = 0.0
        p["indent"] = 0.0
        p["bullet"] = None
        p["bfont"] = None
        r = p["runs"][0]
        r.update({"t": cap, "sz": 17.0, "b": False, "color": "#D2480E"})
        p["runs"] = [r]
        s["shapes"].append(cs)


def main():
    prepare_images(DECK["slides"])
    apply_text_fix()
    mark_titles()
    inject_cards()
    parts = []
    for s in DECK["slides"]:
        parts.append(render_slide(s))
    steps = {str(p): len(v) for p, v in C.STEPS.items() if v}
    out = (PAGE.replace("__TITLE__", esc(C.TITLE))
               .replace("__CSS__", CSS)
               .replace("__SLIDES__", "".join(parts))
               .replace("__N__", str(len(DECK["slides"])))
               .replace("__STEPS__", json.dumps(steps))
               .replace("__JS__", JS))
    path = os.path.join(OUT, "index.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(out)
    print("wrote", path, len(out) // 1024, "KB; step pages:", len(steps))


if __name__ == "__main__":
    main()
