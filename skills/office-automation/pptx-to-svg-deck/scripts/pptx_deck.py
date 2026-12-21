# -*- coding: utf-8 -*-
"""PPTX -> deck.json  (geometry, fills, text, images, crops, transparency).

Everything is measured in CSS pixels: 1 px = 9525 EMU, i.e. a 16:9 slide
becomes exactly 1280 x 720. Keeping one coordinate system end-to-end is what
keeps the SVG identical to the slide instead of "roughly similar".
"""
import json, math, os, re, shutil, sys
from lxml import etree
from PIL import Image

NS = {
    'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
    'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
    'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
}
R_EMBED = '{%s}embed' % NS['r']
R_ID = '{%s}id' % NS['r']
PX = 9525.0
EMU_IN = 914400.0

import sys
sys.path.insert(0, os.getcwd())
import paths

SRC = paths.SRC
BUILD = os.getcwd()
OUT_MEDIA = os.path.join(paths.OUT, "assets", "media")
OUT_JSON = os.path.join(BUILD, "deck.json")
os.makedirs(OUT_MEDIA, exist_ok=True)


def px(v, default=0.0):
    if v is None:
        return default
    return round(int(v) / PX, 2)


def qn(tag):
    pre, local = tag.split(':')
    return '{%s}%s' % (NS[pre], local)


# ---------------------------------------------------------------- colour utils
def _lin(c):
    c = c / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _srgb(c):
    c = max(0.0, min(1.0, c))
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def rgb_to_hls(r, g, b):
    mx, mn = max(r, g, b), min(r, g, b)
    l = (mx + mn) / 2
    if mx == mn:
        return 0.0, l, 0.0
    d = mx - mn
    s = d / (2 - mx - mn) if l > 0.5 else d / (mx + mn)
    if mx == r:
        h = ((g - b) / d) % 6
    elif mx == g:
        h = (b - r) / d + 2
    else:
        h = (r - g) / d + 4
    return h / 6.0, l, s


def hls_to_rgb(h, l, s):
    if s == 0:
        return l, l, l
    m2 = l * (1 + s) if l <= 0.5 else l + s - l * s
    m1 = 2 * l - m2

    def hue(h):
        h = h % 1.0
        if h < 1 / 6:
            return m1 + (m2 - m1) * h * 6
        if h < .5:
            return m2
        if h < 2 / 3:
            return m1 + (m2 - m1) * (2 / 3 - h) * 6
        return m1

    return hue(h + 1 / 3), hue(h), hue(h - 1 / 3)


THEME = {}


def theme_rgb(name):
    v = THEME.get(name)
    if v is None:
        v = {'bg1': 'FFFFFF', 'tx1': '000000'}.get(name, '000000')
    return tuple(int(v[i:i + 2], 16) for i in (0, 2, 4))


def apply_mods(rgb, node):
    """Apply lumMod/lumOff/tint/shade/alpha the way PowerPoint does."""
    r, g, b = (c / 255.0 for c in rgb)
    alpha = 1.0
    for ch in node:
        tag = etree.QName(ch).localname
        val = ch.get('val')
        if val is None:
            continue
        v = int(val) / 100000.0
        if tag in ('lumMod', 'lumOff', 'tint', 'shade'):
            h, l, s = rgb_to_hls(r, g, b)
            if tag == 'lumMod':
                l = l * v
            elif tag == 'lumOff':
                l = l + v
            elif tag == 'tint':
                l = l * v + (1 - v)
            elif tag == 'shade':
                l = l * v
            r, g, b = hls_to_rgb(h, max(0.0, min(1.0, l)), s)
        elif tag == 'alpha':
            alpha = v
        elif tag == 'satMod':
            h, l, s = rgb_to_hls(r, g, b)
            r, g, b = hls_to_rgb(h, l, max(0.0, min(1.0, s * v)))
    # values are kept in sRGB space end to end; the earlier _srgb() round-trip
    # brightened every colour by ~10% (D2480E -> EA9142).
    return '#%02X%02X%02X' % tuple(int(round(max(0, min(1, c)) * 255)) for c in (r, g, b)), alpha



TABLE_STYLES = {}


def load_table_styles(z):
    """styleId -> {'firstRow': {...}, 'wholeTbl': {...}, ...}"""
    try:
        root = etree.fromstring(z.read("ppt/tableStyles.xml"))
    except KeyError:
        return
    for st in root.findall("a:tblStyle", NS):
        sid = st.get("styleId")
        if not sid:
            continue
        sec = {}
        for part in st:
            tag = etree.QName(part).localname
            info = {}
            tx = part.find("a:tcTxStyle", NS)
            if tx is not None:
                if tx.get("b") == "on":
                    info["bold"] = True
                c = tx.find("a:schemeClr", NS)
                if c is None:
                    c = tx.find("a:srgbClr", NS)
                if c is not None:
                    col = read_color(c)
                    if col:
                        info["color"] = col[0]
            cs = part.find("a:tcStyle", NS)
            if cs is not None:
                fr = cs.find("a:fillRef", NS)
                if fr is not None and fr.get("idx") not in (None, "0") and len(fr):
                    col = read_color(fr[0])
                    if col:
                        info["fill"] = {"type": "solid", "color": col[0], "alpha": col[1]}
                f = cs.find("a:fill", NS)
                if f is not None:
                    sf = f.find("a:solidFill", NS)
                    if sf is not None and len(sf):
                        col = read_color(sf[0])
                        if col:
                            info["fill"] = {"type": "solid", "color": col[0], "alpha": col[1]}
            if info:
                sec[tag] = info
        TABLE_STYLES[sid] = sec


def style_for_cell(style, ri, ci, nrows, ncols, first_row, first_col, band_row):
    """Merge the style sections that apply to one cell, in PowerPoint order."""
    out = {}
    if "wholeTbl" in style:
        out.update(style["wholeTbl"])
    if first_row and ri == 0 and "firstRow" in style:
        out.update(style["firstRow"])
    if first_row and ri == nrows - 1 and nrows > 1 and "lastRow" in style:
        out.update(style["lastRow"])
    if first_col and ci == 0 and "firstCol" in style:
        out.update(style["firstCol"])
    if band_row and ri > 0:
        key = "band1H" if (ri % 2 == 1) else "band2H"
        if key in style:
            out.update(style[key])
    return out


def read_color(node):
    """node = the colour element itself (srgbClr / schemeClr / prstClr / sysClr)."""
    if node is None:
        return None
    tag = etree.QName(node).localname
    if tag == 'srgbClr':
        rgb = tuple(int(node.get('val')[i:i + 2], 16) for i in (0, 2, 4))
    elif tag == 'schemeClr':
        rgb = theme_rgb(node.get('val'))
    elif tag == 'sysClr':
        rgb = tuple(int(node.get('lastClr', '000000')[i:i + 2], 16) for i in (0, 2, 4))
    elif tag == 'prstClr':
        name = node.get('val')
        rgb = {'black': (0, 0, 0), 'white': (255, 255, 255), 'red': (255, 0, 0),
               'green': (0, 128, 0), 'blue': (0, 0, 255), 'gray': (128, 128, 128),
               'yellow': (255, 255, 0), 'orange': (255, 165, 0)}.get(name, (0, 0, 0))
    else:
        return None
    return apply_mods(rgb, node)


FMT = {'fills': [], 'lines': []}


def _hex_rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def style_fill(st):
    """p:style/a:fillRef points at the theme's *fill style list*, not at a flat
    colour: idx=2 is a light gradient built from phClr. Ignoring the list made
    every styled shape come out as the raw accent colour (callout #ED7D31 where
    PowerPoint shows a pale #F6B59A gradient)."""
    if st is None:
        return None
    ref = st.find('a:fillRef', NS)
    if ref is None or not len(ref):
        return None
    col = read_color(ref[0])
    if col is None:
        return None
    try:
        idx = int(ref.get('idx') or 0)
    except Exception:
        idx = 0
    flat = {'type': 'solid', 'color': col[0], 'alpha': col[1]}
    if idx < 1 or idx > len(FMT['fills']):
        return flat
    tpl = FMT['fills'][idx - 1]
    if etree.QName(tpl).localname != 'gradFill':
        return flat
    rgb = _hex_rgb(col[0])
    stops = []
    for gs in tpl.findall('a:gsLst/a:gs', NS):
        if not len(gs):
            continue
        c = apply_mods(rgb, gs[0])
        stops.append({'pos': float(gs.get('pos')) / 100000.0, 'color': c[0],
                      'alpha': round(col[1] * c[1], 4)})
    if not stops:
        return flat
    stops.sort(key=lambda s: s['pos'])
    lin = tpl.find('a:lin', NS)
    ang = 90.0
    if lin is not None:
        ang = (float(lin.get('ang', '5400000')) / 60000.0 + 90.0) % 360.0
    return {'type': 'grad', 'stops': stops, 'angle': round(ang)}


def read_solid(fill_el):
    """fill_el: a:solidFill|a:gradFill|a:noFill|a:blipFill|None."""
    if fill_el is None:
        return None
    tag = etree.QName(fill_el).localname
    if tag == 'noFill':
        return {'type': 'none'}
    if tag == 'solidFill':
        c = fill_el[0] if len(fill_el) else None
        col = read_color(c)
        if col is None:
            return None
        return {'type': 'solid', 'color': col[0], 'alpha': col[1]}
    if tag == 'gradFill':
        stops = []
        for gs in fill_el.findall('a:gsLst/a:gs', NS):
            c = read_color(gs[0]) if len(gs) else None
            if c:
                stops.append({'pos': float(gs.get('pos')) / 100000.0,
                              'color': c[0], 'alpha': c[1]})
        stops.sort(key=lambda s: s['pos'])
        lin = fill_el.find('a:lin', NS)
        ang = 90.0
        if lin is not None:
            ang = (float(lin.get('ang', '5400000')) / 60000.0 + 90.0) % 360.0
        return {'type': 'grad', 'stops': stops, 'angle': round(ang)}
    return None


# ------------------------------------------------ theme -------------------------------------------------
def load_theme(z):
    root = etree.fromstring(z.read('ppt/theme/theme1.xml'))
    cs = root.find('.//a:clrScheme', NS)
    for child in cs:
        name = etree.QName(child).localname
        c = child.find('a:srgbClr', NS)
        s = child.find('a:sysClr', NS)
        if c is not None:
            THEME[name] = c.get('val')
        elif s is not None:
            THEME[name] = s.get('lastCrr') if s.get('lastCrr') else s.get('lastClr')
    for a, b in (('bg1', 'lt1'), ('tx1', 'dk1'), ('bg2', 'lt2'), ('tx2', 'dk2')):
        if a not in THEME and b in THEME:
            THEME[a] = THEME[b]
    fs = root.find('.//a:fontScheme', NS)
    fonts = {'major': '微软雅黑', 'minor': '微软雅黑'}
    if fs is not None:
        for key in ('major', 'minor'):
            f = fs.find('a:%sFont/a:latin' % key, NS)
            if f is not None and f.get('typeface'):
                fonts[key] = f.get('typeface')
    fmt = root.find('.//a:fmtScheme', NS)
    if fmt is not None:
        FMT['fills'] = [e for e in fmt.findall('a:fillStyleLst/*', NS)]
        FMT['lines'] = [e for e in fmt.findall('a:lnStyleLst/*', NS)]
    return fonts


# ------------------------------------------------ media -------------------------------------------------
class Media:
    def __init__(self, z):
        self.z = z
        load_table_styles(z)
        self.map = {}
        self.counter = 0
        self.themed = {}

    def add(self, target, transparent=None):
        """target like '../media/image1.png'; returns web path."""
        raw = target.replace('../', 'ppt/')
        key = raw if transparent is None else (raw, tuple(sorted(transparent.items())))
        if key in self.map:
            return self.map[key]
        if raw not in self.z.namelist():
            return None
        self.counter += 1
        ext = os.path.splitext(raw)[1].lower() or '.png'
        name = 'm%02d%s' % (self.counter, ext)
        data = self.z.read(raw)
        path = os.path.join(OUT_MEDIA, name)
        if transparent:
            im = Image.open(__import__('io').BytesIO(data)).convert('RGBA')
            im = key_alpha(im, transparent)
            name = 'm%02d.png' % self.counter
            path = os.path.join(OUT_MEDIA, name)
            im.save(path)
        else:
            with open(path, 'wb') as f:
                f.write(data)
        web = 'assets/media/' + name
        self.map[key] = web
        return web


def key_alpha(im, spec):
    """Replace one key colour with transparency (a:clrChange)."""
    hexv = spec['from'].lstrip('#').upper()
    tol = spec.get('tol', 12)
    tr, tg, tb = (int(hexv[i:i + 2], 16) for i in (0, 2, 4))
    px_data = im.load()
    w, h = im.size
    for y in range(h):
        for x in range(w):
            r, g, b, a = px_data[x, y]
            d = max(abs(r - tr), abs(g - tg), abs(b - tb))
            if d <= tol:
                px_data[x, y] = (r, g, b, 0)
            elif d <= tol * 3:
                px_data[x, y] = (r, g, b, int(a * (d - tol) / (tol * 2.0)))
    return im


def rels_for(z, part):
    d, f = part.rsplit('/', 1)
    p = d + '/_rels/' + f + '.rels'
    if p not in z.namelist():
        return {}
    root = etree.fromstring(z.read(p))
    out = {}
    for rel in root:
        out[rel.get('Id')] = rel.get('Target')
    return out


# ------------------------------------------------ text -------------------------------------------------
def inherited_size(body_el, pPr, rPr):
    for src in (rPr, pPr.find('a:defRPr', NS) if pPr is not None else None,
                body_el.find('a:lstStyle/a:defPPr/a:defRPr', NS) if body_el is not None else None):
        if src is not None and src.get('sz'):
            return int(src.get('sz')) / 100.0
    return 18.0


def read_run(run, base_size):
    rPr = run.find('a:rPr', NS)
    sz = base_size
    bold = False
    italic = False
    uline = False
    color = '#222222'
    font = None
    baseline = 0.0
    alpha = 1.0
    if rPr is not None:
        if rPr.get('sz'):
            sz = int(rPr.get('sz')) / 100.0
        bold = rPr.get('b') == '1'
        italic = rPr.get('i') == '1'
        uline = rPr.get('u') not in (None, 'none')
        if rPr.get('baseline'):
            baseline = float(rPr.get('baseline')) / 100000.0
        sf = rPr.find('a:solidFill', NS)
        if sf is not None and len(sf):
            c = read_color(sf[0])
            if c:
                color, alpha = c
        for tag in ('a:latin', 'a:ea'):
            f = rPr.find(tag, NS)
            if f is not None and f.get('typeface'):
                font = f.get('typeface')
                break
    # run-level effects: the deck's titles carry their drop shadow here, not on
    # the shape (spPr has no effectLst), so it was silently dropped.
    shadow = None
    if rPr is not None:
        eff = rPr.find('a:effectLst/a:outerShdw', NS)
        if eff is not None:
            c = read_color(eff[0]) if len(eff) else None
            shadow = {'blur': round(px(eff.get('blurRad', '0')), 2),
                      'dist': round(px(eff.get('dist', '0')), 2),
                      'dir': float(eff.get('dir', '5400000')) / 60000.0,
                      'color': c[0] if c else '#000000',
                      'alpha': c[1] if c else 0.4}
    outline = None
    if rPr is not None:
        ln = rPr.find('a:ln', NS)
        if ln is not None and ln.find('a:noFill', NS) is None:
            sf = ln.find('a:solidFill', NS)
            if sf is not None and len(sf):
                oc = read_color(sf[0])
                if oc:
                    outline = {'w': round(px(ln.get('w', '12700'), 1.0), 2),
                               'color': oc[0], 'alpha': oc[1]}
    txt = ''.join(t.text or '' for t in run.findall('a:t', NS))
    out = {'t': txt, 'sz': sz, 'b': bold, 'i': italic, 'u': uline,
           'color': color, 'alpha': round(alpha, 3), 'font': font,
           'baseline': baseline}
    if shadow:
        out['shadow'] = shadow
    if outline:
        out['outline'] = outline
    return out


def read_text(txBody):
    bodyPr = txBody.find('a:bodyPr', NS)
    anchor = 't'
    ins = {'l': 9.6, 't': 4.8, 'r': 9.6, 'b': 4.8}
    wrap = True
    autofit = None
    if bodyPr is not None:
        anchor = {'t': 't', 'ctr': 'ctr', 'b': 'b', 'just': 'ctr',
                  'dist': 'ctr'}.get(bodyPr.get('anchor'), 't')
        for k, attr in (('l', 'lIns'), ('t', 'tIns'), ('r', 'rIns'), ('b', 'bIns')):
            if bodyPr.get(attr) is not None:
                ins[k] = px(bodyPr.get(attr))
        wrap = bodyPr.get('wrap') != 'none'
        if bodyPr.find('a:spAutoFit', NS) is not None:
            autofit = 'shape'
        elif bodyPr.find('a:normAutofit', NS) is not None:
            autofit = 'norm'
    paras = []
    for p in txBody.findall('a:p', NS):
        pPr = p.find('a:pPr', NS)
        algn = 'l'
        marL = ind = 0.0
        lnspc = 1.0
        spc_bef = spc_aft = 0.0
        bullet = None
        bfont = None
        if pPr is not None:
            algn = pPr.get('algn', 'l')
            if pPr.get('marL'):
                marL = px(pPr.get('marL'))
            if pPr.get('indent'):
                ind = px(pPr.get('indent'))
            ls = pPr.find('a:lnSpc/a:spcPct', NS)
            lp = pPr.find('a:lnSpc/a:spcPts', NS)
            if ls is not None:
                lnspc = int(ls.get('val')) / 100000.0
            elif lp is not None:
                lnspc = ('pts', int(lp.get('val')) / 100.0)
            sb = pPr.find('a:spcBef/a:spcPts', NS)
            sa = pPr.find('a:spcAft/a:spcPts', NS)
            if sb is not None:
                spc_bef = int(sb.get('val')) / 100.0
            if sa is not None:
                spc_aft = int(sa.get('val')) / 100.0
            bfont = None
            bf = pPr.find('a:buFont', NS)
            if bf is not None:
                bfont = bf.get('typeface')
            bc = pPr.find('a:buChar', NS)
            ba = pPr.find('a:buAutoNum', NS)
            if pPr.find('a:buNone', NS) is not None:
                bullet = None
            elif bc is not None:
                bullet = bc.get('char') or '•'
            elif ba is not None:
                bullet = 'num:' + (ba.get('type') or 'arabicPeriod')
        runs = []
        for child in p:
            tag = etree.QName(child).localname
            if tag == 'r':
                runs.append(read_run(child, inherited_size(txBody, pPr, child.find('a:rPr', NS))))
            elif tag == 'br':
                runs.append({'t': '\n', 'br': True, 'sz': inherited_size(txBody, pPr, None),
                             'color': '#222222', 'b': False, 'i': False, 'font': None})
            elif tag == 'fld':
                fs = inherited_size(txBody, pPr, child.find('a:rPr', NS))
                runs.append(read_run(child, fs))
        if not runs:
            # empty paragraph still owns a line
            runs = [{'t': '', 'sz': inherited_size(txBody, pPr, None)}]
        paras.append({'algn': algn, 'marL': marL, 'indent': ind, 'lnSpc': lnspc,
                      'spcBef': round(spc_bef * 4 / 3, 1), 'spcAft': round(spc_aft * 4 / 3, 1),
                      'bullet': bullet, 'bfont': bfont, 'runs': runs})
    return {'paras': paras, 'anchor': anchor, 'insets': ins, 'wrap': wrap, 'autofit': autofit}


# ------------------------------------------------ shapes ------------------------------------------------
def read_xfrm(el):
    if el is None:
        return None
    x = el.find('a:xfrm', NS)
    if x is None:
        x = el.find('p:xfrm', NS)          # graphicFrame uses the p: namespace
    if x is None:
        return None
    off, ext = x.find('a:off', NS), x.find('a:ext', NS)
    if off is None or ext is None:
        return None
    return {'x': px(off.get('x')), 'y': px(off.get('y')),
            'w': px(ext.get('cx')), 'h': px(ext.get('cy')),
            'rot': float(x.get('rot', '0')) / 60000.0,
            'flipH': x.get('flipH') == '1', 'flipV': x.get('flipV') == '1'}


def read_line(spPr):
    ln = spPr.find('a:ln', NS) if spPr is not None else None
    if ln is None:
        return None
    if ln.find('a:noFill', NS) is not None:
        return {'w': 0}
    w = px(ln.get('w', '9525'), 1.0)
    col = None
    sf = ln.find('a:solidFill', NS)
    if sf is not None and len(sf):
        col = read_color(sf[0])
    dash = None
    d = ln.find('a:prstDash', NS)
    if d is not None:
        dash = d.get('val')
    head = ln.find('a:headEnd', NS)
    tail = ln.find('a:tailEnd', NS)
    return {'w': w, 'color': col[0] if col else '#333333',
            'alpha': col[1] if col else 1.0, 'dash': dash,
            'head': head.get('type') if head is not None else None,
            'tail': tail.get('type') if tail is not None else None}


def read_shadow(spPr):
    if spPr is None:
        return None
    eff = spPr.find('a:effectLst/a:outerShdw', NS)
    if eff is None:
        return None
    blur = px(eff.get('blurRad', '0'))
    dist = px(eff.get('dist', '0'))
    ang = float(eff.get('dir', '5400000')) / 60000.0
    import math
    dx = dist * math.cos(math.radians(ang))
    dy = dist * math.sin(math.radians(ang))
    col = read_color(eff[0]) if len(eff) else ('#000000', 0.3)
    return {'dx': round(dx, 1), 'dy': round(dy, 1), 'blur': round(blur, 1),
            'color': col[0], 'alpha': round(col[1] * 0.9, 2)}



def _gd_value(expr, env):
    """Evaluate one DrawingML guide formula (the small subset PowerPoint emits)."""
    toks = (expr or "").split()
    if not toks:
        return 0.0
    op = toks[0]

    def v(tok):
        if tok in env:
            return env[tok]
        try:
            return float(tok)
        except ValueError:
            return 0.0

    a = [v(t) for t in toks[1:]]
    try:
        if op == "val":
            return a[0] if a else 0.0
        if op == "*/":
            return a[0] * a[1] / a[2] if len(a) > 2 and a[2] else 0.0
        if op == "+-":
            return a[0] + a[1] - a[2] if len(a) > 2 else 0.0
        if op == "+/":
            return (a[0] + a[1]) / a[2] if len(a) > 2 and a[2] else 0.0
        if op == "sin":
            return a[0] * math.sin(math.radians(a[1]))
        if op == "cos":
            return a[0] * math.cos(math.radians(a[1]))
        if op == "tan":
            return a[0] * math.tan(math.radians(a[1]))
        if op == "abs":
            return abs(a[0])
        if op == "sqrt":
            return math.sqrt(max(0.0, a[0]))
        if op == "max":
            return max(a) if a else 0.0
        if op == "min":
            return min(a) if a else 0.0
        if op == "mod":
            return a[0] % a[1] if len(a) > 1 and a[1] else 0.0
        if op == "at2":
            return math.degrees(math.atan2(a[1], a[0]))
    except (ZeroDivisionError, ValueError, IndexError):
        return 0.0
    return 0.0


def read_custgeom(spPr, ext):
    """Freeform path -> normalised SVG path data (local coords kept as-is)."""
    if spPr is None:
        return None
    cg = spPr.find("a:custGeom", NS)
    if cg is None:
        return None
    env = {"w": ext[0], "h": ext[1], "ss": min(ext), "ls": max(ext),
           "hc": ext[0] / 2.0, "vc": ext[1] / 2.0,
           "t": 0.0, "l": 0.0, "b": ext[1], "r": ext[0],
           "wd2": ext[0] / 2.0, "hd2": ext[1] / 2.0,
           "wd3": ext[0] / 3.0, "hd3": ext[1] / 3.0,
           "wd4": ext[0] / 4.0, "hd4": ext[1] / 4.0,
           "wd5": ext[0] / 5.0, "hd5": ext[1] / 5.0,
           "wd6": ext[0] / 6.0, "hd6": ext[1] / 6.0,
           "wd8": ext[0] / 8.0, "hd8": ext[1] / 8.0,
           "cd2": 10800000.0, "cd4": 5400000.0, "cd8": 2700000.0}
    # guides may reference earlier guides, so resolve in a couple of passes
    gds = cg.findall("a:gdLst/a:gd", NS)
    for _ in range(3):
        for gd in gds:
            env[gd.get("name")] = _gd_value(gd.get("fmla"), env)

    d_parts = []
    pw = ph = 0.0
    for path in cg.findall("a:pathLst/a:path", NS):
        pw = float(path.get("w") or ext[0]) or ext[0]
        ph = float(path.get("h") or ext[1]) or ext[1]
        penv = dict(env)
        penv.update({"w": pw, "h": ph, "ss": min(pw, ph), "ls": max(pw, ph),
                     "hc": pw / 2.0, "vc": ph / 2.0, "r": pw, "b": ph,
                     "wd2": pw / 2.0, "hd2": ph / 2.0,
                     "wd3": pw / 3.0, "hd3": ph / 3.0,
                     "wd4": pw / 4.0, "hd4": ph / 4.0,
                     "wd5": pw / 5.0, "hd5": ph / 5.0,
                     "wd6": pw / 6.0, "hd6": ph / 6.0,
                     "wd8": pw / 8.0, "hd8": ph / 8.0})

        def coord(tok):
            if tok in penv:
                return penv[tok]
            try:
                return float(tok)
            except (TypeError, ValueError):
                return 0.0

        for cmd in path:
            tag = etree.QName(cmd).localname
            pts = [(coord(p.get("x")), coord(p.get("y")))
                   for p in cmd.findall("a:pt", NS)]
            if tag == "moveTo" and pts:
                d_parts.append("M%.2f %.2f" % pts[0])
            elif tag == "lnTo" and pts:
                d_parts.append("L%.2f %.2f" % pts[0])
            elif tag == "cubicBezTo" and len(pts) >= 3:
                d_parts.append("C%.2f %.2f %.2f %.2f %.2f %.2f"
                               % (pts[0] + pts[1] + pts[2]))
            elif tag == "quadBezTo" and len(pts) >= 2:
                d_parts.append("Q%.2f %.2f %.2f %.2f" % (pts[0] + pts[1]))
            elif tag == "close":
                d_parts.append("Z")
    if not d_parts:
        return None
    return {"type": "custom", "d": " ".join(d_parts), "pw": pw or ext[0],
            "ph": ph or ext[1]}


def geom_info(spPr, ext=None):
    prst = spPr.find('a:prstGeom', NS) if spPr is not None else None
    if prst is None:
        cg = read_custgeom(spPr, ext) if ext else None
        return cg or {'type': 'rect'}
    name = prst.get('prst')
    adj = {}
    for a in prst.findall('a:avLst/a:gd', NS):
        adj[a.get('name')] = a.get('fmla', '').replace('val ', '')
    return {'type': name, 'adj': adj}


def shape_fill(spPr, txbox):
    if spPr is None:
        return {'type': 'none'}
    for tag in ('a:noFill', 'a:solidFill', 'a:gradFill', 'a:blipFill', 'a:pattFill'):
        el = spPr.find(tag, NS)
        if el is not None:
            if tag == 'a:noFill':
                return {'type': 'none'}
            if tag == 'a:solidFill':
                c = read_color(el[0]) if len(el) else None
                return {'type': 'solid', 'color': c[0] if c else '#FFFFFF',
                        'alpha': c[1] if c else 1.0}
            if tag == 'a:gradFill':
                g = read_solid(el)
                return g or {'type': 'none'}
            if tag == 'a:blipFill':
                return {'type': 'none'}
            return {'type': 'none'}
    return {'type': 'none'}


class Parser:
    def __init__(self, path):
        self.z = __import__('zipfile').ZipFile(path)
        self.fonts = load_theme(self.z)
        self.media = Media(self.z)
        self.size = None

    def layout_shapes(self, part):
        """Layout pictures (the pink frame, the card, the logo) sit behind the
        slide. Placeholders are skipped: their prompt text is edit-time only."""
        rels = rels_for(self.z, part)
        target = None
        for rid, t in rels.items():
            if 'slideLayout' in str(t):
                target = t
        if not target:
            return []
        key = os.path.basename(target)
        if key in self._lay:
            return __import__('copy').deepcopy(self._lay[key])
        path = 'ppt/slideLayouts/' + key
        if path not in self.z.namelist():
            return []
        root = etree.fromstring(self.z.read(path))
        self.rels = rels_for(self.z, path)
        self.in_layout = True
        tree = root.find('.//p:spTree', NS)
        out = []
        for el in tree:
            r = self.walk(el, (0, 0, 1, 1))
            if r:
                out.extend(r if isinstance(r, list) else [r])
        self.in_layout = False
        out = [x for x in out if x.get('kind') != 'sp' and x]
        # layout ids collide with slide ids (both start at 1), which broke id
        # lookups such as the video poster -> card mapping. Namespace them.
        for x in out:
            x['id'] = 'L' + str(x.get('id'))
        self._lay[key] = __import__('copy').deepcopy(out)
        return out

    def run(self):
        pres = etree.fromstring(self.z.read('ppt/presentation.xml'))
        sz = pres.find('p:sldSz', NS)
        self.size = {'cx': int(sz.get('cx')), 'cy': int(sz.get('cy'))}
        slides = []
        names = sorted([n for n in self.z.namelist() if re.fullmatch(r'ppt/slides/slide\d+\.xml', n)],
                       key=lambda s: int(re.search(r'(\d+)', os.path.basename(s)).group(1)))
        self._lay = {}
        self.in_layout = False
        for i, name in enumerate(names, 1):
            self.part = name
            self.rels = rels_for(self.z, name)
            root = etree.fromstring(self.z.read(name))
            self.in_layout = False
            try:
                shapes = self.layout_shapes(name)
            except Exception as e:
                print('  layout skip', name, e)
                shapes = []
            self.rels = rels_for(self.z, name)      # layout parsing swapped these
            tree = root.find('.//p:spTree', NS)
            for el in tree:
                s = self.walk(el, (0, 0, 1, 1))
                if s:
                    shapes.extend(s if isinstance(s, list) else [s])
            bg = None
            bgel = root.find('.//p:bg/p:bgPr', NS)
            if bgel is not None:
                bg = shape_fill(bgel, False)
            slides.append({'index': i, 'bg': bg, 'shapes': shapes})
            print('p%02d %3d shapes' % (i, len(shapes)))
        deck = {'size': {'w': px(self.size['cx']), 'h': px(self.size['cy']),
                         'cx': self.size['cx'], 'cy': self.size['cy']},
                'fontScheme': self.fonts, 'slides': slides}
        with open(OUT_JSON, 'w', encoding='utf-8') as f:
            json.dump(deck, f, ensure_ascii=False, separators=(',', ':'))
        print('wrote', OUT_JSON, os.path.getsize(OUT_JSON) // 1024, 'KB')

    def walk(self, el, box):
        tag = etree.QName(el).localname
        if tag == 'sp':
            return self.read_sp(el, box)
        if tag == 'pic':
            return self.read_pic(el, box)
        if tag == 'grpSp':
            return self.read_group(el, box)
        if tag == 'cxnSp':
            return self.read_cxn(el, box)
        if tag == 'graphicFrame':
            return self.read_frame(el, box)
        return None

    def abs_box(self, xf, parent):
        px0, py0, sx, sy = parent
        return {'x': round(px0 + xf['x'] * sx, 2), 'y': round(py0 + xf['y'] * sy, 2),
                'w': round(xf['w'] * sx, 2), 'h': round(xf['h'] * sy, 2),
                'rot': xf['rot'], 'flipH': xf['flipH'], 'flipV': xf['flipV']}

    def read_group(self, el, parent):
        xf = read_xfrm(el.find('p:grpSpPr', NS))
        if xf is None:
            return []
        ch_off = el.find('p:grpSpPr/a:xfrm/a:chOff', NS)
        ch_ext = el.find('p:grpSpPr/a:xfrm/a:chExt', NS)
        gb = self.abs_box(xf, parent)
        if ch_off is not None and ch_ext is not None and int(ch_ext.get('cx')) != 0:
            sx = gb['w'] / px(ch_ext.get('cx'))
            sy = gb['h'] / px(ch_ext.get('cy'))
            ox = gb['x'] - px(ch_off.get('x')) * sx
            oy = gb['y'] - px(ch_off.get('y')) * sy
        else:
            sx, sy, ox, oy = 1, 1, gb['x'], gb['y']
        out = []
        ghid = el.find('p:nvGrpSpPr/p:cNvPr', NS)
        ghidden = ghid is not None and ghid.get('hidden') == '1'
        # a group can carry its own fill; children with <a:grpFill/> inherit it
        gfill = shape_fill(el.find('p:grpSpPr', NS), False)
        for child in el:
            t = etree.QName(child).localname
            if t in ('sp', 'pic', 'grpSp', 'cxnSp', 'graphicFrame'):
                r = self.walk(child, (ox, oy, sx, sy))
                if r:
                    kids = r if isinstance(r, list) else [r]
                    if ghidden:
                        for k in kids:
                            k['hidden'] = True
                    out.extend(kids)
        for k in out:
            if k.pop('_grpfill', False) and gfill and gfill.get('type') != 'none':
                k['fill'] = dict(gfill)
        # children were positioned in child space already
        return out

    def read_sp(self, el, parent):
        nv = el.find('p:nvSpPr/p:cNvPr', NS)
        sid = nv.get('id')
        name = nv.get('name')
        hidden = nv.get('hidden') == '1'
        spPr = el.find('p:spPr', NS)
        if self.in_layout and el.find('p:nvSpPr/p:nvPr/p:ph', NS) is not None:
            return None
        xf = read_xfrm(spPr)
        if xf is None:
            return None
        b = self.abs_box(xf, parent)
        txBody = el.find('p:txBody', NS)
        text = read_text(txBody) if txBody is not None else None
        geom = geom_info(spPr, (b['w'] * 9525, b['h'] * 9525))
        shape = {
            'kind': 'sp', 'id': sid, 'name': name, 'box': b,
            'geom': geom, 'fill': shape_fill(spPr, el.find('p:nvSpPr/p:cNvSpPr', NS) is not None and
                                             el.find('p:nvSpPr/p:cNvSpPr', NS).get('txBox') == '1'),
            'line': read_line(spPr), 'shadow': read_shadow(spPr),
            'hidden': hidden,
        }
        # p:style is the fallback palette ONLY when spPr carries no fill at all.
        # An explicit <a:noFill/> must win: it is what keeps cards transparent.
        explicit = any(spPr.find(t, NS) is not None for t in
                       ('a:noFill', 'a:solidFill', 'a:gradFill', 'a:blipFill',
                        'a:pattFill', 'a:grpFill'))
        if spPr is not None and spPr.find('a:grpFill', NS) is not None:
            shape['_grpfill'] = True
        st = el.find('p:style', NS)
        if shape['fill']['type'] == 'none' and st is not None and not explicit:
            f = style_fill(st)
            if f:
                shape['fill'] = f
            lnref = st.find('a:lnRef', NS)
            if spPr.find('a:ln', NS) is None and lnref is not None \
                    and lnref.get('idx') not in (None, '0') and len(lnref):
                c = read_color(lnref[0])
                if c:
                    try:
                        w = px(FMT['lines'][int(lnref.get('idx')) - 1].get('w', '9525'), 1.0)
                    except Exception:
                        w = 1.0
                    shape['line'] = {'w': w, 'color': c[0], 'alpha': c[1], 'dash': None,
                                     'head': None, 'tail': None}
        if text is not None:
            shape['text'] = text
        return shape

    def read_cxn(self, el, parent):
        nv = el.find('p:nvCxnSpPr/p:cNvPr', NS)
        spPr = el.find('p:spPr', NS)
        xf = read_xfrm(spPr)
        if xf is None:
            return None
        b = self.abs_box(xf, parent)
        line = read_line(spPr)
        if line is None:
            st = el.find('p:style', NS)
            ref = st.find('a:lnRef', NS) if st is not None else None
            col = read_color(ref[0]) if (ref is not None and len(ref)) else None
            line = {'w': 1.0, 'color': col[0] if col else '#333333',
                    'alpha': col[1] if col else 1.0, 'dash': None, 'head': None, 'tail': None}
        return {'kind': 'cxn', 'id': nv.get('id'), 'name': nv.get('name'), 'box': b,
                'line': line, 'geom': geom_info(spPr, (b['w'] * 9525, b['h'] * 9525))}

    def read_pic(self, el, parent):
        nv = el.find('p:nvPicPr/p:cNvPr', NS)
        spPr = el.find('p:spPr', NS)
        xf = read_xfrm(spPr)
        if xf is None:
            return None
        b = self.abs_box(xf, parent)
        blipFill = el.find('p:blipFill', NS)
        blip = blipFill.find('a:blip', NS) if blipFill is not None else None
        if blip is None:
            return None
        rid = blip.get(R_EMBED)
        target = self.rels.get(rid)
        if not target:
            return None
        # transparency (clrChange)
        key = None
        cc = blip.find('a:clrChange', NS)
        if cc is not None:
            try:
                src = read_color(cc.find('a:clrFrom/a:srgbClr', NS))
                if src is None:
                    pass
                from_el = cc.find('a:clrFrom', NS)
                if from_el is not None and len(from_el):
                    c = read_color(from_el[0])
                    if c:
                        key = {'from': c[0], 'tol': 10}
            except Exception:
                key = None
        web = self.media.add(target, key)
        if not web:
            return None
        crop = {'l': 0.0, 't': 0.0, 'r': 0.0, 'b': 0.0}
        srcRect = blipFill.find('a:srcRect', NS)
        if srcRect is not None:
            for k in 'ltrb':
                if srcRect.get(k):
                    crop[k] = float(srcRect.get(k)) / 100000.0
        alpha = 1.0
        amf = blip.find('a:alphaModFix', NS)
        if amf is not None and amf.get('amt'):
            alpha = float(amf.get('amt')) / 100000.0
        video = None
        vf = el.find('.//a:videoFile', NS)
        if vf is not None:
            video = self.rels.get(vf.get(R_ID))
        shape = {'kind': 'pic', 'id': nv.get('id'), 'name': nv.get('name'), 'box': b,
                 'image': web, 'crop': crop, 'alpha': alpha,
                 'geom': geom_info(spPr, (b['w'] * 9525, b['h'] * 9525)), 'line': read_line(spPr),
                 'shadow': read_shadow(spPr),
                 'hidden': nv.get('hidden') == '1'}
        if video:
            shape['video'] = os.path.basename(video)
        local = os.path.join(OUT_MEDIA, os.path.basename(web))
        try:
            im = Image.open(local)
            shape['pxW'], shape['pxH'] = im.size
        except Exception:
            pass
        return shape

    def read_frame(self, el, parent):
        xf = read_xfrm(el)
        if xf is None:
            return None
        b = self.abs_box(xf, parent)
        tbl = el.find('.//a:tbl', NS)
        if tbl is None:
            return None
        cols = [px(g.get('w')) for g in tbl.findall('a:tblGrid/a:gridCol', NS)]
        tblPr = tbl.find('a:tblPr', NS)
        style = {}
        first_row = first_col = band_row = False
        if tblPr is not None:
            sid_el = tblPr.find('a:tableStyleId', NS)
            if sid_el is not None and sid_el.text:
                style = TABLE_STYLES.get(sid_el.text.strip(), {})
            first_row = tblPr.get('firstRow') == '1'
            first_col = tblPr.get('firstCol') == '1'
            band_row = tblPr.get('bandRow') == '1'
        rows, cells = [], []
        for ri, tr in enumerate(tbl.findall('a:tr', NS)):
            rows.append(px(tr.get('h')))
            ci = 0
            for tc in tr.findall('a:tc', NS):
                span = int(tc.get('gridSpan') or 1)
                hspan = int(tc.get('rowSpan') or 1)
                tcPr = tc.find('a:tcPr', NS)
                fill = None
                if tcPr is not None:
                    sf = tcPr.find('a:solidFill', NS)
                    if sf is not None and len(sf):
                        c = read_color(sf[0])
                        if c:
                            fill = {'type': 'solid', 'color': c[0], 'alpha': c[1]}
                borders = {}
                if tcPr is not None:
                    for side, tag in (('l', 'a:lnL'), ('r', 'a:lnR'), ('t', 'a:lnT'), ('b', 'a:lnB')):
                        ln = tcPr.find(tag, NS)
                        if ln is not None:
                            if ln.find('a:noFill', NS) is not None:
                                borders[side] = None
                            else:
                                col = None
                                sf = ln.find('a:solidFill', NS)
                                if sf is not None and len(sf):
                                    col = read_color(sf[0])
                                borders[side] = {'w': px(ln.get('w', '9535'), 1.0),
                                                 'color': col[0] if col else '#000000'}
                txBody = tc.find('a:txBody', NS)
                text = read_text(txBody) if txBody is not None else None
                cells.append({'row': ri, 'col': ci, 'span': span, 'hspan': hspan,
                              'fill': fill, 'borders': borders, 'text': text,
                              'anchor': (tcPr.get('anchor') if tcPr is not None else 'ctr') or 'ctr',
                              'marL': px(tcPr.get('marL')) if tcPr is not None and tcPr.get('marL') else 6.4,
                              'marR': px(tcPr.get('marR')) if tcPr is not None and tcPr.get('marR') else 6.4,
                              'marT': px(tcPr.get('marT')) if tcPr is not None and tcPr.get('marT') else 2.4,
                              'marB': px(tcPr.get('marB')) if tcPr is not None and tcPr.get('marB') else 2.4})
                ci += span
        for cell in cells:
            sec = style_for_cell(style, cell['row'], cell['col'], len(rows), len(cols),
                                 first_row, first_col, band_row)
            if not sec:
                continue
            if cell.get('fill') is None and sec.get('fill'):
                cell['fill'] = dict(sec['fill'])
            tx = cell.get('text')
            if tx:
                for para in tx['paras']:
                    for run in para['runs']:
                        if sec.get('color') and run.get('color') in (None, '#222222'):
                            run['color'] = sec['color']
                        if sec.get('bold'):
                            run['b'] = True
        return {'kind': 'table', 'id': el.find('p:nvGraphicFramePr/p:cNvPr', NS).get('id'),
                'name': el.find('p:nvGraphicFramePr/p:cNvPr', NS).get('name'),
                'box': b, 'cols': cols, 'rows': rows, 'cells': cells}


if __name__ == '__main__':
    os.makedirs(OUT_MEDIA, exist_ok=True)
    Parser(SRC).run()
