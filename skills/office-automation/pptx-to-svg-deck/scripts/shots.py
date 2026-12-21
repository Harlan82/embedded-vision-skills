# -*- coding: utf-8 -*-
"""Headless-browser screenshots of every page + per-page diff against ref/.

For each page a temp copy of index.html is opened with CSS animations killed
and every .sh.step forced visible, so the shot shows the *finished* state of
the page (what the reference renderer shows). The temp file is removed at the
end. Screenshots are 1920x1080 so they line up with slidep's ref renders.
"""
import json, os, shutil, subprocess, sys

sys.path.insert(0, os.getcwd())
import paths

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
]

INJ = ('<style>.sh{animation:none!important}.fgcard{animation:none!important}'
       '.fgin{transition:none!important}.fgr{transition:none!important}</style>'
       '<script>addEventListener("load",function(){'
       'document.querySelectorAll(".sh.step").forEach(function(e){e.classList.add("shown")});'
       '});</script>')


def url_of(path):
    p = path.replace("\\", "/")
    if not p.startswith("/"):
        p = "/" + p
    from urllib.parse import quote
    return "file://" + quote(p, safe="/:")


def main():
    br = next((b for b in BROWSERS if os.path.exists(b)), None)
    if not br:
        print("no Edge/Chrome found; pass browser path manually")
        return 1
    out = paths.OUT
    shot = paths.SHOT
    os.makedirs(shot, exist_ok=True)
    html = open(os.path.join(out, "index.html"), encoding="utf-8").read()
    tmp = os.path.join(out, "_t_all.html")
    open(tmp, "w", encoding="utf-8").write(html.replace("</body>", INJ + "</body>"))
    n = len(json.load(open("deck.json", encoding="utf-8"))["slides"])
    try:
        for i in range(1, n + 1):
            dst = os.path.join(shot, "p%02d.png" % i)
            subprocess.run([br, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                            "--window-size=1920,1080", "--force-device-scale-factor=1",
                            "--virtual-time-budget=2500", "--screenshot=" + dst,
                            "%s#page/%d" % (url_of(tmp), i)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print("shot", i, "ok" if os.path.exists(dst) else "MISSING")
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    import diff
    diff.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
