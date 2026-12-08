"""Third screen-row generator: open drop-down menus and positions along a slider.

usage: python tools/build_screen_rows3.py <n_pages> <out_dir> [seed]

Why: after training on icon-heavy screens the model clicked toolbar icons even when a menu was open on the screen,
and it could not click "the 30% position" of a small zoom slider. Each page here is an application window with a
menu bar, an icon toolbar offering some of the same actions, ONE MENU OPEN (entries with shortcuts, separators,
sometimes a submenu), and small sliders (status-bar zoom, media seek, volume). Rows ask for a menu entry (answer:
the entry in the open menu) or a position along a slider (answer: that point on the track).
The browser reports every box; nothing comes from OSWorld-G or any benchmark. Icons: Bootstrap Icons (MIT).
Output: <out_dir>/screens/*.png and <out_dir>/screen_rows.jsonl.
"""
import json, os, random, sys

from playwright.sync_api import sync_playwright

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_screen_rows2 import ICON_DIR, ICONS, THEMES, FONTS

APPS = ["Writer", "Calc", "Impress", "Draw", "Notes", "Editor", "Viewer", "Studio", "Player", "Sheets", "Mail", "Terminal", "Paint"]
MENU = {  # menu -> (entry, shortcut, phrasing of the action or None)
    "File": [("New", "Ctrl+N", "Create a new file"), ("New Window", "Ctrl+Shift+N", "Open a new window"), ("Open...", "Ctrl+O", "Open an existing file"),
             ("Open Recent", ">", None), ("Save", "Ctrl+S", "Save this file"), ("Save As...", "Ctrl+Shift+S", "Save the file under a new name"),
             ("Save a Copy...", "", None), ("Export as PDF...", "", "Export this document as a PDF"), ("Send by Email...", "", "Send this file by email"),
             ("Print...", "Ctrl+P", "Print the document"), ("Printer Settings...", "", None), ("Properties...", "", "Show the file properties"),
             ("Close", "Ctrl+W", "Close the current document"), ("Exit {app}", "Ctrl+Q", "Exit the {app} application")],
    "Edit": [("Undo", "Ctrl+Z", "Undo the last action"), ("Redo", "Ctrl+Y", "Redo the action"), ("Cut", "Ctrl+X", "Cut the selection"),
             ("Copy", "Ctrl+C", "Copy the selection"), ("Paste", "Ctrl+V", "Paste from the clipboard"), ("Paste Special", ">", None),
             ("Select All", "Ctrl+A", "Select everything"), ("Find...", "Ctrl+F", "Search in this document"),
             ("Find and Replace...", "Ctrl+H", "Open find and replace"), ("Go to Line...", "Ctrl+G", None), ("Preferences", "Ctrl+,", "Open the preferences")],
    "View": [("Normal", "", None), ("Web Layout", "", None), ("Full Screen", "F11", "Switch to full screen"), ("Zoom In", "Ctrl++", "Zoom in"),
             ("Zoom Out", "Ctrl+-", "Zoom out"), ("Zoom", ">", None), ("Sidebar", "Ctrl+F5", "Show the sidebar"), ("Status Bar", "", "Toggle the status bar"),
             ("Rulers", "Ctrl+Shift+R", "Show the rulers"), ("Grid Lines", "", "Show grid lines"), ("Toolbars", ">", None), ("Word Wrap", "Alt+Z", "Turn on word wrap")],
    "Insert": [("Image...", "", "Insert an image"), ("Chart...", "", "Insert a chart"), ("Table...", "Ctrl+F12", "Insert a table"), ("Text Box", "F2", "Add a text box"),
               ("Comment", "Ctrl+Alt+C", "Add a comment"), ("Hyperlink...", "Ctrl+K", "Insert a hyperlink"), ("Special Character...", "", "Insert a special character"),
               ("Page Break", "Ctrl+Enter", "Insert a page break"), ("Column Break", "Ctrl+Shift+Enter", "Insert a column break"), ("Header and Footer", ">", None),
               ("Footnote", "", None), ("Page Number", "", "Insert the page number"), ("Shape", ">", None)],
    "Format": [("Bold", "Ctrl+B", "Make the text bold"), ("Italic", "Ctrl+I", "Make the text italic"), ("Underline", "Ctrl+U", "Underline the text"),
               ("Strikethrough", "Ctrl+Shift+X", None), ("Increase Size", "Ctrl+]", "Make the font bigger"), ("Decrease Size", "Ctrl+[", "Make the font smaller"),
               ("UPPERCASE", "", None), ("lowercase", "", None), ("Toggle Case", "Shift+F3", None), ("Align Left", "Ctrl+L", "Align the text to the left"),
               ("Center", "Ctrl+E", "Align the text to the center"), ("Align Right", "Ctrl+R", "Align the text to the right"),
               ("Bullets and Numbering...", "", "Open the settings for bullet points"), ("Paragraph...", "", "Open the paragraph settings"),
               ("Clear Formatting", "Ctrl+M", "Remove all formatting")],
    "Tools": [("Spelling...", "F7", "Check the spelling"), ("Word Count", "", "Count the words"), ("Language", ">", None), ("Forms", ">", None),
              ("Macros", ">", None), ("Extensions...", "Ctrl+Alt+E", "Manage extensions"), ("Customize...", "", None), ("Options...", "Alt+F12", "Open the options"),
              ("AutoCorrect Options...", "", None), ("Protect Document", "", None)],
    "Terminal": [("New Terminal", "Ctrl+Shift+`", "Open a new terminal"), ("Split Terminal", "Ctrl+Shift+5", None), ("Run Task...", "", "Run a task"),
                 ("Run Build Task...", "Ctrl+Shift+B", "Run the build task"), ("Run Active File", "", None), ("Configure Tasks...", "", None)],
    "Help": [("{app} Help", "F1", "Open the help"), ("User Guides", "", None), ("Keyboard Shortcuts", "Ctrl+K Ctrl+S", "Show the keyboard shortcuts"),
             ("Check for Updates...", "", "Check for updates"), ("Send Feedback...", "", None), ("License Information", "", None), ("About {app}", "", "Show the About window")],
}
SUB = {"Open Recent": ["report.docx", "budget.xlsx", "notes.txt", "Clear List"], "Paste Special": ["Unformatted Text", "Values Only", "As Link"],
       "Zoom": ["50%", "75%", "100%", "150%", "200%", "Fit Width"], "Toolbars": ["Standard", "Formatting", "Drawing", "Find"],
       "Header and Footer": ["Header", "Footer"], "Shape": ["Line", "Rectangle", "Ellipse", "Arrow"], "Language": ["For Selection", "For Paragraph", "For All Text"],
       "Forms": ["Text Field", "Check Box", "Drop-Down", "Design Mode"], "Macros": ["Record Macro", "Run Macro...", "Edit Macros..."]}
TOOL_ICONS = ["file-earmark-plus", "folder2-open", "floppy", "printer", "scissors", "files", "clipboard", "arrow-counterclockwise", "arrow-clockwise",
              "search", "type-bold", "type-italic", "type-underline", "text-left", "text-center", "text-right", "list-ul", "list-ol", "image", "table",
              "bar-chart", "link-45deg", "zoom-in", "zoom-out", "gear", "x-lg", "terminal", "question-circle", "fonts", "highlighter"]
RAIL = ["files", "search", "git", "bug", "grid", "person", "gear", "layers", "brush", "palette", "bookmark", "chat-dots"]
SLIDER_NAMES = ["volume", "brightness", "opacity", "playback", "seek"]
JS = """() => [...document.querySelectorAll('[data-k]')].map(e => { const b = e.getBoundingClientRect();
  return {k: e.dataset.k, l: e.dataset.l, x: b.x, y: b.y, w: b.width, h: b.height}; })"""


def page_html(r):
    bg, fg, panel, line, accent = r.choice(THEMES)
    fs = r.choice([12, 12, 13, 13, 14]); isz = r.choice([14, 16, 16, 18, 20]); font = r.choice(FONTS)
    app = r.choice(APPS)
    menus = r.sample([m for m in MENU if m != "Help"], r.randint(4, 6)) + ["Help"]
    openm = r.choice(menus)
    entries = [(a.format(app=app), b, c.format(app=app) if c else None) for a, b, c in MENU[openm]]
    entries = r.sample(entries, r.randint(min(6, len(entries)), len(entries)))
    entries.sort(key=lambda e: [x[0].format(app=app) for x in MENU[openm]].index(e[0]))
    with_icons = r.random() < 0.4
    subs = [e[0] for e in entries if e[1] == ">"]
    open_sub = r.choice(subs) if subs and r.random() < 0.45 else None
    att = lambda k, l: 'data-k="%s" data-l="%s"' % (k, l.replace('"', "&quot;"))
    bar = ""
    for m in menus:
        style = "padding:3px 9px;position:relative;" + ("background:%s;color:#fff;" % accent if m == openm else "")
        drop = ""
        if m == openm:
            items = ""
            for k, (lab, sc, act) in enumerate(entries):
                if k and r.random() < 0.22:
                    items += '<div style="border-top:1px solid %s;margin:3px 0"></div>' % line
                ic = '<i class="bi bi-%s" style="font-size:%dpx;width:20px"></i>' % (r.choice(TOOL_ICONS), fs) if with_icons and r.random() < 0.6 else ('<span style="width:20px"></span>' if with_icons else "")
                right = '<i class="bi bi-chevron-right" style="font-size:10px"></i>' if sc == ">" else '<span style="opacity:.65">%s</span>' % sc
                hl = "background:%s33;" % accent if (lab == open_sub or (open_sub is None and r.random() < 0.08)) else ""
                sub = ""
                if lab == open_sub:
                    sub = '<div style="position:absolute;left:100%%;top:-4px;background:%s;border:1px solid %s;box-shadow:2px 3px 8px #0005;padding:4px 0;min-width:150px;z-index:9">%s</div>' % (
                        panel, line, "".join('<div %s style="padding:3px 22px;white-space:nowrap">%s</div>' % (att("sub", lab + "|" + s), s) for s in SUB[lab]))
                items += '<div %s data-s="%s" data-a="%s" style="position:relative;display:flex;align-items:center;gap:4px;padding:%dpx 12px;white-space:nowrap;%s">%s<span style="flex:1;margin-right:28px">%s</span>%s%s</div>' % (
                    att("entry", lab), sc if sc != ">" else "", act or "", r.choice([3, 4, 5]), hl, ic, lab, right, sub)
            drop = '<div style="position:absolute;left:0;top:100%%;background:%s;color:%s;border:1px solid %s;box-shadow:2px 3px 8px #0005;padding:4px 0;min-width:%dpx;z-index:8">%s</div>' % (
                panel, fg, line, r.choice([200, 240, 280, 320]), items)
        bar += '<span style="%s">%s%s</span>' % (style, m, drop)
    tools = "".join('<span title="%s" style="display:inline-flex;padding:3px;margin:0 %dpx"><i class="bi bi-%s" style="font-size:%dpx"></i></span>%s' % (
        ICONS[n][0], r.choice([1, 2, 3]), n, isz, ('<span style="border-left:1px solid %s;margin:0 5px;height:%dpx"></span>' % (line, isz) if r.random() < 0.15 else ""))
        for n in r.sample(TOOL_ICONS, r.randint(14, 26)))
    rail = "".join('<div style="padding:8px 0;text-align:center"><i class="bi bi-%s" style="font-size:%dpx"></i></div>' % (n, isz + 4) for n in r.sample(RAIL, r.randint(4, 8)))
    para = " ".join(r.choice(["The quarterly", "report shows", "that revenue", "increased by", "twelve percent", "while costs", "remained flat", "across regions",
                              "and the team", "expects the", "trend to hold", "through spring", "pending review"]) for _ in range(160))

    def slider(name, width, pos, thick=3, knob=9):
        return ('<span %s style="display:inline-block;position:relative;width:%dpx;height:%dpx;vertical-align:middle;margin:0 5px">'
                '<span style="position:absolute;left:0;right:0;top:50%%;height:%dpx;margin-top:-%dpx;background:%s;border-radius:2px"></span>'
                '<span style="position:absolute;left:%d%%;top:50%%;width:%dpx;height:%dpx;margin:-%dpx 0 0 -%dpx;background:%s;border-radius:%s"></span></span>') % (
            att("slider", name), width, knob + 6, thick, thick // 2 + 1, line, pos, knob, knob + 4, (knob + 4) // 2, knob // 2, accent, r.choice(["50%", "2px"]))

    zoomw = r.choice([70, 90, 100, 120, 150])
    status = ('<span style="flex:1">Page %d of %d &nbsp; %d words &nbsp; English (USA)</span>' % (r.randint(1, 9), r.randint(9, 40), r.randint(200, 9000))
              + '<i class="bi bi-dash" style="font-size:%dpx"></i>%s<i class="bi bi-plus" style="font-size:%dpx"></i><span style="margin-left:6px">%d%%</span>' % (
                  fs, slider("zoom", zoomw, r.choice([20, 35, 50, 50, 65, 80])), fs, r.choice([75, 90, 100, 120, 150])))
    extra = ""
    for name in r.sample(SLIDER_NAMES, r.randint(1, 2)):
        if name in ("playback", "seek"):
            extra += '<div style="display:flex;align-items:center;margin:14px 0;gap:6px"><i class="bi bi-play-fill"></i><span>0:%02d</span>%s<span>%d:%02d</span><i class="bi bi-volume-up"></i></div>' % (
                r.randint(0, 59), slider("video progress" if r.random() < 0.5 else "playback", r.choice([300, 420, 560, 700]), r.randint(5, 90), 4, 10), r.randint(2, 9), r.randint(0, 59))
        else:
            extra += '<div style="display:flex;align-items:center;margin:14px 0"><span style="width:90px">%s</span>%s<span>%d</span></div>' % (
                name.capitalize(), slider(name, r.choice([120, 160, 220]), r.randint(5, 95)), r.randint(0, 100))
    side = r.random() < 0.5
    return ('<html><head><link rel="stylesheet" href="file:///%s/bootstrap-icons.min.css"><style>*{box-sizing:border-box}body{margin:0;font:%dpx "%s",sans-serif;background:%s;color:%s;height:100vh;display:flex;flex-direction:column;overflow:hidden;cursor:default}</style></head><body>'
            '<div style="background:%s;padding:5px 10px;display:flex"><span style="flex:1">Untitled 1 - %s</span><i class="bi bi-dash-lg" style="margin:0 9px"></i><i class="bi bi-square" style="margin:0 9px"></i><i class="bi bi-x-lg" style="margin:0 9px"></i></div>'
            '<div style="background:%s;border-bottom:1px solid %s;display:flex;padding:0 %dpx">%s</div>'
            '<div style="background:%s;border-bottom:1px solid %s;padding:4px 6px;display:flex;align-items:center;flex-wrap:wrap">%s</div>'
            '<div style="flex:1;display:flex;min-height:0">%s<div style="flex:1;padding:%dpx %dpx;line-height:1.7;overflow:hidden"><div style="max-width:%dpx;margin:0 auto">%s%s</div></div>%s</div>'
            '<div style="background:%s;border-top:1px solid %s;padding:3px 10px;display:flex;align-items:center">%s</div></body></html>') % (
        ICON_DIR, fs, font, bg, fg, panel, app, panel, line, r.choice([2, 60, 180, 420]) if r.random() < 0.5 else 2, bar, panel, line, tools,
        ('<div style="width:%dpx;background:%s;border-right:1px solid %s">%s</div>' % (isz + 28, panel, line, rail)) if side else "",
        r.randint(20, 60), r.randint(30, 200), r.choice([700, 900, 1200]), para[: r.randint(900, 2600)], extra,
        ('<div style="width:%dpx;background:%s;border-left:1px solid %s;padding:10px">Properties<br><br>Style<br>Character<br>Paragraph</div>' % (r.choice([180, 240]), panel, line)) if r.random() < 0.4 else "",
        panel, line, status), openm, app


FRACS = [(10, ["the 10% position", "one tenth of the way along"]), (20, ["the 20% position"]), (25, ["the 25% position", "the left 1/4", "a quarter of the way along"]),
         (30, ["the 30% position"]), (40, ["the 40% position"]), (50, ["the middle", "the 50% position", "the halfway point"]), (60, ["the 60% position"]),
         (70, ["the 70% position"]), (75, ["the 75% position", "three quarters of the way along", "the right 1/4 mark"]), (80, ["the 80% position"]),
         (90, ["the 90% position"]), (2, ["the left end", "the very beginning", "the minimum"]), (98, ["the right end", "the maximum", "the very end"])]


def main(n_pages, out_dir, seed=20261206):
    r = random.Random(seed)
    os.makedirs(os.path.join(out_dir, "screens"), exist_ok=True)
    rows, kinds = 0, {}
    with sync_playwright() as p, open(os.path.join(out_dir, "screen_rows.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        browser = p.chromium.launch()
        for i in range(n_pages):
            w, h = r.choice([(1920, 1080)] * 7 + [(1280, 720)] * 3)
            page = browser.new_page(viewport={"width": w, "height": h})
            doc, openm, app = page_html(r)
            html = os.path.join(out_dir, "_page.html")
            open(html, "w", encoding="utf-8").write(doc)
            page.goto("file:///" + html.replace(os.sep, "/"))
            page.wait_for_timeout(120)
            els = page.evaluate(JS)
            meta = page.evaluate("() => [...document.querySelectorAll('[data-k=entry]')].map(e => [e.dataset.s, e.dataset.a])")
            name = "m%05d.png" % i
            page.screenshot(path=os.path.join(out_dir, "screens", name))
            page.close()
            out = []
            ent = [e for e in els if e["k"] == "entry"]
            for e, (sc, act) in r.sample(list(zip(ent, meta)), min(5, len(ent))):
                lab = e["l"]; plain = lab.rstrip(".")
                opts = ["Select %s in the %s menu" % (plain, openm), "Click %s in the open menu." % lab, plain, "%s menu option" % plain,
                        'Choose "%s"' % lab, "Click the %s entry of the %s menu." % (plain, openm)]
                if act:
                    opts += [act, act + ".", act + " using the open menu."]
                if sc:
                    opts += ["The menu option with the shortcut %s" % sc, "Click the option that corresponds to %s" % sc]
                # the row of the entry itself, not an open submenu hanging off it
                out.append(("menu entry", r.choice(opts), e["x"] + min(e["w"], 400) / 2, e["y"] + e["h"] / 2))
            for e in r.sample([e for e in els if e["k"] == "sub"], min(2, len([e for e in els if e["k"] == "sub"]))):
                parent, s = e["l"].split("|")
                out.append(("submenu entry", r.choice(["Select %s under %s" % (s, parent), "Click %s in the %s submenu." % (s, parent), "%s > %s" % (parent, s)]),
                            e["x"] + e["w"] / 2, e["y"] + e["h"] / 2))
            for e in [e for e in els if e["k"] == "slider"]:
                for pct, names in r.sample(FRACS, 2):
                    sl = e["l"]
                    ins = r.choice(["Click at %s of the %s slider.", "Click on %s of the %s slider", "Set the %s slider by clicking %s"])
                    ins = ins % ((sl, r.choice(names)) if ins.startswith("Set") else (r.choice(names), sl))
                    if sl == "zoom" and r.random() < 0.3:
                        ins = ins.replace("zoom slider", "zoom slider in the bottom right corner")
                    out.append(("slider position", ins, e["x"] + e["w"] * pct / 100, e["y"] + e["h"] / 2))
            for kind, ins, cx, cy in out:
                if not (0 < cx < w and 0 < cy < h):
                    continue
                f.write(json.dumps({"image": name, "size": [w, h], "kind": kind, "instruction": ins,
                                    "answer": {"x": round(cx / w * 1000), "y": round(cy / h * 1000)}}, ensure_ascii=False) + "\n")
                rows += 1; kinds[kind] = kinds.get(kind, 0) + 1
        browser.close()
    print("pages", n_pages, "rows", rows, kinds)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 20261206)
