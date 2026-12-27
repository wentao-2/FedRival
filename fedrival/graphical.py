"""Draw the vector graphical abstract from the archived measurements.

The class glyphs, neighborhood and network are schematics. The four cell
residuals, ablation effects and benchmark statistics come from the CSV files.
"""
import argparse
import math
from pathlib import Path
from statistics import mean, stdev

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from .summary import read, scores


INK = "#192D40"
SUB = "#43576C"
RULE = "#CAD7E1"
WHITE = "#FFFFFF"
TEAL = "#007968"
ROSE = "#AC3559"
GOLD = "#B84E20"
VIOLET = "#684C93"
W, H = 1120, 465
# Leave optical margins on each side of the 2.5:1 plate.
PAD = (2.5*H - W) / 2


class Plate:
    def __init__(self, path, fonts):
        self.fonts = {"T": "Times-Roman", "B": "Times-Bold", "I": "Times-Italic",
                      "BI": "Times-BoldItalic"}
        if fonts:
            for face, suffix in (("T", ""), ("B", " Bold"), ("I", " Italic"), ("BI", " Bold Italic")):
                file = fonts / ("Times New Roman" + suffix + ".ttf")
                if file.is_file():
                    pdfmetrics.registerFont(TTFont(face, str(file)))
                    self.fonts[face] = face

        self.canvas = Canvas(str(path), pagesize=(W+2*PAD, H), invariant=True,
                             initialFontName=self.fonts["T"])
        c = self.canvas
        c.translate(PAD, 0)
        c.setAuthor("FedRival authors")
        c.setTitle("FedRival — Local evidence fusion under class–domain drift")
        c.setLineJoin(1)
        c.setLineCap(1)

    def text(self, x, y, value, size=20, face="T", color=INK, align="c"):
        c = self.canvas
        c.setFillColor(HexColor(color))
        c.setFont(self.fonts[face], size)
        {"c": c.drawCentredString, "l": c.drawString, "r": c.drawRightString}[align](x, H-y, value)

    def math(self, x, y, parts, size=20, color=INK):
        """Center a formula, with _ and ^ marking small subscripts and superscripts."""
        runs = []
        for s in parts:
            script = s.startswith(("_", "^"))
            shift = {"_": .21, "^": -.41}.get(s[0], 0)
            name = s[1:] if script else s
            height = size*.65 if script else size
            w = pdfmetrics.stringWidth(name, self.fonts["BI"], height)
            runs.append((name, height, shift*size, w))
        x -= sum(r[-1] for r in runs)/2
        for name, height, shift, width in runs:
            self.text(x, y+shift, name, height, "BI", color, "l")
            x += width

    def paint(self, fill, stroke, width):
        if fill:
            self.canvas.setFillColor(HexColor(fill))
        if stroke:
            self.canvas.setStrokeColor(HexColor(stroke))
            self.canvas.setLineWidth(width)
        return dict(fill=int(bool(fill)), stroke=int(bool(stroke)))

    def rect(self, x, y, w, h, color, radius=0, edge=None, width=1):
        self.canvas.roundRect(x, H-y-h, w, h, radius, **self.paint(color, edge, width))

    def oval(self, x, y, rx, ry, fill, edge=None, width=1, angle=0):
        c = self.canvas
        c.saveState()
        c.translate(x, H-y)
        c.rotate(angle)
        c.ellipse(-rx, -ry, rx, ry, **self.paint(fill, edge, width))
        c.restoreState()

    def path(self, pts, fill=None, edge=INK, width=1.6, close=False):
        p = self.canvas.beginPath()
        p.moveTo(pts[0][0], H-pts[0][1])
        for coords in pts[1:]:
            if len(coords) == 2:
                p.lineTo(coords[0], H-coords[1])
            else:
                a, b, d, e, f, g = coords
                p.curveTo(a, H-b, d, H-e, f, H-g)
        if fill or close:
            p.close()
        self.canvas.drawPath(p, **self.paint(fill, edge, width))

    def line(self, x, y, u, v, color=RULE, width=1.2):
        self.path([(x, y), (u, v)], edge=color, width=width)

    def arrow(self, x, y, u, v, color=INK, width=1.8, size=7):
        a = math.atan2(v-y, u-x)
        dx, dy = math.cos(a)*size, math.sin(a)*size
        self.line(x, y, u-dx*.7, v-dy*.7, color, width)
        self.path([(u, v), (u-dx-.49*dy, v-dy+.49*dx),
                   (u-dx+.49*dy, v-dy-.49*dx)], color, color, .6)


def chair(p, x, y, ink_only):
    """Original vector pictogram, with a second line-drawing rendition."""
    c = p.canvas
    c.saveState()
    c.translate(x-36, -y+36)
    edge = INK if ink_only else "#563C30"

    def shape(points, color):
        p.path(points, None if ink_only else color, edge, 2.1 if ink_only else 1.45, True)

    if not ink_only:
        p.oval(37, 62, 27, 4.4, "#E2C9B7")
    shape([(45, 34), (48, 34), (47, 55), (44, 55)], "#8B5237")
    shape([(20, 35), (24, 37), (20, 62), (17, 62)], "#B76D3B")
    shape([(50, 41), (54, 41), (57, 64), (54, 65)], "#9A532B")
    shape([(30, 44), (35, 45), (33, 68), (29, 68)], "#CB8148")
    shape([(17, 9), (20, 8), (24, 37), (20, 38)], "#B66D35")
    shape([(46, 5), (49, 5), (50, 33), (46, 35)], "#95512F")
    shape([(15, 9), (23, 4, 40, 2, 50, 4), (50, 13), (40, 11, 26, 14, 16, 18)], "#E3A05C")
    if not ink_only:
        p.path([(19, 11), (25, 8, 35, 7, 45, 7)], edge="#FFE0A1", width=1.8)
    for i in (27, 34, 41):
        p.path([(i, 15-(i-27)*.17), (i+1, 35-(i-27)*.12)], edge=edge, width=2)
    shape([(16, 39), (17, 43), (32, 50), (57, 44), (57, 39)], "#BB6D3D")
    shape([(16, 37), (17, 35), (46, 31), (57, 38), (57, 41), (32, 46), (17, 40)], "#F5BD75")
    if not ink_only:
        p.line(22, 37, 46, 33.8, "#FFE0A1", 2)
    c.restoreState()


def dog(p, x, y, ink_only):
    c = p.canvas
    c.saveState()
    c.translate(x-36, -y+36)
    edge = INK if ink_only else "#553725"

    def shape(points, color, width=1.6):
        p.path(points, None if ink_only else color, edge, 2 if ink_only else width, True)

    shape([(16, 26), (13, 7, 54, 5, 56, 25), (62, 39, 57, 57, 42, 61),
           (37, 66, 20, 61, 17, 51), (13, 43, 12, 33, 16, 26)], "#DB9556")
    for side in (-1, 1):
        c.saveState()
        c.translate(36, 0)
        c.scale(side, 1)
        c.translate(-36, 0)
        shape([(48, 14), (57, 13, 63, 22, 68, 34), (71, 44, 65, 53, 59, 53),
               (49, 52, 55, 37, 50, 28), (49, 22, 43, 18, 48, 14)], "#954E2C")
        if not ink_only:
            p.path([(52, 18), (61, 24, 62, 36, 63, 42)], edge="#BE7441", width=3)
            p.oval(45, 28, 4.4, 2.4, "#F4C48B", angle=-13)
        p.oval(45, 35, 2.35, 3.4, edge)
        p.oval(45.7, 34, .8, .9, WHITE)
        c.restoreState()
    if not ink_only:
        p.path([(36, 12), (31, 17, 34, 29, 30, 40), (29, 50), (42, 47),
                (39, 32, 43, 18, 36, 12)], "#FFE2B1", None)
    shape([(30, 53), (30, 64, 39, 68, 42, 57), (42, 53)], "#F68D85")
    shape([(26, 42), (18, 47, 19, 57, 28, 57), (32, 57, 34, 55, 36, 53),
           (41, 59, 50, 58, 51, 52), (53, 41, 37, 34, 26, 42)], "#FFE3B8", 1.2)
    p.line(36, 48, 36, 53, edge, 1.7)
    p.path([(30, 43), (31, 40, 41, 40, 42, 43), (42, 48, 36, 51, 36, 51),
            (36, 51, 29, 47, 30, 43)], edge, edge, 1)
    p.line(33, 43, 36, 43, "#F3DECB", 1)
    c.restoreState()


def heading(p, x, y, letter, title, color):
    p.oval(x, y-8, 14, 14, color)
    p.text(x, y-1, letter, 22, "BI", WHITE)
    p.text(x+23, y, title, 25, "B", INK, "l")


def matrix(p):
    heading(p, 31, 91, "a", "Class–domain drift", TEAL)
    data = {(r["domain"], r["category"]): float(r["reference_residual"]) for r in read("pilot")}
    for j, (label, icon) in enumerate((("chair", chair), ("dog", dog))):
        x = 120 + 137*j
        p.text(x+65, 128, label.title(), 22, "B")
        for i, domain in enumerate(("painting", "quickdraw")):
            y = 140 + i*88
            value = data[domain, label] * 100
            color = TEAL if value > 0 else ROSE
            fill = "#E0F4EC" if value > 0 else "#FCE5EB"
            if j == 0:
                p.text(109, y+48, domain.title(), 20, "B", INK, "r")
            p.rect(x, y, 130, 81, fill, 8)
            icon(p, x+(35 if j == 0 else 38), y+40, i == 1)
            p.text(x+(96 if j == 0 else 99), y+48, f"{value:+.1f}".replace("-", "−"), 23, "B", color)
    p.text(21, 337, "Relative separation on DomainNet100", 17.5, "T", SUB, "l")
    p.math(337, 337, ["(100 × H", "_dc", ")"], 17.5, SUB)


def marker(p, x, y, kind, size=7):
    if kind == "class":
        p.oval(x, y, size, size, "#4CC3A7", "#006858", 1.6)
    elif kind == "rival":
        p.path([(x, y-size-1), (x+size, y+size*.8), (x-size, y+size*.8)],
               "#F4A06E", "#B24D27", 1.6)
    else:
        p.path([(x-size, y), (x, y-size), (x+size, y), (x, y+size)],
               "#A688D1", "#614396", 1.7)


def neighborhood(p):
    heading(p, 426, 91, "b", "Local competition", GOLD)
    p.oval(494, 192, 77, 60, "#E0F6EF", angle=-24)
    p.oval(494, 192, 58, 43, "#C3EDE2", angle=-24)
    p.oval(629, 190, 69, 59, "#FEEDDE", angle=25)
    p.oval(629, 190, 52, 44, "#FBDCC8", angle=25)
    ref = (528, 193)
    query = (555, 254)
    for px, py in [(451, 168), (461, 211), (485, 151), (507, 232)]:
        marker(p, px, py, "class")
    for px, py in [(636, 148), (669, 180), (645, 219)]:
        marker(p, px, py, "rival")
    for px, py in [(508, 166), (486, 184), (490, 213)]:
        p.line(*ref, px, py, TEAL, 1.8)
        marker(p, px, py, "class")
    for px, py in [(600, 179), (621, 198), (596, 214)]:
        p.line(*ref, px, py, "#CA764A", 1.8)
        marker(p, px, py, "rival")
    p.line(*ref, *query, VIOLET, 3.2)
    p.oval(*ref, 11, 11, WHITE, TEAL, 2.6)
    marker(p, *ref, "class", 6.3)
    marker(p, *query, "query", 10)
    p.text(536, 176, "r", 22, "BI", INK)
    p.text(573, 262, "q", 22, "BI", VIOLET)
    p.text(477, 128, "Same class", 19, "B", TEAL)
    p.math(539, 128, ["a", "_r"], 21, TEAL)
    p.text(616, 128, "Top rival", 19, "B", GOLD)
    p.math(670, 128, ["b", "_r"], 21, GOLD)
    p.text(476, 295, "Reference margin", 17.5, "T", SUB)
    p.text(628, 295, "Query excess", 17.5, "T", SUB)
    p.line(547, 284, 547, 333, RULE)
    p.math(476, 325, ["m", "_r", " = a", "_r", " − b", "_r"], 21)
    p.math(626, 325, ["e", "_r", "(q) = q", "^T", "v", "_r", " − b", "_r"], 20)


def ribbon(p, x, y, n, colors):
    front, top, side, edge = colors
    w = 71
    p.rect(x, y, w, 16, front, edge=edge, width=1.3)
    p.path([(x, y), (x+7, y-7), (x+w+7, y-7), (x+w, y)], top, edge, 1.2)
    p.path([(x+w, y), (x+w+7, y-7), (x+w+7, y+9), (x+w, y+16)], side, edge, 1.2)
    for k in range(1, n):
        u = x + w*k/n
        p.line(u, y, u, y+16, edge, .8)
        p.line(u, y, u+7, y-7, edge, .8)


def fusion(p):
    heading(p, 730, 91, "c", "Federated decision fusion", VIOLET)
    column = [(158, "Confidence", 6, ("#A9D4F7", "#DFF1FE", "#79B1DC", "#3C6186")),
              (224, "Similarity", 6, ("#A7DEC2", "#DEF4E7", "#68BA99", "#387B66")),
              (290, "Rival cues", 4, ("#FFC49B", "#FFE5D4", "#E79B73", "#9F5433"))]
    for y, title, count, colors in column:
        p.text(783, y-23, title, 19.5, "B", colors[-1])
        ribbon(p, 744, y-5, count, colors)
        p.line(823, y, 846, y, SUB, 1.8)
    p.line(846, 158, 846, 290, SUB, 1.8)
    p.arrow(846, 224, 879, 224, INK, size=8)
    p.text(962, 135, "Shared scoring head", 20, "B", VIOLET)
    front = [(891, y) for y in (171, 197, 224, 251, 277)]
    hidden = [(952, y) for y in (159, 185, 211, 237, 263, 289)]
    for a in front:
        for b in hidden:
            p.line(*a, *b, "#B1A4D0", 1.0)
    for b in hidden:
        p.line(*b, 1010, 224, "#997AC1", 1.4)
    for x, y in front + hidden + [(1010, 224)]:
        p.oval(x, y, 8.7, 8.7, "#E6D9FB" if x == 891 else "#CEB6ED", "#604483", 1.65)
    p.arrow(1021, 224, 1044, 224, INK, size=8)
    for i, length in enumerate((46, 31, 24, 20, 12)):
        p.rect(1050, 194 + i*13, length, 8, TEAL if i == 0 else "#B6C8D8", 1.5)
    p.text(1070, 155, "Reranked", 17, "B")
    p.text(1070, 175, "top 5", 17, "B")
    p.text(957, 337, "705 trainable parameters", 18, "I", SUB)


def footer(p):
    p.rect(-PAD, 358, W+2*PAD, H-358, "#F1F7F7")
    p.line(-PAD+1, 358, W+PAD-1, 358, RULE, 1.2)
    p.text(22, 389, "Rival cues help most at low", 20.5, "B", INK, "l")
    p.text(22, 414, "separation on DomainNet100", 20.5, "B", INK, "l")
    p.text(22, 444, "Top-1 gain (pp) and 95% CI", 18, "T", SUB, "l")
    groups = {r["bin"]: r for r in read("separation") if r["view"] == "signed"}
    zero, scale = 455, 214
    p.text(zero, 376, "0", 15, "T", SUB)
    p.line(zero, 381, zero, 450, "#879EAB", 1.15)
    for i, (label, color) in enumerate((("Low", TEAL), ("Middle", "#416B7B"), ("High", ROSE))):
        row = groups[str(i+1)]
        gain, lo, hi = [float(row[k]) for k in ("gain", "lo", "hi")]
        y = 383 + i*28
        p.text(390, y+6, label, 18, "B", SUB, "r")
        left, right = zero+scale*lo, zero+scale*hi
        p.line(left, y, right, y, color, 2.2)
        for x in (left, right):
            p.line(x, y-4, x, y+4, color, 1.7)
        p.oval(zero+scale*gain, y, 6.2, 6.2, color, WHITE, 1.0)
        p.text(683, y+7, f"{gain:+.2f}".replace("-", "−"), 21, "B", color, "r")
    p.line(704, 375, 704, 448, RULE, 1.5)
    stats = scores()["Overall"]
    vals = stats["FedRival"]
    diff = mean(vals) - mean(stats["pFedMMA"])
    p.text(912, 386, "Mean top-1 across 4 benchmarks and 17 domains", 18, "B")
    p.text(912, 421, f"{mean(vals):.2f} ± {stdev(vals):.2f}%", 31, "B", TEAL)
    p.text(912, 447, f"+{diff:.2f} percentage points over pFedMMA", 18.5, "T", SUB)


def draw(output, fonts=None):
    p = Plate(output, fonts)
    p.rect(-PAD, 0, W+2*PAD, H, WHITE)
    p.text(19, 41, "FedRival", 40, "BI", TEAL, "l")
    p.line(184, 13, 184, 44, RULE, 2.0)
    p.text(207, 40, "Local evidence fusion for federated vision–language models", 32, "B", INK, "l")
    p.line(18, 56, 1102, 56, RULE, 1.5)
    p.line(398, 78, 398, 338, RULE)
    p.line(704, 78, 704, 338, RULE)
    matrix(p)
    neighborhood(p)
    fusion(p)
    footer(p)
    p.canvas.showPage()
    p.canvas.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fonts", type=Path, help="Directory with Times New Roman TTF files")
    args = parser.parse_args()
    draw(args.output, args.fonts)
