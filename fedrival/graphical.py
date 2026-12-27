"""Draw the graphical abstract from the released pilot and ablation summaries."""
import argparse
from pathlib import Path
from statistics import mean, stdev

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from .summary import read, scores


def draw(output, fonts=None):
    if fonts:
        for label, suffix in (("T", ""), ("B", " Bold"), ("I", " Italic")):
            pdfmetrics.registerFont(TTFont(label, str(fonts / ("Times New Roman" + suffix + ".ttf"))))
    face = {"T": "Times-Roman", "B": "Times-Bold", "I": "Times-Italic"}
    w, h = 840, 326
    c = Canvas(str(output), pagesize=(w, h), invariant=True)
    c.setAuthor("FedRival authors")
    c.setTitle("FedRival — Local evidence fusion for federated vision–language models")
    ink, sub, pale = "#152E3B", "#395667", "#C9D9DC"
    teal, warm, blue = "#006E68", "#B34E22", "#305B98"

    def text(x, y, label, size=16, style="T", color=ink, align="c", maxwidth=None):
        font = style if fonts else face[style]
        width = pdfmetrics.stringWidth(label, font, size)
        if maxwidth and width > maxwidth:
            raise ValueError((label, width, maxwidth))
        c.setFont(font, size)
        c.setFillColor(HexColor(color))
        {"c": c.drawCentredString, "l": c.drawString, "r": c.drawRightString}[align](x, h-y, label)

    def line(x, y, x2, y2, color=pale, size=1):
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(size)
        c.line(x, h-y, x2, h-y2)

    def box(x, y, width, height, color, radius=0):
        c.setFillColor(HexColor(color))
        c.roundRect(x, h-y-height, width, height, radius, fill=1, stroke=0)

    def marker(x, y, color, square=False):
        c.setFillColor(HexColor(color))
        if square:
            c.rect(x-4.8, h-y-4.8, 9.6, 9.6, fill=1, stroke=0)
        else:
            c.circle(x, h-y, 5.6, fill=1, stroke=0)

    def down(x, y, y2):
        line(x, y, x, y2-3, sub, 1.8)
        p = c.beginPath()
        p.moveTo(x-5, h-y2+7)
        p.lineTo(x, h-y2)
        p.lineTo(x+5, h-y2+7)
        p.close()
        c.setFillColor(HexColor(sub))
        c.drawPath(p, stroke=0, fill=1)

    box(0, 0, w, h, "#FFFFFF")
    text(17, 33, "FedRival", 30, "B", teal, "l")
    line(147, 12, 147, 37, pale, 1.5)
    text(165, 32, "Local evidence fusion for federated vision–language models", 24, "B", ink, "l")
    line(17, 48, 823, 48, ink, 1.1)
    line(268, 64, 268, 270)
    line(555, 64, 555, 270)
    text(132, 77, "Class–domain drift", 20, "B")
    text(411, 77, "Local evidence fusion", 20, "B")
    text(699, 77, "Where rival evidence helps", 20, "B")
    text(132, 99, "Separation relative to expectation", 15, "T", sub)
    data = {(r["domain"], r["category"]): float(r["reference_residual"]) for r in read("pilot")}
    x1, x2 = 75, 204
    yscale = lambda v: 155 - 630 * v
    for x in (x1, x2):
        line(x, 116, x, 228)
    line(38, 155, 235, 155, "#91A7AD", 1.25)
    text(31, 160, "0", 14, color=sub, align="r")
    for category, color, square in (("chair", teal, False), ("dog", warm, True)):
        a, b = (data[d, category] for d in ("painting", "quickdraw"))
        y1, y2 = yscale(a), yscale(b)
        line(x1, y1, x2, y2, color, 3.2)
        marker(x1, y1, color, square)
        marker(x2, y2, color, square)
        text(x1-10, y1+5, category.title(), 16, "B", color, "r")
        text(x2+10, y2+5, category.title(), 16, "B", color, "l")
    text(x1, 248, "Painting", 16, "B")
    text(x2, 248, "Quickdraw", 16, "B")
    text(134, 268, "DomainNet100 training folds", 14.5, "I", sub)

    box(286, 91, 251, 33, "#E7EEF8", 5)
    text(411.5, 113, "Five candidate labels", 17, "B", blue)
    down(411.5, 124, 140)
    box(286, 141, 251, 60, "#FBEEE2", 5)
    text(411.5, 160, "For each local match", 17, "B", warm)
    text(411.5, 178, "Compare class support and query", 15)
    text(411.5, 194, "similarity with the strongest rival class", 15)
    down(411.5, 201, 217)
    box(286, 218, 251, 33, "#DFF2ED", 5)
    text(411.5, 240, "Adjust the classifier scores", 17, "B", teal)
    text(411.5, 269, "Shared head, local reference banks", 14.5, "I", sub)

    text(699, 99, "Top-1 gain from rival cues (pp)", 15, "T", sub)
    rc = {r["bin"]: r for r in read("separation")}
    X = lambda v: 657 + 155 * v
    for t in (-.2, 0., .4, .8):
        x = X(t)
        line(x, 114, x, 219, "#74949B" if not t else "#DFE7E8", 1.4 if not t else .8)
        text(x, 236, f"{t:g}".replace("-", "−"), 14, "T", sub)
    for i, label in enumerate(("Low", "Mid", "High")):
        entry = rc[str(i+1)]
        y = 130 + 36*i
        lo, gain, hi = (float(entry[k]) for k in ("lo", "gain", "hi"))
        color = teal if i == 0 else sub
        text(613, y+5, label, 16, "B", color, "r")
        line(X(lo), y, X(hi), y, color, 2.5)
        for x in (X(lo), X(hi)):
            line(x, y-5, x, y+5, color, 1.5)
        marker(X(gain), y, color)
        text(826, y+5, f"{gain:+.2f}".replace("-", "−"), 15, "B", color, "r")
    text(699, 254, "Low to high relative separation", 14.5, "T", sub)
    text(699, 270, "DomainNet100 test, 95% intervals", 14.5, "I", sub)
    totals = scores()["Overall"]
    vals = totals["FedRival"]
    diff = mean(vals) - mean(totals["pFedMMA"])
    box(0, 285, w, 41, "#E6F2F0")
    text(420, 312, f"4 benchmarks and 17 domains      {mean(vals):.2f} ± {stdev(vals):.2f}% mean top-1 accuracy      "
         f"+{diff:.2f} pp over pFedMMA", 18, "B", ink, maxwidth=810)
    c.showPage()
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fonts", type=Path, help="Directory with Times New Roman TTF files")
    args = parser.parse_args()
    draw(args.output, args.fonts)
