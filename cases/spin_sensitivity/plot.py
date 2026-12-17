# Two-state proposal-rate and block-length sensitivity for Figure S2
#
# The propagation has already been computed. This script maps the archived or rerun numerical
# outputs to publication curves.

"""Draw the four-panel SI sensitivity figure in the manuscript's Fig. 2 style."""
import csv
import json
from math import cos, log10, pi, sin
from pathlib import Path
import tempfile

import pypdfium2 as pdfium
from reportlab.lib.colors import HexColor, black, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

import argparse
import os
import reportlab
fonts = Path(reportlab.__file__).resolve().parent / "fonts"
windows_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
# Resolve a font override, then the system font or portable fallback.
# env_var — Name of the environment variable for a supplied font path.
# windows_name — Optional filename for the corresponding Windows system font.
# fallback_name — Filename of the bundled fallback font.
def font_file(env_var, windows_name, fallback_name):
    custom = os.environ.get(env_var)
    if custom:
        return custom
    installed = windows_fonts / windows_name
    return str(installed if installed.is_file() else fonts / fallback_name)
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent / "reference")
parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "work")
args=parser.parse_args()
OUT=args.source
args.output.mkdir(parents=True, exist_ok=True)
STEM = args.output / "Figure_S2"
pdfmetrics.registerFont(TTFont("Arial", font_file("STOCHDYSON_FONT", "arial.ttf", "Vera.ttf")))
C = canvas.Canvas(str(STEM) + ".pdf", pagesize=(720, 540))
C.setTitle("Sensitivity of the two-state Poissonized propagator")
C.setLineJoin(1)
BLUE, ORANGE, RED = [HexColor(x) for x in ("#00A2FF", "#FF8000", "#FF3232")]
GRAY = HexColor("#888888")
SUB_B = ("b", .68, -.20)
SUB_TARGET = ("target", .68, -.20)
RATE_UNIT = (" (a.u.", ("−1", .68, .32), ")")
SWEEP_STYLE = [(BLUE, "triangle"), (ORANGE, "diamond"), (HexColor("#A500CC"), "circle"),
               (HexColor("#008C00"), "plus"), (RED, "square"),
               (HexColor("#008787"), "down"), (HexColor("#20469D"), "hexagon"),
               (HexColor("#925521"), "cross")]

# Draw the specified label on the canvas with the requested reference point, color, and
# alignment.
# s — Plain text or fragments carrying size and baseline adjustments.
# x — Horizontal canvas coordinate, in points.
# y — Vertical canvas coordinate, in points.
# size — Font or marker size in canvas points.
# align — Text alignment relative to its canvas anchor.
# color — Stroke, fill, or text color.
def text(s, x, y, size=12.5, align="left", color=black):
    C.setFillColor(color)
    if isinstance(s, tuple):
        parts = [(v, 1, 0) if isinstance(v, str) else v for v in s]
        widths = [pdfmetrics.stringWidth(t, "Arial", size*scale) for t,scale,_ in parts]
        x -= sum(widths) * {"left": 0, "center": .5, "right": 1}[align]
        for (t,scale,shift),width in zip(parts, widths):
            C.setFont("Arial", size*scale)
            C.drawString(x, y+size*shift, t)
            x += width
        return
    C.setFont("Arial", size)
    {"left": C.drawString, "center": C.drawCentredString, "right": C.drawRightString}[align](x, y, s)

def scientific_tick(exponent, coefficient=None):
    base = "10" if coefficient is None else f"{coefficient}×10"
    return (base, (str(exponent).replace("-", "−"), .68, .32))

# Draw a straight line segment with the requested stroke, color, and optional dash pattern.
# x0 — Horizontal canvas anchor or first endpoint in points.
# y0 — Vertical canvas anchor or first endpoint in points.
# x1 — Horizontal coordinate of the second endpoint in points.
# y1 — Vertical coordinate of the second endpoint in points.
# color — Stroke, fill, or text color.
# width — Stroke or legend width in canvas points.
# dash — Optional dash pattern in canvas points.
def line(x0, y0, x1, y1, color=black, width=1, dash=None):
    C.setStrokeColor(color)
    C.setLineWidth(width)
    C.setDash(*(dash or []))
    C.line(x0, y0, x1, y1)
    C.setDash()

# Draw a marker with the requested shape and size.
# x — Horizontal canvas coordinate, in points.
# y — Vertical canvas coordinate, in points.
# color — Stroke, fill, or text color.
# style — Marker or line style for the figure.
# size — Font or marker size in canvas points.
def symbol(x, y, color, style, size=2.75):
    C.setStrokeColor(color)
    C.setFillColor(white)
    C.setLineWidth(0.95)
    if style == "square":
        C.rect(x-size, y-size, 2*size, 2*size, stroke=1, fill=1)
    elif style == "circle":
        C.circle(x, y, size, stroke=1, fill=1)
    elif style == "plus":
        line(x-size, y, x+size, y, color, .95)
        line(x, y-size, x, y+size, color, .95)
    elif style == "cross":
        line(x-size*.75, y-size*.75, x+size*.75, y+size*.75, color, .95)
        line(x-size*.75, y+size*.75, x+size*.75, y-size*.75, color, .95)
    else:
        p = C.beginPath()
        if style in ("triangle", "down"):
            orientation = 1 if style == "triangle" else -1
            points = [(x, y+size*orientation), (x-size, y-size*.7*orientation),
                      (x+size, y-size*.7*orientation)]
        elif style == "hexagon":
            points = [(x+size*cos(i*pi/3), y+size*sin(i*pi/3)) for i in range(6)]
        elif style == "star":
            radii = [size*1.33 if i%2 == 0 else size*.56 for i in range(10)]
            points = [(x+r*cos(pi/2+i*pi/5), y+r*sin(pi/2+i*pi/5))
                      for i,r in enumerate(radii)]
        else:
            points = [(x, y+size), (x+size,y), (x,y-size), (x-size,y)]
        p.moveTo(*points[0])
        for point in points[1:]:
            p.lineTo(*point)
        p.close()
        C.drawPath(p, stroke=1, fill=1)

# Map reported data coordinates into the panel and draw its frame or traces.
class Axes:
    # Set the plotting rectangle, numerical limits, and linear or logarithmic coordinate
    # mappings.
    # box — Canvas rectangle as left, bottom, right, and top coordinates.
    # xlim — Minimum and maximum data coordinates on the horizontal axis.
    # ylim — Minimum and maximum data coordinates on the vertical axis.
    # xlog — Use a logarithmic horizontal axis when true.
    # ylog — Use a logarithmic vertical axis when true.
    def __init__(self, box, xlim, ylim, xlog=False, ylog=False):
        self.left, self.bottom, self.right, self.top = box
        self.fx = log10 if xlog else float
        self.fy = log10 if ylog else float
        self.xmin, self.xmax = map(self.fx, xlim)
        self.ymin, self.ymax = map(self.fy, ylim)

    # Map the horizontal data value to canvas coordinates.
    # val — Data coordinate mapped to a plot axis.
    def x(self, val):
        return self.left + (self.fx(val)-self.xmin)/(self.xmax-self.xmin)*(self.right-self.left)

    # Map the vertical data value to canvas coordinates.
    # val — Data coordinate mapped to a plot axis.
    def y(self, val):
        return self.bottom + (self.fy(val)-self.ymin)/(self.ymax-self.ymin)*(self.top-self.bottom)

    # Draw an axis frame, panel identifier, labels, and tick marks.
    # panel — Identifier of the figure panel.
    # xlabel — Horizontal axis label.
    # ylabel — Vertical axis label.
    # xticks — Major horizontal tick positions or position-label pairs.
    # yticks — Major vertical tick positions or position-label pairs.
    # minor_x — Minor tick positions along the horizontal axis.
    def frame(self, panel, xlabel, ylabel, xticks, yticks, minor_x=()):
        C.setStrokeColor(black)
        C.setLineWidth(1.2)
        C.rect(self.left, self.bottom, self.right-self.left, self.top-self.bottom)
        text(panel, self.left-56, self.top+2, 22)
        for value in minor_x:
            line(self.x(value), self.bottom, self.x(value), self.bottom-2.1, width=.75)
        for (lower, _), (upper, _) in zip(yticks, yticks[1:]):
            midpoint = (self.y(lower) + self.y(upper))/2
            line(self.left, midpoint, self.left-2.1, midpoint, width=.65)
        for value, label in xticks:
            line(self.x(value), self.bottom, self.x(value), self.bottom-4)
            text(label, self.x(value), self.bottom-17, align="center")
        for value, label in yticks:
            line(self.left, self.y(value), self.left-4, self.y(value))
            text(label, self.left-7, self.y(value)-4.2, align="right")
        text(xlabel, (self.left+self.right)/2, self.bottom-37, 17.3, align="center")
        C.saveState()
        C.translate(self.left-39, (self.bottom+self.top)/2)
        C.rotate(90)
        text(ylabel, 0, 0, 17.3, align="center")
        C.restoreState()

    # Draw consecutive line segments through the supplied data points.
    # points — Ordered pairs of plotting coordinates.
    # color — Stroke, fill, or text color.
    # width — Stroke or legend width in canvas points.
    # dash — Optional dash pattern in canvas points.
    def curve(self, points, color=black, width=1, dash=None):
        for (x1,y1),(x2,y2) in zip(points, points[1:]):
            line(self.x(x1),self.y(y1),self.x(x2),self.y(y2),color,width,dash)

    # Draw one marker after mapping the data coordinates to the canvas.
    # x — Data value in the axis units.
    # y — Data value in the axis units.
    # color — Stroke, fill, or text color.
    # style — Marker or line style for the figure.
    # size — Font or marker size in canvas points.
    def point(self, x, y, color, style, size=2.75):
        symbol(self.x(x), self.y(y), color, style, size)

# Lay out method labels and symbols in the specified legend grid.
# x — Horizontal canvas coordinate, in points.
# y — Vertical canvas coordinate, in points.
# rows — Data records used for writing, fitting, or building the legend.
# columns — Number of columns in the legend layout.
# row_count — Number of legend entries in each column.
# width — Stroke or legend width in canvas points.
# row_height — Vertical spacing of legend entries in points.
def legend(x, y, rows, *, columns=1, row_count=4, width=84, row_height=13):
    for index, (label, color, style) in enumerate(rows):
        column, row = divmod(index, row_count)
        assert column < columns
        xx, yy = x + width*column, y - row_height*row
        line(xx, yy, xx+19, yy, color, .9)
        symbol(xx+9.5, yy, color, style)
        text(label, xx+23, yy-3.7, 11.6)

with (OUT / "summary.csv").open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
settings_file=OUT/"settings.csv"
if not settings_file.exists():
    settings_file=Path(__file__).resolve().parent/"inputs/sweep_settings.csv"
with settings_file.open(newline="", encoding="utf-8") as f:
    controls = {r["name"]: {k: float(v) for k,v in r.items() if k not in ("name", "policy")}
                for r in csv.DictReader(f)}
meta = json.loads((OUT / "validation.json").read_text(encoding="utf-8"))
rate_cases = meta["rate_plot"]
block_cases = meta["block_sweep"]
rate_styles = [(black, "star") if key == "rate_opt" else style
               for key, style in zip(rate_cases, SWEEP_STYLE)]

C.setFillColor(white)
C.rect(0, 0, 720, 540, stroke=0, fill=1)
a = Axes((58, 308, 311, 502), (.28, 545), (.073, 138), xlog=True, ylog=True)
a.frame("(a)", "κ", ("λ", SUB_B, *RATE_UNIT),
        [(0.4,"0.4"),(1,"1"),(4,"4"),(16,"16"),(64,"64"),(160,"160"),(400,"400")],
        [(.1,"0.1"),(1.,"1"),(10.,"10"),(100.,"100")],
        minor_x=(2,8,32,128,256))
a.curve([(controls[key]["scale"],controls[key]["rate"]) for key in rate_cases], GRAY, 1.15)
for key,(color,marker) in zip(rate_cases,rate_styles):
    point = controls[key]
    a.point(point["scale"],point["rate"],color,marker,3.0)
c = Axes((58, 47, 311, 251), (.004, .10), (.008, .245), xlog=True, ylog=True)
c.frame("(c)", ("μ", SUB_TARGET), ("Δt", SUB_B, " (a.u.)"),
        [(.005,"0.005"),(.01,"0.01"),(.02,"0.02"),(.04,"0.04"),(.08,"0.08")],
        [(.01,"0.01"),(.02,"0.02"),(.05,"0.05"),(.1,"0.1"),(.2,"0.2")],
        minor_x=(.007,.015,.03,.06))
c.curve([(controls[key]["target"],controls[key]["h"]) for key in block_cases], GRAY, 1.15)
for key,(color,marker) in zip(block_cases,SWEEP_STYLE):
    point = controls[key]
    c.point(point["target"],point["h"],color,marker,3.0)
# Draw one sensitivity convergence panel and its legend from the selected series.
# box — Canvas rectangle as left, bottom, right, and top coordinates.
# panel — Identifier of the figure panel.
# series — Complete data series for the panel.
# legend_xy — Canvas coordinates of the legend anchor.
# legend_title — Title placed above the legend entries.
def convergence(box, panel, series, legend_xy, legend_title):
    ax = Axes(box, (1.63e4, 4.9e5), (3.6e-7, 2.8e-3), xlog=True, ylog=True)
    ax.frame(panel, "Total sampled paths", "Terminal RMS",
             [(2e4, scientific_tick(4, 2)), (1e5, scientific_tick(5)), (4e5, scientific_tick(5, 4))],
             [(10.0**exponent, scientific_tick(exponent)) for exponent in range(-6, -2)],
             minor_x=(4e4,2e5))
    for key,label,color,style in series:
        subset = [r for r in rows if r["case"] == key]
        x = [float(r["paths_total"]) for r in subset]
        y = [float(r["phase_aligned_rms"]) for r in subset]
        ax.curve(list(zip(x,y)),color,.92)
        for xv,yv,r in zip(x,y,subset):
            xx = ax.x(xv)
            lo,hi = ax.y(float(r["ci95_low"])),ax.y(float(r["ci95_high"]))
            line(xx,lo,xx,hi,color,.75)
            line(xx-2.2,lo,xx+2.2,lo,color,.75)
            line(xx-2.2,hi,xx+2.2,hi,color,.75)
            ax.point(xv,yv,color,style)
    text(legend_title, legend_xy[0]+19, legend_xy[1]+11, 11.6)
    legend(*legend_xy, [(label,color,style) for _,label,color,style in series],
           columns=2, row_height=11.0, width=66)

convergence((432,308,685,502), "(b)",
            [(k,f"{controls[k]['rate']:.2f} (pred.)" if k == "rate_opt" else f"{controls[k]['rate']:g}",c,m)
             for k,(c,m) in zip(rate_cases,rate_styles)],
            (500,478), legend_title=("λ", SUB_B, " at Δt", SUB_B,
                                     f" = {controls[rate_cases[0]]['h']:g} a.u."))
convergence((432,47,685,251), "(d)",
            [(k,f"{controls[k]['target']:.3f}",c,m)
             for k,(c,m) in zip(block_cases,SWEEP_STYLE)],
            (500,228), legend_title=("μ", SUB_TARGET, " at λ", SUB_B,
                                     f" = {controls[block_cases[0]]['rate']:.2f}", *RATE_UNIT))
C.showPage()
C.save()

with pdfium.PdfDocument(str(STEM) + ".pdf") as pdf:
    page = pdf[0]
    jpg = page.render(scale=600/72).to_pil().convert("RGB")
    assert jpg.size == (6000,4500)
    jpg.save(str(STEM) + ".jpg", dpi=(600,600), quality=97, subsampling=0, optimize=True)
    jpg.thumbnail((1120,840))
    jpg.save(Path(tempfile.gettempdir()) / "codex-r2-3-figure-preview.png")

