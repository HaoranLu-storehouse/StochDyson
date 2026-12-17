# Spin two-state benchmark for Figure 2 plotting
#
# The propagation has already been computed. This script maps the archived or rerun numerical
# outputs to publication curves.

"""Create Figure 2 as a vector PDF and either a PNG or a 600 dpi JPEG."""
from math import ceil, cos, floor, log10, pi, sin
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from reportlab.lib.colors import HexColor, black, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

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
parser.add_argument("--format", choices=("png", "jpg"), default="png", help="Raster output format")
args=parser.parse_args()
ROOT=args.source
args.output.mkdir(parents=True, exist_ok=True)
stem = args.output / "Figure_2_Spin_Two_State"
traces = np.genfromtxt(ROOT / "Fig2_timeseries.csv", names=True, delimiter=",")
waves = np.genfromtxt(ROOT / "Fig2_wavefunctions_t50.csv", names=True, delimiter=",")
pdfmetrics.registerFont(TTFont("Arial", font_file("STOCHDYSON_FONT", "arial.ttf", "Vera.ttf")))
pdfmetrics.registerFont(TTFont("Arial Italic", font_file("STOCHDYSON_FONT_ITALIC", "ariali.ttf", "VeraIt.ttf")))
c = Canvas(str(stem.with_suffix(".pdf")), pagesize=(960, 540))
c.setTitle("Figure 2. Spin two-state model")
c.setLineJoin(1)
gray = HexColor("#777777")
red = HexColor("#FA3C3C")
blue = HexColor("#00A0FF")
green = HexColor("#009200")
orange = HexColor("#F08229")
purple = HexColor("#A100C8")
series = {"exact": (black, "dot"), "pp0": (green, "plus"), "pp10": (blue, "triangle"),
          "pp100": (orange, "diamond"), "pp200": (purple, "circle"), "pp400": (red, "square")}


# Lay out a plain or formatted label, preserving its alignment across styled fragments.
# word — Label text or styled text segments.
# x — Horizontal canvas coordinate, in points.
# y — Vertical canvas coordinate, in points.
# size — Font or marker size in canvas points.
# align — Text alignment relative to its canvas anchor.
# color — Stroke, fill, or text color.
def label(word, x, y, size=13, align="left", color=black):
    c.setFillColor(color)
    c.setFont("Arial", size)
    render = {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}
    if isinstance(word, tuple):
        parts = [(part, 1., 0., "Arial") if isinstance(part, str) else
                 (*part, "Arial") if len(part) == 3 else part for part in word]
        widths = [pdfmetrics.stringWidth(t, font, scale*size) for t, scale, _, font in parts]
        x -= sum(widths) * {"left": 0., "center": .5, "right": 1.}[align]
        for (piece, scale, shift, font), width in zip(parts, widths):
            c.setFont(font, size*scale)
            c.drawString(x, y+size*shift, piece)
            x += width
    else:
        render[align](x, y, word)


# Rotate a label for a vertical axis and restore the canvas transform.
# word — Label text or styled text segments.
# x — Horizontal canvas coordinate, in points.
# y — Vertical canvas coordinate, in points.
# color — Stroke, fill, or text color.
# size — Font or marker size in canvas points.
def vertical(word, x, y, color=black, size=16):
    c.saveState()
    c.translate(x, y)
    c.rotate(90)
    label(word, 0, 0, size, "center", color)
    c.restoreState()


# Draw a straight line segment with the requested stroke, color, and optional dash pattern.
# x0 — Horizontal canvas anchor or first endpoint in points.
# y0 — Vertical canvas anchor or first endpoint in points.
# x1 — Horizontal coordinate of the second endpoint in points.
# y1 — Vertical coordinate of the second endpoint in points.
# color — Stroke, fill, or text color.
# width — Stroke or legend width in canvas points.
# dash — Optional dash pattern in canvas points.
def line(x0, y0, x1, y1, color=black, width=1, dash=None):
    c.setStrokeColor(color)
    c.setLineWidth(width)
    c.setDash(*(dash or ()))
    c.line(x0, y0, x1, y1)
    c.setDash()


# Draw a method-specific marker, optionally masking the line directly underneath it.
# x — Horizontal canvas coordinate, in points.
# y — Vertical canvas coordinate, in points.
# color — Stroke, fill, or text color.
# kind — Symbol used for this numerical method.
# size — Font or marker size in canvas points.
# mask — Paint the marker background so that the curve remains readable.
def marker(x, y, color, kind, size=2.55, mask=True):
    c.setStrokeColor(color)
    c.setFillColor(color if kind == "dot" else white)
    c.setLineWidth(.86)
    fill = int(kind == "dot" or mask)
    if kind in ("dot", "circle"):
        c.circle(x, y, size, stroke=1, fill=fill)
    elif kind == "square":
        c.rect(x-size*.8, y-size*.8, size*1.6, size*1.6, stroke=1, fill=fill)
    elif kind == "plus":
        line(x-size, y, x+size, y, color, .86)
        line(x, y-size, x, y+size, color, .86)
    else:
        n = 3 if kind == "triangle" else 4
        points = [(x+size*cos(pi/2+i*2*pi/n), y+size*sin(pi/2+i*2*pi/n)) for i in range(n)]
        path = c.beginPath()
        path.moveTo(*points[0])
        for point in points[1:]:
            path.lineTo(*point)
        path.close()
        c.drawPath(path, stroke=1, fill=fill)


# Map reported data coordinates into the panel and draw its frame or traces.
class Axes:
    # Set the plotting rectangle, numerical limits, and linear or logarithmic coordinate
    # mappings.
    # box — Canvas rectangle as left, bottom, right, and top coordinates.
    # xlim — Minimum and maximum data coordinates on the horizontal axis.
    # ylim — Minimum and maximum data coordinates on the vertical axis.
    # logy — Use a logarithmic vertical axis when true.
    def __init__(self, box, xlim, ylim, logy=False):
        self.l, self.b, self.r, self.t = box
        self.xlim = xlim
        self.yf = log10 if logy else float
        self.ylim = tuple(map(self.yf, ylim))

    # Map the horizontal data value to canvas coordinates.
    # value — Value to transform, locate, or serialize as specified by the function.
    def x(self, value):
        lo, hi = self.xlim
        return self.l + (value-lo)/(hi-lo)*(self.r-self.l)

    # Map the vertical data value to canvas coordinates.
    # value — Value to transform, locate, or serialize as specified by the function.
    def y(self, value):
        lo, hi = self.ylim
        return self.b + (self.yf(value)-lo)/(hi-lo)*(self.t-self.b)

    # Draw an axis frame, panel identifier, labels, and tick marks.
    # panel — Identifier of the figure panel.
    # xlabel — Horizontal axis label.
    # ylabel — Vertical axis label.
    # xticks — Major horizontal tick positions or position-label pairs.
    # yticks — Major vertical tick positions or position-label pairs.
    # ycolor — Color for the vertical axis label and its tick labels.
    # yoff — Offset between the vertical axis and its label, in points.
    # xticklabels — Optional custom labels for the horizontal ticks.
    # ysize — Font size of the vertical axis label.
    def frame(self, panel, xlabel, ylabel, xticks, yticks, ycolor=black, yoff=42,
              xticklabels=True, ysize=16):
        c.setStrokeColor(black)
        c.setLineWidth(1.05)
        c.rect(self.l, self.b, self.r-self.l, self.t-self.b, fill=0)
        for val, tag in xticks:
            line(self.x(val), self.b, self.x(val), self.b-4)
            if xticklabels:
                label(tag, self.x(val), self.b-17, align="center")
        for val, tag in yticks:
            line(self.l, self.y(val), self.l-4, self.y(val), ycolor)
            label(tag, self.l-7, self.y(val)-4.2, align="right", color=ycolor)
        if panel:
            label(f"({panel})", self.l-53, self.t+13, 24)
        if xlabel:
            label(xlabel, (self.l+self.r)/2, self.b-36, 16, "center")
        if ylabel:
            vertical(ylabel, self.l-yoff, (self.b+self.t)/2, ycolor, ysize)

    # Add a separate right ordinate to the existing panel.
    # ylabel — Vertical axis label.
    # ylim — Minimum and maximum data coordinates on the vertical axis.
    # ticks — Major tick positions and labels for the requested ordinate.
    # color — Stroke, fill, or text color.
    # yoff — Offset between the vertical axis and its label, in points.
    def right(self, ylabel, ylim, ticks, color, yoff=43):
        lo, hi = ylim
        for val, tag in ticks:
            y = self.b + (val-lo)/(hi-lo)*(self.t-self.b)
            line(self.r, y, self.r+4, y, color)
            label(tag, self.r+7, y-4.2, color=color)
        vertical(ylabel, self.r+yoff, (self.b+self.t)/2, color)
        return Axes((self.l, self.b, self.r, self.t), self.xlim, ylim)

    # Draw the series inside the axis rectangle and place markers at the requested sampling
    # interval.
    # xx — Horizontal data coordinates of the series.
    # yy — Vertical data coordinates of the series.
    # color — Stroke, fill, or text color.
    # width — Stroke or legend width in canvas points.
    # dash — Optional dash pattern in canvas points.
    # kind — Marker style for the plotted samples.
    # every — Place a marker at every specified number of sampled data points.
    # offset — First data index eligible for a marker.
    # size — Font or marker size in canvas points.
    # trace — Whether to draw the series as a line.
    # mask_markers — Paint each marker background before stroking its outline.
    def draw(self, xx, yy, color, *, width=1.15, dash=None, kind=None, every=10, offset=0,
             size=2.55, trace=True, mask_markers=True):
        c.saveState()
        clip = c.beginPath()
        clip.rect(self.l, self.b, self.r-self.l, self.t-self.b)
        c.clipPath(clip, stroke=0, fill=0)
        if trace:
            path = c.beginPath()
            path.moveTo(self.x(xx[0]), self.y(yy[0]))
            for x, y in zip(xx[1:], yy[1:]):
                path.lineTo(self.x(x), self.y(y))
            c.setStrokeColor(color)
            c.setLineWidth(width)
            c.setDash(*(dash or ()))
            c.drawPath(path, stroke=1, fill=0)
            c.setDash()
        if kind:
            for x, y in zip(xx[offset::every], yy[offset::every]):
                marker(self.x(x), self.y(y), color, kind, size, mask=mask_markers)
        c.restoreState()


# Associate numeric tick positions with their formatted labels.
# values — Numerical tick positions.
# fmt — Python numeric format used for axis labels.
def ticks(values, fmt="g"):
    return [(x, format(x, fmt).replace("-", "−")) for x in values]


# Draw one legend sample for a method, then place its label.
# x — Horizontal canvas coordinate, in points.
# y — Vertical canvas coordinate, in points.
# word — Label text or styled text segments.
# color — Stroke, fill, or text color.
# kind — Marker style shown in the method's legend entry.
# dash — Optional dash pattern in canvas points.
# trace — Whether to draw the series as a line.
def key(x, y, word, color, kind=None, dash=None, trace=True):
    if trace:
        line(x, y, x+17, y, color, 1.15, dash)
    if kind:
        marker(x+8.5, y, color, kind, 1.45 if kind == "dot" else 2.55)
    label(word, x+21, y-4, 12.8)


t = traces["time"]
tt = ticks([0, 10, 20, 30, 40, 50])
xt = ticks([-2, -1, 0, 1, 2])
panel_scale = 1.05
panel_width, panel_height = 219*panel_scale, 170*panel_scale
# The wider gap on the right accommodates the right ordinate of (e) and the left ordinate of (f).
left, middle, right = ((edge, edge+panel_width) for edge in (60, 351, 682))
top_row, bottom_row = (502-panel_height, 502), (53, 53+panel_height)


# Combine the horizontal and vertical panel limits into its canvas rectangle.
# column — Horizontal panel bounds on the canvas.
# row — Vertical panel bounds in canvas points.
def box(column, row):
    return column[0], row[0], column[1], row[1]

# (a) Diabatic potentials. The constant coupling uses the same energy axis.
a = Axes(box(left, top_row), (-2, 2), (-.65, 2.65))
a.frame("a", "x (a.u.)", "Energy (a.u.)", xt, ticks([-.5, 0, .5, 1, 1.5, 2, 2.5]))
x = np.linspace(-2, 2, 201)
for j, (val, color, name) in enumerate([(-.5, red, "V↑↑"), (.5, blue, "V↓↓"), (.25, gray, "V↑↓")]):
    a.draw(x, x**2/2+val if val != .25 else np.full_like(x, val), color, width=1.25)
    key(a.l+83, a.t-16-j*16, (name[0], (name[1:], .82, -.23)), color)

# (b) Plot the nearly coincident PP curves with progressively thinner solid strokes.
b = Axes(box(middle, top_row), (0, 50), (-.008, .28))
b.frame("b", "Time (a.u.)", "Spin-down population", tt,
        ticks([0, .05, .10, .15, .20, .25], ".2f"))
for name, width in [("pp0", 2.7), ("pp10", 1.9), ("pp400", .95)]:
    color, _ = series[name]
    b.draw(t, traces[name+"_pop_down"], color, width=width)
b.draw(t, traces["exact_pop_down"], black, kind="dot", every=8, offset=4, size=.8, trace=False)
key(b.r-142, b.t-16, "Exact", black, "dot", trace=False)
key(b.r-142, b.t-32, "PP0", green)
key(b.r-69, b.t-16, "PP10", blue)
key(b.r-69, b.t-32, "PP400", red)

# (c) Nuclear position and width, with one independent vertical scale for each.
low = -.10
mid = 0.00
high = .10
cx = Axes(box(right, top_row), (0, 50), (low, high))
cx.frame("c", "Time (a.u.)", "Mean position (a.u.)", tt, ticks([low, mid, high], ".2f"),
         ycolor=red, yoff=49)
cw = cx.right("Width (a.u.)", (.15, .55), ticks([.2, .3, .4, .5], ".1f"), blue, yoff=39)
for ax, quantity, color in [(cx, "x_mean", red), (cw, "x_width", blue)]:
    ax.draw(t, traces["pp400_"+quantity], color, width=1.25)
    ax.draw(t, traces["exact_"+quantity], color, kind="dot", every=50, offset=20, size=1.15, trace=False)
key(cx.r-142, cx.t-16, "Exact", black, "dot", trace=False)
key(cx.r-69, cx.t-16, "PP400", black)

# (d) Complex wavefunction. Exact is solid and phase-aligned PP400 has open markers.
selection = (abs(waves["x"]) <= 1.6)
xx = waves["x"][selection]
inner_ticks = ticks([-1.5, -1, -.5, 0, .5, 1, 1.5])
wave_height = 76*panel_scale
real_row = (bottom_row[1]-wave_height, bottom_row[1])
imag_row = (bottom_row[0], bottom_row[0]+wave_height)
for part, row in [("re", real_row), ("im", imag_row)]:
    d = Axes(box(left, row), (-1.5, 1.5), (-1.4, 1.8))
    amplitude = (("Re " if part == "re" else "Im "),
                 ("ψ", 1., 0., "Arial Italic"), " (a.u.)")
    d.frame("d" if part == "re" else None, "x (a.u.)" if part == "im" else None,
            amplitude, inner_ticks, ticks([-1, 0, 1]), yoff=40, xticklabels=part == "im", ysize=14.2)
    line(d.l, d.y(0), d.r, d.y(0), HexColor("#BBBBBB"), .68, (3, 3))
    for state, color, mark, offset in [("up", red, "square", 2), ("down", blue, "circle", 0)]:
        d.draw(xx, waves[f"exact_{state}_{part}"][selection], color, width=1.22)
        d.draw(xx, waves[f"pp400_aligned_{state}_{part}"][selection], color,
               kind=mark, every=4, offset=offset, trace=False, size=1.65)
wave_key_y = real_row[1]-11.5
key(left[0]+9, wave_key_y, "↑", red)
key(left[0]+46, wave_key_y, "↓", blue)
key(left[0]+88, wave_key_y, "Exact", black)
key(left[0]+152, wave_key_y, "PP400", black, "circle", trace=False)

# (e) Normalized ESS with full original range and an independent rate axis.
e = Axes(box(middle, bottom_row), (0, 50), (0, 1.09))
e.frame("e", "Time (a.u.)", "Normalized ESS", tt, ticks([0, .25, .5, .75, 1]))
rate_symbol = ("λ", ("b", .70, -.22))
rate_label = (*rate_symbol, " (a.u.", ("−1", .68, .37), ")")
er = e.right(rate_label, (0, 1.09), ticks([0, .5, 1]), gray, yoff=40)
er.draw(t[1:], traces["pp400_rate"][1:], gray, width=1.2)
ess_steps = np.arange(40, len(t)-1, 40)
for j, name in enumerate(("pp10", "pp100", "pp200", "pp400")):
    color, kind = series[name]
    e.draw(t[ess_steps], traces[name+"_ess_fraction"][ess_steps], color, kind=kind,
           every=1, trace=False, mask_markers=False)
    key(e.l+11+(j//2)*76, e.b+44-(j%2)*17, name.upper(), color, kind, trace=False)
key(e.l+164, e.b+44, rate_symbol, gray)

# (f) Phase-aligned cumulative RMS, excluding t = 0 where there are no blocks.
data_min = min(np.min(traces[p+"_cumulative_rms"][1:]) for p in series if p != "exact")
data_max = max(np.max(traces[p+"_cumulative_rms"][1:]) for p in series if p != "exact")
pmin, pmax = floor(log10(data_min)), ceil(log10(data_max))
f = Axes(box(right, bottom_row), (0, 50), (10.**pmin, 10.**pmax), logy=True)
f.frame("f", "Time (a.u.)", "Cumulative RMS", tt,
        [(10.**power, ("10", (str(power).replace("-", "−"), .70, .35)))
         for power in range(pmin, pmax+1)], yoff=39)
for j, name in enumerate(("pp0", "pp10", "pp100", "pp200", "pp400")):
    color, kind = series[name]
    f.draw(t[1:], traces[name+"_cumulative_rms"][1:], color, kind=kind,
           every=42, offset=j*5, size=2.35, width=1.05)
    key(f.l+16+(j%3)*70, f.b+34-(j//3)*17, name.upper(), color, kind)

c.showPage()
c.save()
with pdfium.PdfDocument(stem.with_suffix(".pdf")) as pdf:
    page = pdf[0]
    if args.format == "jpg":
        dpi = 600
        pixel_width, pixel_height = (round(points*dpi/72) for points in page.get_size())
        bitmap = page.render(scale=dpi/72)
        try:
            # PDFium can round the outer white margin up by one pixel.
            image = bitmap.to_pil().crop((0, 0, pixel_width, pixel_height)).convert("RGB")
            image.save(stem.with_suffix(".jpg"), dpi=(dpi, dpi), quality=97, subsampling=0)
        finally:
            bitmap.close()
    else:
        page.render(scale=4.8).to_pil().save(stem.with_suffix(".png"), dpi=(550, 550))
        page.render(scale=1.4).to_pil().save(ROOT / "figure2_preview.png")



