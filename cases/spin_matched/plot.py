# Matched two-state estimator comparison for Figure S1
#
# The propagation has already been computed. This script maps the archived or rerun numerical
# outputs to publication curves.

import json
import math
import sys
from io import BytesIO
from pathlib import Path
from reportlab.lib.colors import HexColor, black, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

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
results = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
output_path = Path(sys.argv[2])
jpeg_output = output_path.suffix.lower() in {".jpg", ".jpeg"}
pdf_buffer = BytesIO() if jpeg_output else None
pdfmetrics.registerFont(TTFont("Arial", font_file("STOCHDYSON_FONT", "arial.ttf", "Vera.ttf")))
dpi = 600
pixel_width, pixel_height = 6432, 4923
width, height = pixel_width * 72 / dpi, pixel_height * 72 / dpi
fig = canvas.Canvas(pdf_buffer if jpeg_output else str(output_path), pagesize=(width, height))
fig.setTitle("Terminal mean-square error for the two-level benchmark")
fig.setLineJoin(1)

red = HexColor("#FF2D32")
blue = HexColor("#009EFE")
gray = HexColor("#555555")
left, right, bottom, top = 133, 704, 95, 514
xmin, xmax, ymin, ymax = 1.70, 14.15, -12.45, 0.44

# Map the horizontal data value to canvas coordinates.
# n — Sample size on the logarithmic horizontal axis.
def x(n):
    return left + (math.log10(n) - xmin) / (xmax - xmin) * (right - left)

# Map the vertical data value to canvas coordinates.
# mse — Terminal mean-square error mapped to the vertical plotting scale.
def y(mse):
    return bottom + (math.log10(mse) - ymin) / (ymax - ymin) * (top - bottom)

# Draw the specified label on the canvas with the requested reference point, color, and
# alignment.
# label — Human-readable label for a plot element or verification result.
# x0 — Horizontal canvas anchor or first endpoint in points.
# y0 — Vertical canvas anchor or first endpoint in points.
# size — Font or marker size in canvas points.
# color — Stroke, fill, or text color.
# align — Text alignment relative to its canvas anchor.
def text(label, x0, y0, size, color=black, align="left"):
    fig.setFillColor(color)
    fig.setFont("Arial", size)
    {"left": fig.drawString, "center": fig.drawCentredString,
     "right": fig.drawRightString}[align](x0, y0, label)

# Draw a straight line segment with the requested stroke, color, and optional dash pattern.
# x0 — Horizontal canvas anchor or first endpoint in points.
# y0 — Vertical canvas anchor or first endpoint in points.
# x1 — Horizontal coordinate of the second endpoint in points.
# y1 — Vertical coordinate of the second endpoint in points.
# color — Stroke, fill, or text color.
# weight — Stroke width in canvas points.
# dash — Optional dash pattern in canvas points.
def line(x0, y0, x1, y1, color=black, weight=1.5, dash=None):
    fig.setStrokeColor(color)
    fig.setLineWidth(weight)
    fig.setDash(*(dash or []))
    fig.line(x0, y0, x1, y1)
    fig.setDash()

# Draw an open circular marker at the selected canvas location.
# x0 — Horizontal canvas anchor or first endpoint in points.
# y0 — Vertical canvas anchor or first endpoint in points.
# color — Stroke, fill, or text color.
# radius — Marker radius in canvas points.
def circle(x0, y0, color, radius=4.3):
    fig.setFillColor(white)
    fig.setStrokeColor(color)
    fig.setLineWidth(1.75)
    fig.circle(x0,y0,radius,fill=1,stroke=1)

# Draw an open square marker at the selected canvas location.
# x0 — Horizontal canvas anchor or first endpoint in points.
# y0 — Vertical canvas anchor or first endpoint in points.
# color — Stroke, fill, or text color.
def square(x0, y0, color):
    fig.setFillColor(white)
    fig.setStrokeColor(color)
    fig.setLineWidth(1.75)
    fig.rect(x0-4,y0-4,8,8,fill=1,stroke=1)

# Draw the mantissa or prefix and a raised base-10 exponent.
# prefix — Filename stem or label prefix used by this routine.
# exponent — Base-ten exponent rendered above the baseline.
# x0 — Horizontal canvas anchor or first endpoint in points.
# y0 — Vertical canvas anchor or first endpoint in points.
# size — Font or marker size in canvas points.
# align — Text alignment relative to its canvas anchor.
# color — Stroke, fill, or text color.
def scientific(prefix, exponent, x0, y0, size, align="left", color=black):
    base = f"{prefix}10"
    expo_size = size * 0.70
    if align == "center":
        x0 -= (pdfmetrics.stringWidth(base, "Arial", size) +
               pdfmetrics.stringWidth(str(exponent), "Arial", expo_size))/2
    text(base,x0,y0,size,color)
    text(str(exponent),x0 + pdfmetrics.stringWidth(base, "Arial", size),y0 + size*.38,expo_size,color)

fig.setFillColor(white)
fig.rect(0,0,width,height,fill=1,stroke=0)
fig.setStrokeColor(black)
fig.setLineWidth(2.6)
fig.rect(left,bottom,right-left,top-bottom,fill=0,stroke=1)

for decade in range(2,15):
    xx = x(10**decade)
    major = decade % 2 == 0
    line(xx,bottom,xx,bottom-(8 if major else 4),weight=2.25 if major else 1.6)
    if major:
        scientific("",decade,xx,bottom-33,23,align="center")

for decade in range(-12,1):
    yy = y(10**decade)
    major = decade % 2 == 0
    line(left,yy,left-(8 if major else 5),yy,weight=2.25 if major else 1.55)
    if major:
        text(f"1E{decade}",left-14,yy-8,24,align="right")

text("Total sampled paths", (left+right)/2, 27, 34, align="center")
fig.saveState()
fig.translate(49,(bottom+top)/2)
fig.rotate(90)
text("Terminal MSE", 0, 0, 34, align="center")
fig.restoreState()

jpcl = results["figure_s1"]
hybrid = results["hybrid"]
coefficient = results["jpcl_coefficient"]
line(x(1e2),y(coefficient/1e2),x(1e6),y(coefficient/1e6),blue,1.9)
line(x(1e6),y(coefficient/1e6),x(10**xmax),y(coefficient/10**xmax),blue,1.65,dash=[6,4])

for pt in jpcl:
    circle(x(pt["n"]),y(pt["digitized_mse"]),blue)

for p0,p1 in zip(hybrid,hybrid[1:]):
    line(x(p0["total"]),y(p0["mse"]),x(p1["total"]),y(p1["mse"]),red,1.65)
for pt in hybrid:
    xx,yy = x(pt["total"]),y(pt["mse"])
    lo,hi = [y(bound) for bound in pt["ci95"]]
    line(xx,lo,xx,hi,red,1.15)
    for endpoint in (lo,hi):
        line(xx-5.5,endpoint,xx+5.5,endpoint,red,1.15)
    square(xx,yy,red)

legend_labels = ("Fig. S1 from Ref. [3]", "Eq. S35 from Ref. [3]", "This work")
legend_font_size = 21
legend_text_width = max(pdfmetrics.stringWidth(label, "Arial", legend_font_size) for label in legend_labels)
keyx, keyy = right - 28 - 54 - legend_text_width, 464
line(keyx,keyy+4,keyx+42,keyy+4,blue,1.9)
circle(keyx+21,keyy+4,blue)
text(legend_labels[0], keyx+54,keyy-3,legend_font_size)
line(keyx,keyy-33,keyx+42,keyy-33,blue,1.65,dash=[6,4])
text(legend_labels[1], keyx+54,keyy-40,legend_font_size)
line(keyx,keyy-70,keyx+42,keyy-70,red,1.65)
square(keyx+21,keyy-70,red)
text(legend_labels[2], keyx+54,keyy-77,legend_font_size)

pp400=hybrid[-1]
ppx, ppy = x(pp400["total"]), y(pp400["mse"])
matching_x = x(pp400["all_n_equivalent"])
line(ppx+5,ppy,matching_x-6,ppy,gray,1.1,dash=[3,4])
circle(matching_x,ppy,blue,radius=5)

fig.showPage()
fig.save()

if jpeg_output:
    from pypdfium2 import PdfDocument

    with PdfDocument(pdf_buffer.getvalue()) as pdf:
        bitmap = pdf[0].render(scale=dpi / 72)
        try:
            # PDFium may round the page up by one pixel along the outer white margins.
            image = bitmap.to_pil().crop((0, 0, pixel_width, pixel_height))
            image.save(output_path, dpi=(dpi, dpi), quality=97, subsampling=0)
        finally:
            bitmap.close()


