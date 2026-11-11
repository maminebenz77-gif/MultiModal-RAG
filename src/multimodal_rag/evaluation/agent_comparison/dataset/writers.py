"""Format writers: one function per file type, each taking a plain list of
content blocks so build.py stays about WHAT goes where, not how a PDF table
is styled.

A block is a tuple: ("h1", text), ("h2", text), ("p", text),
("table", DocTable), ("image", png_bytes) (DOCX only), ("pagebreak",).

Imports reportlab (a dev-only dependency) -- this module is only ever run to
(re)build the dataset, never imported by the application.
"""

from __future__ import annotations

import io
import random
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import openpyxl
from docx import Document
from docx.shared import Inches, Pt
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pptx import Presentation
from pptx.util import Inches as PptxInches
from pptx.util import Pt as PptxPt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .spec import DocTable

Block = tuple[Any, ...]

# --------------------------------------------------------------------- PDF


def write_pdf(path: Path, title: str, subtitle: str, blocks: list[Block]) -> None:
    styles = getSampleStyleSheet()
    cell = styles["BodyText"].clone("cell", fontSize=8, leading=10)
    story: list[Any] = [
        Paragraph(escape(title), styles["Title"]),
        Paragraph(escape(subtitle), styles["Heading3"]),
        Spacer(1, 0.6 * cm),
    ]
    for block in blocks:
        kind = block[0]
        if kind == "h1":
            story.append(Paragraph(escape(block[1]), styles["Heading1"]))
        elif kind == "h2":
            story.append(Paragraph(escape(block[1]), styles["Heading2"]))
        elif kind == "p":
            story.append(Paragraph(escape(block[1]), styles["BodyText"]))
        elif kind == "pagebreak":
            story.append(PageBreak())
        elif kind == "table":
            table: DocTable = block[1]
            story.append(Paragraph(escape(table.title), styles["Heading4"]))
            data = [
                [Paragraph(escape(c), cell) for c in row] for row in [table.header, *table.rows]
            ]
            t = Table(data, repeatRows=1)
            t.setStyle(
                TableStyle(
                    [
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dde3ea")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ]
                )
            )
            story.append(t)
            story.append(Spacer(1, 0.4 * cm))
        else:
            raise ValueError(f"Unsupported PDF block: {kind}")
    SimpleDocTemplate(str(path), pagesize=A4, title=title).build(story)


# -------------------------------------------------------------------- DOCX


def write_docx(path: Path, title: str, blocks: list[Block]) -> None:
    document = Document()
    document.styles["Normal"].font.size = Pt(10)
    document.add_heading(title, level=0)
    for block in blocks:
        kind = block[0]
        if kind == "h1":
            document.add_heading(block[1], level=1)
        elif kind == "h2":
            document.add_heading(block[1], level=2)
        elif kind == "p":
            document.add_paragraph(block[1])
        elif kind == "pagebreak":
            document.add_page_break()
        elif kind == "image":
            document.add_picture(io.BytesIO(block[1]), width=Inches(6.0))
        elif kind == "table":
            table: DocTable = block[1]
            document.add_paragraph(table.title).runs[0].bold = True
            t = document.add_table(rows=1, cols=len(table.header))
            t.style = "Table Grid"
            for i, h in enumerate(table.header):
                t.rows[0].cells[i].text = h
            for row in table.rows:
                cells = t.add_row().cells
                for i, value in enumerate(row):
                    cells[i].text = value
        else:
            raise ValueError(f"Unsupported DOCX block: {kind}")
    document.save(str(path))


# -------------------------------------------------------------------- PPTX


def write_pptx(path: Path, slides: list[dict[str, Any]]) -> None:
    """Each slide: {"title": str, "bullets": [str], "table": DocTable | None}."""
    prs = Presentation()
    for spec in slides:
        layout = prs.slide_layouts[5] if spec.get("table") else prs.slide_layouts[1]
        slide = prs.slides.add_slide(layout)
        slide.shapes.title.text = spec["title"]
        table: DocTable | None = spec.get("table")
        if table is not None:
            rows, cols = len(table.rows) + 1, len(table.header)
            frame = slide.shapes.add_table(
                rows,
                cols,
                PptxInches(0.5),
                PptxInches(1.6),
                PptxInches(9.0),
                PptxInches(0.4 * rows),
            )
            for i, h in enumerate(table.header):
                frame.table.cell(0, i).text = h
            for r, row in enumerate(table.rows, start=1):
                for c, value in enumerate(row):
                    frame.table.cell(r, c).text = value
                    frame.table.cell(r, c).text_frame.paragraphs[0].font.size = PptxPt(14)
        else:
            body = slide.placeholders[1].text_frame
            for i, bullet in enumerate(spec.get("bullets", [])):
                paragraph = body.paragraphs[0] if i == 0 else body.add_paragraph()
                paragraph.text = bullet
                paragraph.font.size = PptxPt(16)
    prs.save(str(path))


# -------------------------------------------------------------------- XLSX


def write_xlsx(path: Path, sheets: list[tuple[str, list[str], list[list[Any]]]]) -> None:
    workbook = openpyxl.Workbook()
    workbook.remove(workbook.active)
    for name, header, rows in sheets:
        sheet = workbook.create_sheet(name)
        sheet.append(header)
        for row in rows:
            sheet.append(row)
    workbook.save(str(path))


# ------------------------------------------------------------------- images

_FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
_BOLD_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def _font(size: int, bold: bool = False) -> Any:
    for candidate in _BOLD_CANDIDATES if bold else _FONT_CANDIDATES:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default(size=size)


def _scanned_look(image: Image.Image, seed: int) -> bytes:
    """A slight tilt, blur and grain -- reads like a real scan, while staying
    well inside what a vision model can transcribe at 1024 px."""
    rng = random.Random(seed)
    image = image.rotate(rng.uniform(-0.8, 0.8), expand=True, fillcolor=(246, 244, 236))
    image = image.filter(ImageFilter.GaussianBlur(0.4))
    pixels = image.load()
    assert pixels is not None
    for _ in range(image.width * image.height // 90):
        x, y = rng.randrange(image.width), rng.randrange(image.height)
        shade = rng.randint(185, 225)
        pixels[x, y] = (shade, shade, shade)
    image.thumbnail((1024, 1024))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _draw_table(
    draw: ImageDraw.ImageDraw,
    top: int,
    rows: list[list[str]],
    col_x: list[int],
    width: int,
    font: Any,
    bold: Any,
) -> int:
    row_h = 46
    for r, row in enumerate(rows):
        y = top + r * row_h
        draw.line([(40, y), (width - 40, y)], fill=(90, 90, 90), width=2)
        for c, text in enumerate(row):
            draw.text((col_x[c], y + 10), text, fill=(25, 25, 30), font=bold if r == 0 else font)
    end = top + len(rows) * row_h
    draw.line([(40, end), (width - 40, end)], fill=(90, 90, 90), width=2)
    return end


def render_certificate(
    lab: str, header_lines: list[str], rows: list[list[str]], seed: int
) -> bytes:
    """A scanned-looking certificate of analysis: lab letterhead, batch lines,
    a Test/Method/Result table, a signature and a stamp."""
    width, height = 1240, 1240
    image = Image.new("RGB", (width, height), (250, 249, 243))
    draw = ImageDraw.Draw(image)
    draw.text((60, 50), lab.upper(), fill=(20, 40, 90), font=_font(40, bold=True))
    draw.text((60, 105), "CERTIFICATE OF ANALYSIS", fill=(20, 20, 20), font=_font(32, bold=True))
    y = 170
    for line in header_lines:
        draw.text((60, y), line, fill=(30, 30, 30), font=_font(26))
        y += 40
    end = _draw_table(
        draw,
        y + 20,
        [["Test", "Method", "Result"], *rows],
        [60, 760, 1000],
        width,
        _font(25),
        _font(25, bold=True),
    )
    draw.text(
        (60, end + 60),
        "Results relate only to the sample tested.",
        fill=(60, 60, 60),
        font=_font(22),
    )
    draw.text(
        (60, end + 130),
        "Authorised signatory: ____________________",
        fill=(30, 30, 30),
        font=_font(24),
    )
    cx, cy = 1000, end + 160
    draw.ellipse([cx - 110, cy - 110, cx + 110, cy + 110], outline=(150, 30, 40), width=6)
    draw.text((cx - 78, cy - 18), "VERIFIED", fill=(150, 30, 40), font=_font(34, bold=True))
    return _scanned_look(image, seed)


def render_table_scan(
    title: str,
    subtitle: str,
    rows: list[list[str]],
    col_x: list[int],
    seed: int,
    notes: list[str] | None = None,
) -> bytes:
    """A scanned-looking standalone table page (e.g. a spec annex). Long
    remarks go in `notes` under the table rather than in a cell, so text
    stays large enough to read after the 1024 px downscale."""
    width, height = 1240, 900
    image = Image.new("RGB", (width, height), (250, 249, 243))
    draw = ImageDraw.Draw(image)
    draw.text((60, 50), title, fill=(20, 20, 20), font=_font(34, bold=True))
    draw.text((60, 105), subtitle, fill=(40, 40, 40), font=_font(24))
    end = _draw_table(draw, 170, rows, col_x, width, _font(25), _font(25, bold=True))
    y = end + 30
    for note in notes or []:
        draw.text((60, y), note, fill=(30, 30, 30), font=_font(23))
        y += 38
    return _scanned_look(image, seed)
