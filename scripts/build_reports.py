"""Render the Markdown reports to PDF (headings, paragraphs, lists, tables, code, figures)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ("TASK3_REPORT", "TASK4_REPORT", "TASK5_REPORT", "FINAL_REPORT")
FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
WIDTH = A4[0] - 4 * cm


def _styles() -> dict[str, ParagraphStyle]:
    for name, filename in (("Body", "DejaVuSans.ttf"), ("Body-Bold", "DejaVuSans-Bold.ttf"),
                           ("Body-Italic", "DejaVuSans-Oblique.ttf"), ("Body-BoldItalic", "DejaVuSans-BoldOblique.ttf"),
                           ("Mono", "DejaVuSansMono.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(FONTS / filename)))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic",
                                  boldItalic="Body-BoldItalic")
    base = getSampleStyleSheet()
    body = ParagraphStyle("text", parent=base["BodyText"], fontName="Body", fontSize=10, leading=14.5, spaceAfter=6)
    return {
        "text": body,
        "bullet": ParagraphStyle("bullet", parent=body, leftIndent=14, bulletIndent=4, spaceAfter=3),
        "cell": ParagraphStyle("cell", parent=body, fontSize=7.8, leading=10, spaceAfter=0),
        "code": ParagraphStyle("code", parent=body, fontName="Mono", fontSize=7.8, leading=10.5, leftIndent=8),
        "caption": ParagraphStyle("caption", parent=body, fontName="Body-Italic", fontSize=8.5, alignment=1),
        "h1": ParagraphStyle("h1", parent=base["Title"], fontName="Body-Bold", fontSize=18, leading=23),
        "h2": ParagraphStyle("h2", parent=base["Heading1"], fontName="Body-Bold", fontSize=14, leading=18),
        "h3": ParagraphStyle("h3", parent=base["Heading2"], fontName="Body-Bold", fontSize=11.5, leading=15),
    }


def _inline(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"`([^`]+)`", r'<font name="Mono" size="8.5">\1</font>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    return re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<link href="\2" color="#1f4e9b">\1</link>', text)


def _table(lines: list[str], styles) -> Table:
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines]
    rows = [row for row in rows if not all(set(cell) <= set("-: ") for cell in row)]
    longest = [max(min(len(row[i]), 60) for row in rows) + 6 for i in range(len(rows[0]))]
    widths = [WIDTH * value / sum(longest) for value in longest]
    data = [[Paragraph(f"<b>{_inline(cell)}</b>" if r == 0 else _inline(cell), styles["cell"]) for cell in row]
            for r, row in enumerate(rows)]
    return Table(data, colWidths=widths, repeatRows=1, spaceBefore=4, spaceAfter=10, style=[
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9aa5b1")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e4e9f0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP")])


def story_from_markdown(source: Path, styles) -> list:
    story: list = []
    lines = source.read_text(encoding="utf-8").splitlines()
    index, paragraph = 0, []

    def flush():
        if paragraph:
            story.append(Paragraph(_inline(" ".join(paragraph)), styles["text"]))
            paragraph.clear()

    while index < len(lines):
        line = lines[index]
        heading = re.match(r"^(#{1,3}) (.+)", line)
        image = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)", line)
        if line.startswith("```"):
            flush()
            block = []
            index += 1
            while not lines[index].startswith("```"):
                block.append(lines[index])
                index += 1
            story.append(Preformatted("\n".join(block), styles["code"]))
            story.append(Spacer(1, 6))
        elif line.startswith("|"):
            flush()
            block = []
            while index < len(lines) and lines[index].startswith("|"):
                block.append(lines[index])
                index += 1
            story.append(_table(block, styles))
            continue
        elif heading:
            flush()
            story.append(Paragraph(_inline(heading.group(2)), styles[f"h{len(heading.group(1))}"]))
        elif image:
            flush()
            path = (source.parent / image.group(2)).resolve()
            width, height = ImageReader(str(path)).getSize()
            scale = min(WIDTH / width, 16 * cm / height)
            story.append(Image(str(path), width=width * scale, height=height * scale))
            story.append(Paragraph(_inline(image.group(1)), styles["caption"]))
        elif line.strip() == "\\newpage":
            flush()
            story.append(PageBreak())
        elif re.match(r"^\s*([-*]|\d+\.) ", line):
            flush()
            marker, text = line.strip().split(" ", 1)
            story.append(Paragraph(_inline(text), styles["bullet"], bulletText="•" if marker in "-*" else marker))
        elif line.strip():
            paragraph.append(line.strip())
        else:
            flush()
        index += 1
    flush()
    return story


def _page_number(canvas, document) -> None:
    canvas.setFont("Body", 8)
    canvas.drawCentredString(A4[0] / 2, 1.1 * cm, str(document.page))


def main(names: list[str] | None = None) -> None:
    styles = _styles()
    for name in names or REPORTS:
        source = ROOT / "reports" / f"{name}.md"
        output = source.with_suffix(".pdf")
        document = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                                     topMargin=1.8 * cm, bottomMargin=1.8 * cm, title=name.replace("_", " "))
        document.build(story_from_markdown(source, styles), onFirstPage=_page_number, onLaterPages=_page_number)
        print(f"{output.name}: {document.page} pages")


if __name__ == "__main__":
    main(sys.argv[1:])
