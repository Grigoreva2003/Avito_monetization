"""Render the one-page proposal; fail if it grows beyond the course limit."""

import re
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from pypdf import PdfReader
from matplotlib import get_data_path

ROOT = Path(__file__).resolve().parents[1]
FONT_DIR = Path(get_data_path()) / "fonts/ttf"


def main():
    pdfmetrics.registerFont(TTFont("DejaVu", str(FONT_DIR / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
    styles = {
        "title": ParagraphStyle(
            "title",
            fontName="DejaVu-Bold",
            fontSize=15,
            leading=19,
            spaceAfter=7,
            textColor=colors.HexColor("#101b35"),
        ),
        "heading": ParagraphStyle(
            "heading",
            fontName="DejaVu-Bold",
            fontSize=10.2,
            leading=12.4,
            spaceBefore=7,
            spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "body", fontName="DejaVu", fontSize=10.0, leading=12.8, spaceAfter=4
        ),
        "reference": ParagraphStyle("reference", fontName="DejaVu", fontSize=8.2, leading=11.0),
        "caption": ParagraphStyle(
            "caption",
            fontName="DejaVu",
            fontSize=7.6,
            leading=10,
            textColor=colors.HexColor("#58616e"),
            spaceAfter=4,
        ),
    }
    story = []
    paragraphs = (ROOT / "proposal.md").read_text().split("\n\n")
    for i, block in enumerate(paragraphs):
        block = block.strip()
        if not block:
            continue
        if block.startswith("# "):
            style = "title"
            block = block[2:]
        elif block.startswith("## "):
            style = "heading"
            block = block[3:]
        elif block.startswith("[1]"):
            style = "reference"
        elif i == 1 or block.startswith("Обновлено"):
            style = "caption"
        else:
            style = "body"
        story.append(Paragraph(escape(block).replace("\n", "<br/>"), styles[style]))
    path = ROOT / "proposal.pdf"
    document = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        rightMargin=38,
        leftMargin=38,
        topMargin=30,
        bottomMargin=28,
        title="Какие заказы выгоднее принимать таксисту?",
        author="Василиса Григорьева",
    )
    document.build(story)
    pages = len(PdfReader(path).pages)
    if pages != 1:
        raise RuntimeError(f"Proposal must be one page, got {pages}")
    print(f"{path}: {pages} page")


if __name__ == "__main__":
    main()
