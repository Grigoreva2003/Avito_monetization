"""Build the one-page proposal; fail if it exceeds the submission limit."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

ROOT = Path(__file__).resolve().parents[1]


def build():
    data = json.loads((ROOT / 'proposal.json').read_text(encoding='utf-8'))
    fonts = ROOT / 'assets' / 'fonts'
    pdfmetrics.registerFont(TTFont('DV', str(fonts / 'DejaVuSans.ttf')))
    pdfmetrics.registerFont(TTFont('DV-Bold', str(fonts / 'DejaVuSans-Bold.ttf')))
    pdfmetrics.registerFontFamily('DV', normal='DV', bold='DV-Bold')
    body = ParagraphStyle('body', fontName='DV', fontSize=9.0, leading=11.7,
                          spaceAfter=5.1, textColor=colors.HexColor('#17212b'), alignment=TA_LEFT)
    title = ParagraphStyle('title', parent=body, fontName='DV-Bold', fontSize=14.5,
                           leading=20, spaceAfter=5, textColor=colors.HexColor('#133b56'))
    subtitle = ParagraphStyle('subtitle', parent=body, fontSize=8.5, leading=11,
                              textColor=colors.HexColor('#526675'), spaceAfter=11)
    refs = ParagraphStyle('refs', parent=body, fontSize=7.5, leading=9.4, spaceAfter=3.0)
    story = [Paragraph(escape(data['title']), title), Paragraph(escape(data['subtitle']), subtitle)]
    for heading, content in data['sections']:
        story.append(Paragraph(f'<b>{escape(heading)}.</b> {escape(content)}', body))
    story.append(Spacer(1, 2))
    story.append(Paragraph('<b>Литература: краткий обзор 6 источников</b>', body))
    for i, ref in enumerate(data['references'], 1):
        story.append(Paragraph(
            f'[{i}] <link href="{escape(ref["url"])}" color="#176a8a">{escape(ref["label"])}</link> '
            f'{escape(ref["note"])}', refs))
    output = ROOT / 'proposal.pdf'
    doc = SimpleDocTemplate(str(output), pagesize=A4, rightMargin=32, leftMargin=32,
                            topMargin=27, bottomMargin=27, title=data['title'],
                            author='Василиса Григорьева', pageCompression=1, invariant=1)
    doc.build(story)
    pdf = PdfReader(output)
    assert len(pdf.pages) == 1, f'Expected one page; got {len(pdf.pages)}'
    extracted = pdf.pages[0].extract_text()
    assert all(heading in extracted for heading, _ in data['sections'])
    urls = {a.get_object()['/A']['/URI'] for a in pdf.pages[0].get('/Annots', [])}
    assert urls == {ref['url'] for ref in data['references']}
    print(f'{output}: 1 page, {output.stat().st_size} bytes, 6 clickable references')


if __name__ == '__main__':
    build()
