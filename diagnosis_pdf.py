"""Turns one diagnosis into a one-page PDF that can be saved, printed or shared."""

import io
from datetime import date

from PIL import Image as Photo
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table

from predict import Prediction, draw_heatmap
from treatments import DISEASES

GREEN = HexColor("#14703f")
TEXT = ParagraphStyle("text", fontName="Helvetica", fontSize=11, leading=17)
TITLE = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=22, leading=28)
HEADING = ParagraphStyle("heading", fontName="Helvetica-Bold", fontSize=13, leading=20, spaceBefore=12, textColor=GREEN)
PHOTO_SIZE = 7.8 * cm


def make_pdf(photo: Photo.Image, result: Prediction) -> bytes:
    """Return the PDF file with the photo, the heatmap, the disease and the advice."""
    disease = DISEASES[result.class_name]
    pictures = Table([
        [_picture(photo), _picture(draw_heatmap(photo, result.heatmap))],
        ["Your photo", "Red areas mattered most"],
    ])
    content = [
        Paragraph("Leaf disease detector", HEADING),
        Paragraph(disease["name"], TITLE),
        Paragraph(f"Confidence: {result.confidence:.1%}. Checked on {date.today():%d %B %Y}.", TEXT),
        Spacer(1, 0.4 * cm),
        pictures,
        Paragraph("What it is", HEADING),
        Paragraph(f"Cause: {disease['cause']}. {disease['about']}", TEXT),
        Paragraph("What to do now", HEADING),
        Paragraph(disease["action"], TEXT),
        Paragraph("Tips", HEADING),
        *[Paragraph(tip, TEXT, bulletText="\u2022") for tip in disease["tips"]],
        Spacer(1, 0.8 * cm),
        Paragraph("This is general guidance. Follow the product label and ask a local expert.", TEXT),
    ]
    file = io.BytesIO()
    SimpleDocTemplate(file, pagesize=A4, title=f"Leaf check: {disease['name']}").build(content)
    return file.getvalue()


def _picture(photo: Photo.Image) -> Image:
    """Fit a photo of any shape into the space for one picture."""
    small = photo.convert("RGB")
    small.thumbnail((800, 800))
    file = io.BytesIO()
    small.save(file, "JPEG", quality=88)
    file.seek(0)
    scale = PHOTO_SIZE / max(small.size)
    return Image(file, width=small.width * scale, height=small.height * scale)
