"""Render a PDF page and paint citation boxes on it.

Boxes are normalised to the page, origin at the top left: x0, y0, x1, y1
are fractions of width and height. That stays valid whatever zoom we render at.
"""

from __future__ import annotations

from pathlib import Path
from threading import RLock

from PIL import Image, ImageDraw


# PDFium uses process-wide native state. Coordinate viewer and parser calls.
PDFIUM_LOCK = RLock()


def normalise_bbox(bbox, page: int, page_width: float, page_height: float) -> dict | None:
    """Convert a Docling bounding box to a top-left fraction of the page."""

    if page_width <= 0 or page_height <= 0:
        return None
    left = float(bbox.l)
    top = float(bbox.t)
    right = float(bbox.r)
    bottom = float(bbox.b)
    origin = str(getattr(bbox, "coord_origin", "TOPLEFT")).upper()
    if "BOTTOM" in origin:
        top, bottom = page_height - top, page_height - bottom
    if right < left:
        left, right = right, left
    if bottom < top:
        top, bottom = bottom, top
    # Reject boxes that miss the page entirely.
    if right <= 0 or bottom <= 0 or left >= page_width or top >= page_height:
        return None
    left = min(max(left, 0.0), page_width)
    right = min(max(right, 0.0), page_width)
    top = min(max(top, 0.0), page_height)
    bottom = min(max(bottom, 0.0), page_height)
    if right - left < 1 or bottom - top < 1:
        return None
    return {
        "page": int(page),
        "x0": left / page_width,
        "y0": top / page_height,
        "x1": right / page_width,
        "y1": bottom / page_height,
    }


def render_page(pdf_path: Path, page_number: int, boxes: list[dict] | None = None, *, scale: float = 1.7) -> Image.Image:
    """Rasterise one page and draw the boxes that belong to it."""

    import pypdfium2 as pdfium

    with PDFIUM_LOCK:
        pdf = pdfium.PdfDocument(str(pdf_path))
        try:
            if page_number < 1 or page_number > len(pdf):
                raise ValueError(f"Page {page_number} is outside this PDF.")
            page = pdf[page_number - 1]
            try:
                bitmap = page.render(scale=scale)
                try:
                    image = bitmap.to_pil().convert("RGBA")
                finally:
                    bitmap.close()
            finally:
                page.close()
        finally:
            pdf.close()

    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    width, height = image.size
    for box in boxes or []:
        if int(box.get("page") or 0) != page_number:
            continue
        x0 = float(box["x0"]) * width
        y0 = float(box["y0"]) * height
        x1 = float(box["x1"]) * width
        y1 = float(box["y1"]) * height
        draw.rectangle([x0, y0, x1, y1], fill=(245, 188, 61, 75), outline=(181, 120, 16, 156), width=2)
    return Image.alpha_composite(image, overlay).convert("RGB")
