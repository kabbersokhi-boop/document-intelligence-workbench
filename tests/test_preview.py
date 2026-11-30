from pathlib import Path

from diw.chunking import chunk_blocks
from diw.preview import normalise_bbox, render_page
from diw.types import ParsedBlock

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "samples" / "services_agreement.pdf"


class _Box:
    def __init__(self, l, t, r, b, origin="TOPLEFT"):
        self.l = l
        self.t = t
        self.r = r
        self.b = b
        self.coord_origin = origin


def test_bottom_left_boxes_are_flipped_to_the_top():
    box = normalise_bbox(_Box(72, 700, 200, 680, "BOTTOMLEFT"), page=2, page_width=612, page_height=792)
    assert box is not None
    assert box["page"] == 2
    assert box["y0"] == (792 - 700) / 792
    assert box["y1"] == (792 - 680) / 792


def test_highlight_changes_the_rendered_page():
    plain = render_page(SAMPLE, 2, [])
    marked = render_page(
        SAMPLE,
        2,
        [{"page": 2, "x0": 0.12, "y0": 0.2, "x1": 0.88, "y1": 0.55}],
    )
    assert plain.size == marked.size
    assert list(plain.getdata()) != list(marked.getdata())


def test_chunker_keeps_region_boxes():
    region = {"page": 2, "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.4}
    chunks = chunk_blocks(
        [
            ParsedBlock("heading", "3. Fees", page=2, level=1),
            ParsedBlock(
                "table",
                "Fee schedule",
                page=2,
                table_columns=["Service", "Fee"],
                table_rows=[["Document review", "450"]],
                boxes=[region],
            ),
        ]
    )
    assert chunks[0].kind == "table"
    assert chunks[0].boxes == [region]
