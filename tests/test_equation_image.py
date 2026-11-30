# File: tests/test_equation_image.py
# Created: 2026-11-30
# Created by: Lathika
# Purpose: Tests for src/tools/equation_image.py with a small made-up PDF page.

import pymupdf
import pytest

from src.tools import equation_image as ei

PROSE = "This sentence describes several quantities that appear within the following expression"


@pytest.fixture
def pdf(tmp_path):
    document = pymupdf.open()
    page = document.new_page(width=600, height=800)

    def write(x, y, text):
        page.insert_text((x, y), text, fontsize=10)

    for y in (100, 112):
        write(80, y, PROSE)
    right = 80 + pymupdf.get_text_length(PROSE, fontsize=10)
    write(200, 150, "S = a + b")
    write(right - pymupdf.get_text_length("(1)", fontsize=10), 150, "(1)")
    write(230, 166, "n = 1")                      # a lower limit under the equation line
    for y in (200, 212):
        write(80, y, PROSE)
    footer = "Authorized licensed footer printed across the whole page width " + PROSE
    page.insert_text((right - pymupdf.get_text_length(footer, fontsize=7), 780), footer,
                     fontsize=7)
    path = tmp_path / "paper.pdf"
    document.save(path)
    return path


def test_crop_keeps_the_equation_and_leaves_out_the_text(pdf):
    image, page, (x0, y0, x1, y1) = ei.equation_png(pdf, "1")
    assert image.startswith(b"\x89PNG") and page == 1
    assert 60 <= x0 <= 80                         # the footer does not widen the column
    assert 110 <= y0 <= 140                       # under the text above
    assert 166 <= y1 <= 192                       # includes the lower limit, stops before text
    with pymupdf.open(pdf) as document:
        inside = document[0].get_text(clip=pymupdf.Rect(x0, y0, x1, y1))
    assert "S = a + b" in inside and "n = 1" in inside and "sentence" not in inside


def test_unknown_number_gives_none(pdf):
    assert ei.equation_png(pdf, "9") is None
