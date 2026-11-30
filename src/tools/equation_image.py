# File: src/tools/equation_image.py
# Created: 2026-11-30
# Created by: Lathika
# Purpose: Crop one numbered equation from a PDF page as an image.

import re
import statistics

import pymupdf

from src.ingest import parse_pdf

ZOOM = 4                  # image pixels per PDF point
BELOW = 24                # points kept under the number, for lower summation limits
ABOVE_MAX = 120           # most points kept above the number

_WORD = re.compile(r"[A-Za-z]{4,}")


def crop_box(blocks, number_block):
    """(x0, y0, x1, y1) of the whole equation: its column, between the text or equation above
    and the text below."""
    left, top, right, bottom = number_block.bbox
    others = [b for b in blocks if b is not number_block]
    column = [b for b in others
              if len(_WORD.findall(b.text)) >= 4 and abs(b.bbox[2] - right) <= 8]
    # the median ignores a page-wide line (header, footer) that ends at the same right edge
    x0 = max(0, statistics.median_high([b.bbox[0] for b in column] or [0]) - 6)
    x1 = right + 6
    y0, y1 = max(0, top - ABOVE_MAX), bottom + BELOW
    for b in others:
        if b.bbox[0] >= x1 - 11 or b.bbox[2] <= x0 + 11:          # another column
            continue
        prose = len(_WORD.findall(b.text)) >= 4
        if (prose or parse_pdf._NUMTAIL.search(b.text.strip())) and b.bbox[3] <= top + 2:
            y0 = max(y0, b.bbox[3])
        if prose and b.bbox[1] >= bottom - 2:
            y1 = min(y1, b.bbox[1])
    return x0, y0, x1, y1


def equation_png(pdf_path, number):
    """(PNG bytes, page number from 1, box) of equation (number), or None if it is not found.
    The same candidates as the parser are used, so the number means the same equation."""
    with pymupdf.open(pdf_path) as document:
        pages = [parse_pdf._order(parse_pdf._page_blocks(page, n), page.rect.width)
                 for n, page in enumerate(document)]
        body = parse_pdf._body_size([b for blocks in pages for b in blocks])
        matches = [(n, blocks, block) for n, blocks in enumerate(pages)
                   for block, found in parse_pdf._eq_candidates(blocks) if found == number]
        if not matches:
            return None

        def looks_like_math(match):
            _, blocks, block = match
            return parse_pdf._mathy(parse_pdf._frag_text(
                parse_pdf._band_blocks(blocks, block, body), block))

        n, blocks, block = next((m for m in matches if looks_like_math(m)), matches[0])
        box = crop_box(blocks, block)
        image = document[n].get_pixmap(matrix=pymupdf.Matrix(ZOOM, ZOOM), clip=pymupdf.Rect(box))
        return image.tobytes("png"), n + 1, box
