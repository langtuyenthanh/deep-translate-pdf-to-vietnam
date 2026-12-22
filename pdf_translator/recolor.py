"""Change the color of the text in a PDF without touching anything else.

Only the color operators of text objects (BT ... ET) are rewritten, in the
page content streams and in the Form XObjects they use. Text, fonts,
positions, images and vector graphics are left exactly as they are, so the
layout of the original PDF does not change.

How it works, per content stream:
  - right after every BT the target color is set (fill and stroke, so
    filled, outlined and filled+outlined text all get it);
  - color operators inside BT ... ET are dropped, so they cannot override
    the target color;
  - right after ET the color that the original stream had at that point is
    set again, so graphics drawn after the text keep their own colors.

Limits: text that is really an image (scans) or that was converted to
vector outlines is not text in the PDF and keeps its color.
"""

from typing import Iterable, List, Optional, Tuple

import pikepdf
from pikepdf import Operator

_FILL_SPACE = {"cs"}
_STROKE_SPACE = {"CS"}
_FILL_DEVICE = {"g", "rg", "k"}      # also set the color space
_STROKE_DEVICE = {"G", "RG", "K"}
_FILL_COLOR = {"sc", "scn"}
_STROKE_COLOR = {"SC", "SCN"}
_COLOR_OPS = (_FILL_SPACE | _STROKE_SPACE | _FILL_DEVICE | _STROKE_DEVICE
              | _FILL_COLOR | _STROKE_COLOR)

RGB = Tuple[float, float, float]

# A side of the color state: (color-space instruction, color instruction)
_Side = Tuple[Optional[pikepdf.ContentStreamInstruction],
              Optional[pikepdf.ContentStreamInstruction]]


def hex_to_rgb(color: str) -> RGB:
    """'#rrggbb' -> (r, g, b) in 0..1."""
    color = color.strip().lstrip("#")
    if len(color) != 6:
        raise ValueError(f"Mã màu không hợp lệ: #{color}")
    return tuple(int(color[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _instr(operands, op: str) -> pikepdf.ContentStreamInstruction:
    return pikepdf.ContentStreamInstruction(operands, Operator(op))


def _replay(side: _Side, default: str) -> List[pikepdf.ContentStreamInstruction]:
    space, color = side
    out = [i for i in (space, color) if i is not None]
    return out or [_instr([0], default)]


def _recolor_instructions(instructions: Iterable, rgb: RGB) -> Tuple[list, int]:
    """Return (new instructions, number of text objects recolored)."""
    target = [
        _instr(list(rgb), "rg"),
        _instr(list(rgb), "RG"),
    ]
    fill: _Side = (None, None)
    stroke: _Side = (None, None)
    stack: List[Tuple[_Side, _Side]] = []
    in_text = False
    count = 0
    out = []

    for item in instructions:
        if isinstance(item, pikepdf.ContentStreamInlineImage):
            out.append(item)
            continue
        op = str(item.operator)

        # Track the real color state of the original stream.
        if op in _FILL_DEVICE:
            fill = (None, item)
        elif op in _FILL_SPACE:
            fill = (item, None)
        elif op in _FILL_COLOR:
            fill = (fill[0], item)
        elif op in _STROKE_DEVICE:
            stroke = (None, item)
        elif op in _STROKE_SPACE:
            stroke = (item, None)
        elif op in _STROKE_COLOR:
            stroke = (stroke[0], item)
        elif op == "q":
            stack.append((fill, stroke))
        elif op == "Q" and stack:
            fill, stroke = stack.pop()

        if op == "BT":
            in_text = True
            count += 1
            out.append(item)
            out.extend(target)
            continue
        if op == "ET":
            in_text = False
            out.append(item)
            out.extend(_replay(fill, "g"))
            out.extend(_replay(stroke, "G"))
            continue
        if in_text and op in _COLOR_OPS:
            continue  # the target color must win inside text objects
        out.append(item)

    return out, count


def _recolor_stream_owner(pdf: pikepdf.Pdf, owner, rgb: RGB, seen: set) -> int:
    """Recolor a page or Form XObject, then the Form XObjects it uses."""
    instructions = pikepdf.parse_content_stream(owner)
    new, count = _recolor_instructions(instructions, rgb)
    data = pikepdf.unparse_content_stream(new)
    if isinstance(owner, pikepdf.Page):
        owner.obj.Contents = pdf.make_stream(data)
        resources = owner.obj.get("/Resources")
    else:
        owner.write(data)
        resources = owner.get("/Resources")

    xobjects = resources.get("/XObject") if resources is not None else None
    if xobjects is not None:
        for _, xobj in xobjects.items():
            if not isinstance(xobj, pikepdf.Stream):
                continue
            if xobj.get("/Subtype") != pikepdf.Name.Form:
                continue
            key = xobj.objgen
            if key in seen and key != (0, 0):
                continue
            seen.add(key)
            count += _recolor_stream_owner(pdf, xobj, rgb, seen)
    return count


def recolor_pdf_text(pdf_bytes: bytes, color: str) -> Tuple[bytes, int]:
    """Return (new PDF bytes, number of text objects recolored).

    `color` is a '#rrggbb' hex code.
    """
    import io

    rgb = hex_to_rgb(color)
    with pikepdf.open(io.BytesIO(pdf_bytes)) as pdf:
        seen: set = set()
        total = 0
        for page in pdf.pages:
            total += _recolor_stream_owner(pdf, page, rgb, seen)
        buf = io.BytesIO()
        pdf.save(buf, compress_streams=True)
    return buf.getvalue(), total
