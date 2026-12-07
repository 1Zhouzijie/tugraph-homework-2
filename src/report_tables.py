"""Render the report's formatted table cells as three-rule SVGs."""

from html import escape
from math import ceil
import re
from unicodedata import east_asian_width


def _label(value):
    value = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", str(value))
    return value.replace("`", "").replace("**", "")


def _measure(text):
    """Conservative glyph widths in em for CJK and proportional Latin text."""
    width = 0.0
    for char in text:
        if east_asian_width(char) in "WF":
            width += 1.0
        elif char in " .,:;!|'ijlI":
            width += 0.35
        elif char in "MW@%wm":
            width += 0.92
        elif char.isupper():
            width += 0.74
        else:
            width += 0.62
    return width


def _tokens(text):
    # Allow breaks between Chinese characters, keeping IDs, decimals and
    # surrounding punctuation together (e.g. 97,537 or （0.926489）).
    return re.findall(
        r"[（(【]?(?:[A-Za-z0-9_]+(?:[.,=+\-][A-Za-z0-9_]+)*%?|\s+|.)[、，。；：）)】]*",
        text,
    )


def _wrap(text, limit, balance=False):
    tokens = _tokens(text)
    if balance and _measure(text) > limit:
        count = ceil(_measure(text) / limit)
        limit = min(limit, max(_measure(text) / count + 0.5, *map(_measure, tokens)))
    lines = []
    current = ""
    for token in tokens:
        if current and _measure(current + token) > limit:
            lines.append(current.rstrip())
            current = ""
        # Only exceptionally long unbroken identifiers need character breaks.
        for char in token:
            if current and _measure(current + char) > limit:
                lines.append(current.rstrip())
                current = ""
            if current or not char.isspace():
                current += char
    return [line for line in [*lines, current] if line] or [""]


def _column_widths(rows, width, padding, font_size):
    minimum, ideal = [], []
    for column in zip(*rows):
        texts = [_label(value) for value in column]
        tokens = [token for text in texts for token in _tokens(text)]
        min_em = max(2, max(map(_measure, tokens), default=0))
        minimum.append(min_em * font_size + 2 * padding)
        ideal.append(max(min_em, *map(_measure, texts)) * font_size + 2 * padding)
    if sum(ideal) <= width:
        extra = (width - sum(ideal)) / len(ideal)
        return [size + extra for size in ideal]
    if sum(minimum) >= width:
        return [size * width / sum(minimum) for size in minimum]
    fraction = (width - sum(minimum)) / (sum(ideal) - sum(minimum))
    return [small + fraction * (large - small) for small, large in zip(minimum, ideal)]


def render_table_svg(block, title, *, layout):
    """Render one table; stack parallel rankings when horizontal space is limited."""
    width, padding, font_size = {
        "desktop": (960, 14, 18),
        "tablet": (620, 10, 17),
        "mobile": (380, 7, 16),
    }[layout]
    headers, rows, align = block["headers"], block["rows"], list(block["align"])
    if layout != "desktop" and len(headers) == 8 and headers[:4] == headers[4:]:
        halves = [row[:4] for row in rows] + [row[4:] for row in rows]
        rows = [half for half in halves if any(half)]
        headers, align = headers[:4], align[:4]
    if align[0] == "right":
        align[0] = "left"
    if len(headers) == 8 and headers[:4] == headers[4:]:
        align[4] = align[0]

    rows = [headers, *rows]
    widths = _column_widths(rows, width, padding, font_size)
    line_height = font_size * 1.45
    y = 2
    header_rule = y
    content = []
    for index, row in enumerate(rows):
        is_header = index == 0
        cell_lines = [_wrap(_label(value), (size - 2 * padding) / font_size, balance=is_header)
                      for value, size in zip(row, widths)]
        row_height = max(map(len, cell_lines)) * line_height + (14 if is_header else 9)
        left = 0.0
        for value, lines, size, alignment in zip(row, cell_lines, widths, align):
            anchor = {"left": "start", "center": "middle", "right": "end"}[alignment]
            x = left + {"left": padding, "center": size / 2, "right": size - padding}[alignment]
            weight = ' font-weight="600"' if is_header or str(value).startswith("**") else ""
            first_baseline = y + (row_height - (len(lines) - 1) * line_height) / 2 + font_size * 0.34
            for line_no, line in enumerate(lines):
                baseline = first_baseline + line_no * line_height
                content.append(f'  <text x="{x:.2f}" y="{baseline:.2f}" text-anchor="{anchor}"{weight}>'
                               f'{escape(line)}</text>')
            left += size
        y += row_height
        if is_header:
            header_rule = y

    height = ceil(y) + 2
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title">',
        f'  <title id="title">{escape(title)}</title>',
        '  <style>',
        '    rect { fill: #ffffff } text { fill: #24292f; font-family: -apple-system, BlinkMacSystemFont,'
        ' "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; font-variant-numeric: tabular-nums }',
        '    line { stroke: #343a40 }',
        '    @media (prefers-color-scheme: dark) { rect { fill: #0d1117 } text { fill: #e6edf3 }'
        ' line { stroke: #bbc2c9 } }',
        '  </style>',
        '  <rect width="100%" height="100%"/>',
        f'  <g font-size="{font_size}">',
        *content,
        '  </g>',
    ]
    for position, thickness in ((2, 2), (header_rule, 1), (height - 2, 2)):
        elements.append(f'  <line x1="0" x2="{width}" y1="{position:.2f}" y2="{position:.2f}"'
                        f' stroke-width="{thickness}"/>')
    elements.append('</svg>')
    return "\n".join(elements) + "\n"
