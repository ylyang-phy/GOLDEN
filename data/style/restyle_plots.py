"""Restyle Figs. 3--5 without resampling their scientific vector paths.

The data-plot scripts write Matplotlib PDFs with placeholder colors. This step maps
those colors to the manuscript palette (colors.tex), sets the labels in Times New Roman,
and rebuilds the legends with TeX. The plot paths are checked before and after
styling; Fig. 3 additionally matches Fig. 4's panel aspect ratio while preserving
marker shapes and the curves' coordinates relative to the axes.

    python data/style/restyle_plots.py --input RAW_DIR --output OUT_DIR [noisy_channels cooling gibbs_preparation]

Requires pikepdf, PyMuPDF, xelatex with fontspec and TikZ, and the Times New Roman font
(located with fc-match). `python reproduce.py plot` runs this step automatically.
"""
from __future__ import annotations

import hashlib
import html
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import argparse

import pikepdf
import pymupdf


PACKAGE = Path(__file__).resolve().parent
_parser = argparse.ArgumentParser(description="Restyle the raw data plots into the manuscript figures.")
_parser.add_argument("--input", required=True, help="directory with the raw plot PDFs")
_parser.add_argument("--output", required=True, help="directory for the styled figures")
_parser.add_argument("names", nargs="*", help="noisy_channels, cooling, gibbs_preparation (default: all)")
ARGS = _parser.parse_args()
INPUTS = Path(ARGS.input).resolve()
OUTPUT = Path(ARGS.output).resolve()
OUTPUT.mkdir(parents=True, exist_ok=True)
BUILD = Path(tempfile.mkdtemp(prefix="golden-plot-style-"))
PALETTE = {
    name: tuple(int(value[i:i + 2], 16) / 255 for i in (0, 2, 4))
    for name, value in re.findall(
        r"\\definecolor\{([^}]+)\}\{HTML\}\{([0-9A-Fa-f]{6})\}",
        (PACKAGE / "colors.tex").read_text(),
    )
}
PALETTE["greenLight"] = tuple((2 * a + b) / 3 for a, b in zip(PALETTE["isofill"], PALETTE["isostroke"]))
PALETTE["greenMid"] = tuple((a + 2 * b) / 3 for a, b in zip(PALETTE["isofill"], PALETTE["isostroke"]))
PALETTE["goldLight"] = tuple((2 * a + b) / 3 for a, b in zip(PALETTE["goldfill"], PALETTE["goldstroke"]))
PALETTE["goldMid"] = tuple((a + 2 * b) / 3 for a, b in zip(PALETTE["goldfill"], PALETTE["goldstroke"]))
PALETTE["goldDark"] = tuple(.78 * c for c in PALETTE["goldstroke"])
PALETTE["blueMid"] = tuple((a + b) / 2 for a, b in zip(PALETTE["tnblue"], PALETTE["tnbluedark"]))
PATH_OPS = {"m", "l", "c", "v", "y", "h", "re"}
REPORT = {}
FONT_SIZE = 9.0
SCRIPT_SIZE = 6.0


def instruction(name, operands=()):
    return pikepdf.ContentStreamInstruction(list(operands), pikepdf.Operator(name))


def rgb(value):
    return tuple(int(value[i:i + 2], 16) / 255 for i in (0, 2, 4))


def geometry(operations):
    return [(str(op.operator), tuple(op.operands)) for op in operations if str(op.operator) in PATH_OPS]


def text_anchor(block, fonts):
    """Center a complete TeX text object, including its superscripts and kerning."""
    line_x = line_y = x = y = 0.0
    left, right = float("inf"), float("-inf")
    font = None
    size = 0.0
    baseline = None
    for op in block:
        name, args = str(op.operator), op.operands
        if name == "Tf":
            font, size = fonts[args[0]], float(args[1])
        elif name == "Td":
            line_x += float(args[0])
            line_y += float(args[1])
            x, y = line_x, line_y
            if baseline is None:
                baseline = y
        elif name == "TJ":
            for item in args[0]:
                if isinstance(item, pikepdf.String):
                    widths = font["/Widths"]
                    first = int(font["/FirstChar"])
                    advance = sum(float(widths[c - first]) for c in bytes(item)) * size / 1000
                    left, right = min(left, x), max(right, x + advance)
                    x += advance
                else:
                    x -= float(item) * size / 1000
        elif name in {"Tm", "Tj", "T*", "TD"}:
            raise ValueError(f"Unexpected text positioning operator: {name}")
    assert baseline is not None and left < right
    return (left + right) / 2, baseline + 0.3 * 9.9626


def restyle(name, mapping, scale=1.0):
    original = INPUTS / f"{name}.pdf"
    destination = BUILD / f"{name}-styled.pdf"
    changes = [(rgb(old), PALETTE[new]) for old, new in mapping.items()]
    changes.append(((0.0, 0.0, 0.0), PALETTE["tnleg"]))
    with pikepdf.open(original) as pdf:
        page = pdf.pages[0]
        operations = list(pikepdf.parse_content_stream(page))
        before = geometry(operations)
        output = []
        pos = 0
        while pos < len(operations):
            op = operations[pos]
            command, args = str(op.operator), op.operands
            if command == "BT" and scale != 1:
                end = pos + 1
                while str(operations[end].operator) != "ET":
                    end += 1
                block = operations[pos:end + 1]
                cx, cy = text_anchor(block, page.Resources.Font)
                output.extend([instruction("q"), instruction("cm", [scale, 0, 0, scale, (1 - scale) * cx, (1 - scale) * cy])])
                for text_op in block:
                    if str(text_op.operator) == "Tf" and float(text_op.operands[1]) < 8:
                        # All math scripts use the same 6 pt size as Figs. 3 and 4.
                        output.append(instruction("Tf", [text_op.operands[0], 5.9776 / scale]))
                    else:
                        output.append(text_op)
                output.append(instruction("Q"))
                pos = end + 1
                continue
            if command in {"rg", "RG"}:
                color = tuple(float(v) for v in args)
                for old, new in changes:
                    if max(abs(a - b) for a, b in zip(color, old)) < 0.0001:
                        op = instruction(command, new)
                        break
            elif command in {"g", "G"} and float(args[0]) == 0:
                op = instruction(command, [PALETTE["tnleg"][0]])
            output.append(op)
            pos += 1
        assert geometry(output) == before, f"Scientific path changed in {name}"
        page.Contents = pdf.make_stream(pikepdf.unparse_content_stream(output))
        pdf.save(destination)
    with pikepdf.open(destination) as check:
        assert geometry(list(pikepdf.parse_content_stream(check.pages[0]))) == before
    REPORT[name] = {"input_sha256": hashlib.sha256(original.read_bytes()).hexdigest(), "path_segments_preserved": len(before)}
    return destination


def sample(color, x, y, marker=None, dashed=False, width=12):
    """Place the line and its marker on the exact same legend-row midline."""
    cx = x + width / 2
    dash = ",dash pattern=on 3pt off 1.8pt" if dashed else ""
    result = [rf"\draw[draw={color},line width=0.9pt{dash}] ({x},{y}) -- ({x + width},{y});"]
    if marker == "x":
        result += [rf"\draw[draw={color},line width=0.9pt] ({cx - 1.6},{y - 1.6}) -- ({cx + 1.6},{y + 1.6}) ({cx - 1.6},{y + 1.6}) -- ({cx + 1.6},{y - 1.6});"]
    elif marker in {"v", "^", "fill-v", "fill-^"}:
        sign = 1 if marker.endswith("v") else -1
        fill = color if marker.startswith("fill") else "white"
        result += [rf"\draw[draw={color},fill={fill},line width=0.8pt] ({cx - 1.8},{y + sign * 1.3}) -- ({cx + 1.8},{y + sign * 1.3}) -- ({cx},{y - sign * 1.8}) -- cycle;"]
    elif marker in {"o", "dot"}:
        fill = color if marker == "dot" else "white"
        result += [rf"\draw[draw={color},fill={fill},line width=0.8pt] ({cx},{y}) circle (1.65pt);"]
    elif marker == "s":
        result += [rf"\fill[{color}] ({cx - 1.5},{y - 1.5}) rectangle ({cx + 1.5},{y + 1.5});"]
    elif marker == "open-s":
        result += [rf"\draw[draw={color},fill=white,line width=0.8pt] ({cx - 1.5},{y - 1.5}) rectangle ({cx + 1.5},{y + 1.5});"]
    elif marker == "d":
        result += [rf"\draw[draw={color},fill={color},line width=0.8pt] ({cx},{y - 1.9}) -- ({cx + 1.9},{y}) -- ({cx},{y + 1.9}) -- ({cx - 1.9},{y}) -- cycle;"]
    elif marker == "open-d":
        result += [rf"\draw[draw={color},fill=white,line width=0.8pt] ({cx},{y - 1.9}) -- ({cx + 1.9},{y}) -- ({cx},{y + 1.9}) -- ({cx - 1.9},{y}) -- cycle;"]
    return "\n".join(result)


def label(x, y, text, anchor="west"):
    # These legend expressions only need variables, digits, and an equals sign.
    # Use the actual Times New Roman italic font for variables as well as text.
    for expression in re.findall(r"\$([^$]+)\$", text):
        replacement = expression.replace(r"\alpha", "α").replace(r"\chi", "χ")
        replacement = re.sub(r"([hDKαχ])", r"\\textit{\1}", replacement)
        replacement = replacement.replace("=", r"\,=\,")
        text = text.replace("$" + expression + "$", replacement)
    return rf"\node[anchor={anchor},inner sep=0pt,text=tnleg] at ({x},{y}) {{{text}}};"


def match_channel_panel_aspect(source):
    """Match Fig. 4's axes proportions, keeping markers and strokes fixed."""
    width, old_height = 95.54164, 72.00092   # panel width for a 0.40 in left margin and 0.31 in column gap
    reference_width, reference_height = 102.92125, 90.00116
    target_height = width * reference_height / reference_width
    extra = target_height - old_height
    first_top, second_top = 11.16004, 98.27956   # second row 10.08 pt lower for the (c), (d) titles

    def map_y(y):
        return y + (target_height / old_height - 1) * (
            min(max(y - first_top, 0), old_height)
            + min(max(y - second_top, 0), old_height))

    destination = BUILD / "noisy_channels-matched-aspect.pdf"
    with pikepdf.open(source) as pdf:
        page = pdf.pages[0]
        height = float(page.MediaBox[3])
        operations = list(pikepdf.parse_content_stream(page))
        matrix = pymupdf.Matrix(1, 0, 0, 1, 0, 0)
        stack, output = [], []
        for op in operations:
            command = str(op.operator)
            args = list(op.operands)
            if command == "q":
                stack.append(pymupdf.Matrix(matrix))
            elif command == "Q":
                matrix = stack.pop()
            elif command == "cm":
                matrix = pymupdf.Matrix(*map(float, args)) * matrix
            elif command in {"m", "l", "c", "v", "y", "re"}:
                inverse = ~matrix

                def point(x, y):
                    world = pymupdf.Point(float(x), float(y)) * matrix
                    # Translated PGF marker/tick paths have local coordinates;
                    # move their center without stretching the glyph itself.
                    if abs(matrix.e) > 0.01 and abs(matrix.f) > 0.01:
                        world.y += height - map_y(height - matrix.f) - matrix.f
                    else:
                        world.y = height - map_y(height - world.y)
                    return world * inverse

                if command == "re":
                    x, y, w, h = map(float, args)
                    a, b = point(x, y), point(x + w, y + h)
                    args = [a.x, a.y, b.x - a.x, b.y - a.y]
                else:
                    args = [v for i in range(0, len(args), 2) for v in point(args[i], args[i + 1])]
                op = instruction(command, args)
            output.append(op)
        assert not stack
        page.MediaBox = [-3, 0, float(page.MediaBox[2]), height + 2 * extra]
        page.Contents = pdf.make_stream(pikepdf.unparse_content_stream(
            [instruction("q"), instruction("cm", [1, 0, 0, 1, 0, 2 * extra])]
            + output + [instruction("Q")]))
        pdf.save(destination)
    REPORT["noisy_channels"]["panel_aspect_ratio"] = width / target_height
    return destination, map_y, 2 * extra


def times_text(name, source, keep, y_map=None):
    """Replace complete text objects with real Times fonts; preserve all plot paths."""
    regular = subprocess.check_output(["fc-match", "-f", "%{file}", "Times New Roman:style=Regular"], text=True)
    italic = subprocess.check_output(["fc-match", "-f", "%{file}", "Times New Roman:style=Italic"], text=True)
    fonts = {"TimesR": pymupdf.Font(fontfile=regular), "TimesI": pymupdf.Font(fontfile=italic)}
    assert all("Times New Roman" in font.name for font in fonts.values())
    paths = {"TimesR": regular, "TimesI": italic}
    old_main = 9.9626 if name == "gibbs_preparation" else 7.9701
    target = FONT_SIZE * 72 / 72.27
    script_size = SCRIPT_SIZE * 72 / 72.27
    css = f"""
    @font-face {{font-family: PlotTimes; src: url('{Path(regular).name}');}}
    @font-face {{font-family: PlotTimes; src: url('{Path(italic).name}'); font-style: italic;}}
    body {{margin: 0; padding: 3pt; font-family: PlotTimes; font-size: {target}pt; color: #262626;}}
    p {{margin: 0; white-space: nowrap; line-height: 1.15;}}
    sub, sup {{font-size: {script_size}pt; line-height: 0;}}
    """
    archive = pymupdf.Archive(str(Path(regular).parent))
    overlays = pymupdf.open()
    placements = []
    labels = []
    with pikepdf.open(source) as pdf:
        page = pdf.pages[0]
        operations = list(pikepdf.parse_content_stream(page))
        before = geometry(operations)
        groups, parts, group = [], [], None
        for op in operations:
            if str(op.operator) == "BT":
                group = []
                groups.append(group)
                parts.append(group)
            if group is None:
                parts.append(op)
            else:
                group.append(op)
            if str(op.operator) == "ET":
                group = None
        for chosen in groups:
            isolated = [op for part in parts for op in (part if part is chosen else [] if isinstance(part, list) else [part])]
            page.Contents = pdf.make_stream(pikepdf.unparse_content_stream(isolated))
            buffer = io.BytesIO()
            pdf.save(buffer)
            old = pymupdf.open(stream=buffer.getvalue(), filetype="pdf")
            runs = [(line["dir"], span) for block in old[0].get_text("dict")["blocks"] for line in block.get("lines", []) for span in line["spans"]]
            if not runs:
                continue
            bounds = pymupdf.Rect(runs[0][1]["bbox"])
            for _, span in runs[1:]:
                bounds |= pymupdf.Rect(span["bbox"])
            if bounds.y1 < keep[0] or bounds.y0 > keep[1]:
                continue
            cx, cy = (bounds.x0 + bounds.x1) / 2, (bounds.y0 + bounds.y1) / 2
            if y_map is not None:
                cy = y_map(cy)
            if name == "gibbs_preparation" and abs(runs[0][0][1]) > 0.9:
                cx += 3
            elif name == "noisy_channels" and abs(runs[0][0][1]) > 0.9:
                cx -= 2.5
            overlay = overlays.new_page(width=old[0].rect.width, height=old[0].rect.height)
            direction = runs[0][0]
            main_origin = next(span["origin"] for _, span in runs if span["size"] > old_main * 0.9)
            normal = (-direction[1], direction[0])
            fragments = []
            for direction, span in runs:
                style = "TimesI" if "CMMI" in span["font"] else "TimesR"
                main = span["size"] > old_main * 0.9
                text = span["text"]
                assert all(fonts[style].has_glyph(ord(char)) for char in text), (name, text)
                fragment = html.escape(text)
                if style == "TimesI":
                    fragment = f"<i>{fragment}</i>"
                if not main:
                    displacement = sum((a - b) * n for a, b, n in zip(span["origin"], main_origin, normal))
                    tag = "sub" if displacement > 0 else "sup"
                    fragment = f"<{tag}>{fragment}</{tag}>"
                if span["color"] not in (0x000000, 0x262626):  # keep other text colors, e.g. the gray E_0/L labels of Fig. 4
                    fragment = f'<span style="color: #{span["color"]:06x}">{fragment}</span>'
                fragments.append(fragment)
            angle = 0 if direction[0] > 0.9 else 90
            spare, fit_scale = overlay.insert_htmlbox(overlay.rect, "<p>" + "".join(fragments) + "</p>", css=css, archive=archive, rotate=angle, scale_low=1)
            assert spare >= 0 and fit_scale == 1
            new_spans = [s for block in overlay.get_text("dict")["blocks"] for line in block.get("lines", []) for s in line["spans"]]
            assert new_spans
            new_bounds = pymupdf.Rect(new_spans[0]["bbox"])
            for span in new_spans[1:]:
                new_bounds |= pymupdf.Rect(span["bbox"])
            dx, dy = cx - (new_bounds.x0 + new_bounds.x1) / 2, cy - (new_bounds.y0 + new_bounds.y1) / 2
            placements.append((len(overlays) - 1, dx, dy))
            main_spans = [s for s in new_spans if s["size"] > target * 0.9]
            labels.append(dict(rotated=angle == 90, subscripted=len(main_spans) < len(new_spans),
                               main_x1=max(s["bbox"][2] for s in main_spans)))
        if name == "noisy_channels":
            # Rotated y labels share one baseline; centering f_HS by its box would push the
            # subscript-free f to the left page edge, where its top was clipped.
            plain = [p[1] + info["main_x1"] for p, info in zip(placements, labels) if info["rotated"] and not info["subscripted"]]
            if plain:
                baseline = sum(plain) / len(plain)
                placements = [(p[0], baseline - info["main_x1"], p[2]) if info["rotated"] and info["subscripted"] else p
                              for p, info in zip(placements, labels)]
        curves = [part for part in parts if not isinstance(part, list)]
        assert geometry(curves) == before
        page.Contents = pdf.make_stream(pikepdf.unparse_content_stream(curves))
        del page.Resources["/Font"]
        buffer = io.BytesIO()
        pdf.save(buffer)
    result = pymupdf.open(stream=buffer.getvalue(), filetype="pdf")
    for page_number, dx, dy in placements:
        rectangle = result[0].rect + (dx, dy, dx, dy)
        result[0].show_pdf_page(rectangle, overlays, page_number)
    result.subset_fonts()
    destination = BUILD / f"{name}-times.pdf"
    result.save(destination)
    with pikepdf.open(destination) as check:
        assert geometry(list(pikepdf.parse_content_stream(check.pages[0]))) == before
    REPORT[name]["font_family"] = "Times New Roman"
    REPORT[name]["text_objects_replaced"] = len(placements)
    return destination


def legend3():
    # One color per method; GOLDEN is gold in every plot. Baselines are lighter at the smaller D.
    # h = 2 and the 16 sweeps are in the caption. GOLDEN's bond dimension is stated as text in the
    # first key column; its two initializations are stacked in the second, under the larger (D,K).
    rows = [label(2, -8, "GOLDEN"), label(97, -8, "$(D,K)=(32,2)$"),
            sample("goldDark", 168, -8, "o"), label(185, -8, "disentangler init"),
            sample("goldMid", 168, -20, "open-s", dashed=True), label(185, -20, "simple init")]
    for y, name, colors, keys in [(-32, "Disentangler", ("greenMid", "isostroke"), [("v", "$(D,K)=(32,2)$"), ("^", "$(128,2)$")]),
                                  (-44, "Local SVD", ("tnblue", "tnbluedark"), [("open-d", "$(D,K)=(32,2)$"), ("x", "$(128,2)$")])]:
        rows += [label(2, y, name)]
        for x, shade, (marker, text) in zip([80, 168], colors, keys):
            rows += [sample(shade, x, y, marker), label(x + 17, y, text)]
    return "\n".join(rows), 52


def legend4():
    # Exact on top; keys sit in shared columns, and only the first key of each method shows "D=".
    cols = [99, 152, 194]
    entries = [("Exact", [("tnleg", "dot", False, None)]),
               ("GOLDEN", [("goldMid", "open-s", False, "$D=50$"), ("goldDark", "o", False, "$100$")]),
               ("Density MPO (a,b)", [("tnblue", "^", True, "$D=50$"), ("tnbluedark", "open-d", True, "$100$")]),
               ("Heisenberg MPO (c,d)", [("tnblue", "^", True, "$D=64$"), ("blueMid", "v", True, "$128$"),
                                         ("tnbluedark", "open-d", True, "$256$")])]
    rows = []
    for k, (name, keys) in enumerate(entries):
        y = -8 - 12 * k
        rows.append(label(2, y, name))
        for x, (color, marker, dashed, text) in zip(cols, keys):
            rows.append(sample(color, x, y, marker, dashed))
            if text:
                rows.append(label(x + 17, y, text))
    return "\n".join(rows), 52


def legend5(width):
    x = width - 60
    rows = [rf"\fill[white,opacity=0.95] ({x-5},-16) rectangle ({width-7},-57);"]
    for y, color, marker, alpha in [(-24, "goldstroke", "s", "0.25"), (-37, "isostroke", "o", "0.5"), (-50, "tnbluedark", "^", "1")]:
        rows += [sample(color, x, y, marker), label(x + 17, y, rf"$\alpha={alpha}$")]
    return "\n".join(rows), 0


def compose(name, source, top, bottom, legend, legend_height, legend_on_top=False, gap_cut=None):
    document = pymupdf.open(source)
    width = document[0].rect.width
    clip = pymupdf.Rect(0, top, width, bottom)
    chart = pymupdf.open()
    chart_height = clip.height - (gap_cut[1] - gap_cut[0] if gap_cut else 0)
    chart_page = chart.new_page(width=width, height=chart_height)
    strips = [(top, bottom)] if gap_cut is None else [(top, gap_cut[0]), (gap_cut[1], bottom)]
    offset = 0
    for start, end in strips:
        strip_height = end - start
        chart_page.show_pdf_page(pymupdf.Rect(0, offset, width, offset + strip_height), document, 0,
                                 clip=pymupdf.Rect(0, start, width, end))
        offset += strip_height
    chart.save(BUILD / f"{name}-chart.pdf")
    gap = 4 if legend_height else 0
    chart_y = legend_height + gap if legend_on_top else 0
    legend_y = 0 if legend_on_top else chart_height + gap
    height = chart_height + legend_height + gap
    tex = rf"""\documentclass[border=0pt]{{standalone}}
\usepackage{{fontspec,tikz,graphicx}}
\setmainfont{{Times New Roman}}
\input{{colors.tex}}
\colorlet{{greenLight}}{{isofill!66.666667!isostroke}}
\colorlet{{greenMid}}{{isofill!33.333333!isostroke}}
\colorlet{{goldLight}}{{goldfill!66.666667!goldstroke}}
\colorlet{{goldMid}}{{goldfill!33.333333!goldstroke}}
\colorlet{{goldDark}}{{goldstroke!78!black}}
\colorlet{{blueMid}}{{tnblue!50!tnbluedark}}
\begin{{document}}
\fontsize{{{FONT_SIZE}}}{{{FONT_SIZE + 1.5}}}\selectfont
\begin{{tikzpicture}}[x=1bp,y=1bp]
\useasboundingbox (0,0) rectangle ({width},-{height});
\node[anchor=north west,inner sep=0pt] at (0,-{chart_y}) {{\includegraphics{{{name}-chart.pdf}}}};
\begin{{scope}}[shift={{(0,-{legend_y})}}]
{legend}
\end{{scope}}
\end{{tikzpicture}}
\end{{document}}
"""
    (BUILD / f"{name}.tex").write_text(tex)
    shutil.copyfile(PACKAGE / "colors.tex", BUILD / "colors.tex")
    compiler = shutil.which("xelatex")
    if compiler is None:
        candidates = sorted((Path.home() / "texlive").glob("*/bin/x86_64-linux/xelatex"))
        compiler = str(candidates[-1]) if candidates else None
    assert compiler, "xelatex must be on PATH"
    subprocess.run([compiler, "-interaction=batchmode", "-halt-on-error", f"{name}.tex"], cwd=BUILD, check=True)
    finished = pymupdf.open(BUILD / f"{name}.pdf")
    sizes = [s["size"] for b in finished[0].get_text("dict")["blocks"] if "lines" in b for line in b["lines"] for s in line["spans"]]
    assert max(sizes) < FONT_SIZE + 0.1, (name, max(sizes))
    REPORT[name]["font_size_pt"] = FONT_SIZE
    REPORT[name]["max_font_size_bp"] = max(sizes)
    shutil.copyfile(BUILD / f"{name}.pdf", OUTPUT / f"{name}.pdf")


ONLY = set(ARGS.names) or {"noisy_channels", "cooling", "gibbs_preparation"}

if "noisy_channels" in ONLY:
    styled = restyle("noisy_channels", {"4C72B0": "goldDark", "FF7F0E": "goldMid", "3B8D5A": "isostroke", "17BECF": "greenMid",
                                        "C44E52": "tnbluedark", "9467BD": "tnblue"})
    styled, channel_y, channel_extra = match_channel_panel_aspect(styled)
    styled = times_text("noisy_channels", styled, (0, 191.88), y_map=channel_y)
    legend, height = legend3()
    compose("noisy_channels", styled, 0, 191.88 + channel_extra, legend, height)

if "cooling" in ONLY:
    styled = restyle("cooling", {"DB6967": "goldMid", "A8202B": "goldDark", "66A9D1": "tnblue", "2D80B5": "blueMid", "105487": "tnbluedark"})
    styled = times_text("cooling", styled, (0, 230.4))
    legend, height = legend4()
    compose("cooling", styled, 0, 230.4, legend, height)

if "gibbs_preparation" in ONLY:
    styled = restyle("gibbs_preparation", {"4C72B0": "goldstroke", "3B8D5A": "isostroke", "C44E52": "tnbluedark"})
    styled = times_text("gibbs_preparation", styled, (33, 309.6))
    legend, height = legend5(pymupdf.open(styled)[0].rect.width)
    # Remove 12 bp of empty space between panels without scaling either panel.
    compose("gibbs_preparation", styled, 33, 309.6, legend, height,
            legend_on_top=True, gap_cut=(151, 163))

(BUILD / "verification.json").write_text(json.dumps(REPORT, indent=2))
print(json.dumps({"build": str(BUILD), "verification": REPORT}, indent=2))
