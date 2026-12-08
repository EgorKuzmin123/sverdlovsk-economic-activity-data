"""Оформление полного отчёта: A4, оглавление, таблицы и встроенные рисунки.

PDF создаётся PyMuPDF, DOCX — стандартным пакетом OOXML. Обе версии
используют один Markdown-источник и один набор иллюстраций.
"""

from __future__ import annotations

import base64
import html
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import fitz


@dataclass
class Block:
    kind: str
    text: str = ""
    level: int = 0
    rows: list[list[str]] | None = None
    path: Path | None = None
    anchor: str = ""


def parse_markdown(source: Path) -> list[Block]:
    lines = source.read_text(encoding="utf-8").splitlines()
    blocks: list[Block] = []
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if line.startswith("<!--"):
            index += 1
            continue
        if line.startswith("```"):
            code = []
            index += 1
            while index < len(lines) and not lines[index].startswith("```"):
                code.append(lines[index])
                index += 1
            blocks.append(Block("code", "\n".join(code)))
            index += 1
            continue
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            blocks.append(Block("heading", line[level:].strip(), level, anchor=f"heading{len(blocks):04d}"))
        elif line.startswith("!["):
            match = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", line)
            if not match:
                raise ValueError(f"Некорректная ссылка на рисунок: {line}")
            path = (source.parent / match[2]).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            blocks.append(Block("figure", match[1], path=path))
        elif line.startswith("|"):
            rows = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                raw = lines[index].strip().strip("|")
                if not re.fullmatch(r"[\s:|\-]+", raw):
                    rows.append([cell.strip() for cell in raw.split("|")])
                index += 1
            if rows and any(len(row) != len(rows[0]) for row in rows):
                raise ValueError(f"Разное число столбцов в таблице около строки {index}")
            blocks.append(Block("table", rows=rows))
            continue
        elif line.startswith("> Таблица"):
            blocks.append(Block("table_caption", line[2:]))
        elif line.startswith("> Формула"):
            blocks.append(Block("formula", line[2:]))
        elif line.startswith("- "):
            blocks.append(Block("bullet", line[2:]))
        else:
            blocks.append(Block("paragraph", line))
        index += 1
    return blocks


def plain(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
    return text.replace("**", "").replace("`", "")


def inline(text: str) -> str:
    result = html.escape(text)
    result = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', result)
    result = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", result)
    result = re.sub(r"`([^`]+)`", r'<span class="technical">\1</span>', result)
    # Разрешить перенос длинных адресов и идентификаторов в печатной версии.
    result = re.sub(r"(?<![<\w])([a-f0-9]{32,})(?!\w)", lambda m: "&#8203;".join(m[0][i:i + 16] for i in range(0, len(m[0]), 16)), result)
    return result


def _font_files() -> dict[str, Path]:
    windows = Path("C:/Windows/Fonts")
    fonts = {"roman": windows / "times.ttf", "bold": windows / "timesbd.ttf", "italic": windows / "timesi.ttf"}
    if all(path.exists() for path in fonts.values()):
        return fonts
    import matplotlib
    root = Path(matplotlib.get_data_path()) / "fonts/ttf"
    return {"roman": root / "DejaVuSerif.ttf", "bold": root / "DejaVuSerif-Bold.ttf", "italic": root / "DejaVuSerif-Italic.ttf"}


CSS = """
@font-face {font-family:Report;src:url(assets/fonts/roman.ttf)}
@font-face {font-family:Report;src:url(assets/fonts/bold.ttf);font-weight:bold}
@font-face {font-family:Report;src:url(assets/fonts/italic.ttf);font-style:italic}
body {font-family:Report;font-size:14pt;line-height:1.45;color:#111}
p {text-align:justify;text-indent:35.4pt;margin:0 0 7pt 0;orphans:2;widows:2}
h1 {font-size:14pt;text-align:center;line-height:1.3;margin:0 0 20pt 0;page-break-after:avoid}
h2 {font-size:14pt;text-align:left;line-height:1.3;margin:17pt 0 10pt 0;page-break-after:avoid}
h3 {font-size:14pt;line-height:1.3;margin:13pt 0 7pt 0;page-break-after:avoid}
a {color:#111;text-decoration:none} .technical {font-size:12pt}
.figure {text-align:center;page-break-inside:avoid;margin:12pt 0 13pt 0}
.figure p {text-align:center;text-indent:0;font-size:12pt;line-height:1.2;margin-top:7pt}
.table-caption {text-indent:0;text-align:left;font-size:12pt;line-height:1.2;margin:10pt 0 7pt;page-break-after:avoid}
table {width:100%;border-collapse:collapse;margin-bottom:12pt;font-size:11pt;line-height:1.18}
td,th {border:0.5pt solid #888;padding:5pt;vertical-align:top;text-align:left}
th {background:#f1f1f1;font-weight:bold} tr {page-break-inside:avoid}
.bullet {text-indent:0;margin-left:17pt} .formula {text-indent:0;text-align:center;font-size:12pt;line-height:1.4;margin:12pt 0}
pre {font-family:Report;font-size:10pt;line-height:1.2;white-space:pre-wrap;background:#f4f4f4;padding:8pt;page-break-inside:avoid}
.cover p {text-indent:0;text-align:center;line-height:1.4}
.toc-title {text-align:center;font-size:14pt;font-weight:bold;margin-bottom:14pt}
.toc {font-size:12pt;line-height:1.3} .toc table {font-size:12pt;line-height:1.3}
.toc td {border:0;padding:2pt 0;vertical-align:bottom} .toc td.num {text-align:right;width:25pt}
"""


def image_size(path: Path) -> tuple[float, float]:
    with fitz.open(path) as image:
        rect = image[0].rect
    width = 456.0
    height = width * rect.height / rect.width
    if height > 390:
        width *= 390 / height
        height = 390
    return width, height


def check_pdf_content(path: Path, blocks: list[Block]) -> dict[str, int]:
    """Не принимать PDF, если движок потерял текст или рисунок при верстке."""
    canonical = lambda text: re.sub(r"[^a-zа-яё0-9]", "", text.lower())
    with fitz.open(path) as document:
        body = "".join(
            block[4] for page in document
            for block in page.get_text("blocks") if block[1] < page.rect.height - 50
        )
        content = canonical(body)
        missing = []
        for block in blocks:
            if block.kind in {"paragraph", "heading", "bullet", "table_caption", "formula", "code"}:
                key = canonical(plain(block.text))
                if key and key not in content:
                    missing.append(block.text[:100])
        images = sum(len(page.get_image_info()) for page in document)
        expected = sum(block.kind == "figure" for block in blocks)
        if missing or images != expected:
            raise ValueError(f"Неполный PDF: потеряно текстовых блоков {len(missing)}, рисунков {images}/{expected}; {missing[:6]}")
    return {"checked_text_blocks": sum(block.kind not in {"figure", "table"} for block in blocks), "checked_images": images}


def render_html(blocks: list[Block], root: Path, *, embedded: bool = False) -> str:
    output = []
    compact_table = False
    for block in blocks:
        text = inline(block.text)
        if block.kind == "heading":
            output.append(f'<h{block.level} id="{block.anchor}">{text}</h{block.level}>')
        elif block.kind == "figure":
            assert block.path
            width, height = image_size(block.path)
            src = "data:image/png;base64," + base64.b64encode(block.path.read_bytes()).decode() if embedded else block.path.relative_to(root).as_posix()
            output.append(f'<div class="figure"><img src="{src}" style="width:{width:.2f}pt;height:{height:.2f}pt"/><p>{text}</p></div>')
        elif block.kind == "table":
            rows = block.rows or []
            compact_table = len(rows) <= 10
            if compact_table:
                output.append('<div style="page-break-inside:avoid">')
            output.append("<table>")
            for index, row in enumerate(rows):
                tag = "th" if index == 0 else "td"
                if index == 0:
                    output.append("<thead>")
                elif index == 1:
                    output.append("<tbody>")
                output.append("<tr>" + "".join(f"<{tag}>{inline(cell)}</{tag}>" for cell in row) + "</tr>")
                if index == 0:
                    output.append("</thead>")
            output.append("</tbody></table>")
            if compact_table:
                output.append("</div>")
        elif block.kind == "code":
            output.append("<pre>" + html.escape(block.text) + "</pre>")
        else:
            cls = {"bullet": "bullet", "table_caption": "table-caption", "formula": "formula"}.get(block.kind, "")
            output.append(f'<p class="{cls}">{"• " if block.kind == "bullet" else ""}{text}</p>')
    return "".join(output)


def cover_html(metadata: dict[str, str]) -> str:
    return f'''<div class="cover"><p>Санкт-Петербургский государственный университет</p>
    <p>Кафедра математической теории экономических решений</p>
    <p style="margin-top:90pt;font-weight:bold">ОТЧЁТ ПО ПРОЕКТУ</p>
    <p style="margin-top:18pt;font-weight:bold">{html.escape(metadata['title'])}</p>
    <p style="margin-top:25pt">Регион исследования: Свердловская область</p>
    <p style="margin-top:75pt;text-align:left">Выполнил: ______________________________</p>
    <p style="text-align:left">Группа: _________________________________</p>
    <p style="margin-top:18pt;text-align:left">Научный руководитель: профессор,<br/>д.ф.-м.н. А. Ю. Крылатов</p>
    <p style="margin-top:85pt">Санкт-Петербург<br/>{metadata['year']}</p></div>'''


def export_academic(source: Path, metadata: dict[str, str]) -> dict[str, Any]:
    import shutil

    root = source.parent
    fonts = _font_files()
    font_dir = root / "assets/fonts"
    font_dir.mkdir(parents=True, exist_ok=True)
    for key, path in fonts.items():
        shutil.copyfile(path, font_dir / f"{key}.ttf")
    blocks = parse_markdown(source)
    sections: list[list[Block]] = []
    for block in blocks:
        if block.kind == "heading" and block.level == 1:
            sections.append([])
        if not sections:
            sections.append([])
        sections[-1].append(block)
    mediabox = fitz.paper_rect("a4")
    area = fitz.Rect(85.04, 56.7, mediabox.width - 42.52, mediabox.height - 56.7)
    archive = fitz.Archive(str(root))
    heading_pages: dict[str, int] = {}
    offset = 0
    with tempfile.TemporaryDirectory(dir=root, prefix="layout_", ignore_cleanup_errors=True) as temp:
        temp_root = Path(temp)
        body_path = temp_root / "body.pdf"
        writer = fitz.DocumentWriter(str(body_path))
        for section in sections:
            story = fitz.Story(html=render_html(section, root), user_css=CSS, archive=archive)
            pages = [0]
            def rectfn(number: int, filled: Any) -> tuple[Any, Any, Any]:
                pages[0] = max(pages[0], number + 1)
                return mediabox, area, None
            def position(position: Any) -> None:
                if position.id and position.id.startswith("heading") and position.open_close & 1:
                    heading_pages.setdefault(position.id, offset + position.page_num)
            story.write(writer, rectfn, positionfn=position)
            offset += pages[0]
        writer.close()
        del writer
        cover_path = temp_root / "cover.pdf"
        cover_writer = fitz.DocumentWriter(str(cover_path))
        fitz.Story(html=cover_html(metadata), user_css=CSS, archive=archive).write(cover_writer, lambda n, r: (mediabox, area, None))
        cover_writer.close()
        del cover_writer
        toc_count = 2
        entries = [block for block in blocks if block.kind == "heading" and block.level <= 2]
        for iteration in range(4):
            toc_path = temp_root / f"toc{iteration}.pdf"
            toc_rows = []
            for block in entries:
                page = heading_pages[block.anchor] + 1 + toc_count
                toc_rows.append(f'<tr><td style="padding-left:{0 if block.level == 1 else 16}pt">{inline(block.text)}</td><td class="num">{page}</td></tr>')
            toc_html = '<div class="toc"><p class="toc-title">СОДЕРЖАНИЕ</p><table>' + "".join(toc_rows) + "</table></div>"
            toc_writer = fitz.DocumentWriter(str(toc_path))
            fitz.Story(html=toc_html, user_css=CSS, archive=archive).write(toc_writer, lambda n, r: (mediabox, area, None))
            toc_writer.close()
            del toc_writer
            with fitz.open(toc_path) as toc:
                actual = len(toc)
            if actual == toc_count:
                break
            toc_count = actual
        document = fitz.open()
        for path in (cover_path, toc_path, body_path):
            with fitz.open(path) as part:
                document.insert_pdf(part)
        toc_entries = [[block.level, plain(block.text), heading_pages[block.anchor] + 1 + toc_count] for block in entries]
        document.set_toc(toc_entries)
        for index, page in enumerate(document):
            if index:
                page.insert_font(fontname="ReportPage", fontfile=str(font_dir / "roman.ttf"))
                page.insert_text(fitz.Point(mediabox.width / 2 - 6, mediabox.height - 30), str(index + 1), fontname="ReportPage", fontsize=12)
        document.set_metadata({"title": metadata["title"], "author": "", "subject": "Отчёт по проекту. Свердловская область", "keywords": "OpenStreetMap, рынок труда, ETL, каталогизация, пространственные данные"})
        pdf = source.with_suffix(".pdf")
        document.save(pdf, garbage=4, deflate=True)
        page_count = len(document)
        document.close()
        content_check = check_pdf_content(pdf, blocks)
    web_css = CSS + "body{max-width:840px;margin:35px auto;padding:30px;background:white}h1{margin-top:40px}img{max-width:100%;height:auto!important}"
    source.with_suffix(".html").write_text('<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Полный отчёт</title><style>' + web_css + "</style></head><body>" + cover_html(metadata) + toc_html + render_html(blocks, root, embedded=True) + "</body></html>", encoding="utf-8")
    docx = _write_docx(source, blocks, metadata, toc_entries)
    result = {"pdf": str(pdf), "docx": str(docx), "pages": page_count, "headings": toc_entries, "figures": sum(block.kind == "figure" for block in blocks), "tables": sum(block.kind == "table" for block in blocks), "words": len(plain(source.read_text(encoding="utf-8")).split()), "content_check": content_check}
    source.with_suffix(".layout.json").write_text(__import__("json").dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _write_docx(source: Path, blocks: list[Block], metadata: dict[str, str], toc: list[list[Any]]) -> Path:
    W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    package_path = source.with_suffix(".docx")
    parts: list[str] = []
    images: dict[str, bytes] = {}
    relations = ['<Relationship Id="styles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>', '<Relationship Id="settings" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>', '<Relationship Id="footer" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>']

    def paragraph(text: str, style: str = "Normal", *, props: str = "", bookmark: tuple[str, int] | None = None) -> str:
        start = f'<w:bookmarkStart w:id="{bookmark[1]}" w:name="{bookmark[0]}"/>' if bookmark else ""
        end = f'<w:bookmarkEnd w:id="{bookmark[1]}"/>' if bookmark else ""
        clean = plain(text)
        runs = []
        for index, line in enumerate(clean.splitlines()):
            if index:
                runs.append("<w:r><w:br/></w:r>")
            runs.append('<w:r><w:t xml:space="preserve">' + escape(line) + "</w:t></w:r>")
        return f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{props}</w:pPr>{start}{"".join(runs)}{end}</w:p>'

    center = '<w:jc w:val="center"/><w:ind w:firstLine="0"/>'
    parts.extend([
        paragraph("Санкт-Петербургский государственный университет", "Cover", props=center),
        paragraph("Кафедра математической теории экономических решений", "Cover", props=center),
        paragraph("ОТЧЁТ ПО ПРОЕКТУ", "Title", props='<w:spacing w:before="1500" w:after="300"/>' + center),
        paragraph(metadata["title"], "Title", props=center),
        paragraph("Регион исследования: Свердловская область", "Cover", props='<w:spacing w:before="500"/>' + center),
        paragraph("Выполнил: ______________________________\nГруппа: _________________________________", "Cover", props='<w:spacing w:before="1400"/><w:ind w:firstLine="0"/>'),
        paragraph("Научный руководитель: профессор,\nд.ф.-м.н. А. Ю. Крылатов", "Cover", props='<w:spacing w:before="300"/><w:ind w:firstLine="0"/>'),
        paragraph("Санкт-Петербург\n" + metadata["year"], "Cover", props='<w:spacing w:before="1300"/>' + center),
        paragraph("СОДЕРЖАНИЕ", "Heading1"),
        '<w:p><w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r><w:r><w:instrText xml:space="preserve"> TOC \\o "1-2" \\h \\z \\u </w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r></w:p>',
    ])
    for level, title, page in toc:
        parts.append(paragraph(f"{title}  …  {page}", "TOC1" if level == 1 else "TOC2"))
    parts.append('<w:p><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>')
    for block_index, block in enumerate(blocks):
        if block.kind == "heading":
            parts.append(paragraph(block.text, f"Heading{min(block.level, 3)}", bookmark=(block.anchor, block_index + 1)))
        elif block.kind == "figure":
            assert block.path
            image_index = len(images) + 1
            image_name, relation = f"image{image_index}.png", f"image{image_index}"
            images[image_name] = block.path.read_bytes()
            relations.append(f'<Relationship Id="{relation}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{image_name}"/>')
            width, height = image_size(block.path)
            cx, cy = int(width * 12700), int(height * 12700)
            drawing = f'''<w:p><w:pPr><w:jc w:val="center"/><w:ind w:firstLine="0"/><w:keepNext/></w:pPr><w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{image_index}" name="{image_name}" descr="{escape(block.text, {chr(34): '&quot;'})}"/><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic><pic:nvPicPr><pic:cNvPr id="0" name="{image_name}"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="{relation}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'''
            parts.extend([drawing, paragraph(block.text, "Caption")])
        elif block.kind == "table":
            rows = block.rows or []
            count = len(rows[0])
            total = 9355
            fractions = [0.43] + [0.57 / (count - 1)] * (count - 1) if count > 1 else [1.0]
            widths = [int(total * part) for part in fractions]
            table = [f'<w:tbl><w:tblPr><w:tblW w:w="{total}" w:type="dxa"/><w:tblLayout w:type="fixed"/><w:tblBorders>' + "".join(f'<w:{name} w:val="single" w:sz="4" w:color="888888"/>' for name in ("top", "left", "bottom", "right", "insideH", "insideV")) + '</w:tblBorders></w:tblPr><w:tblGrid>' + "".join(f'<w:gridCol w:w="{width}"/>' for width in widths) + "</w:tblGrid>"]
            for row_index, row in enumerate(rows):
                table.append('<w:tr><w:trPr><w:cantSplit/>' + ('<w:tblHeader/>' if not row_index else "") + "</w:trPr>")
                for col, cell in enumerate(row):
                    shade = '<w:shd w:fill="F1F1F1"/>' if not row_index else ""
                    table.append(f'<w:tc><w:tcPr><w:tcW w:w="{widths[col]}" w:type="dxa"/>{shade}</w:tcPr>' + paragraph(cell, "TableHead" if not row_index else "TableText") + "</w:tc>")
                table.append("</w:tr>")
            table.append("</w:tbl>")
            parts.extend(table)
            parts.append(paragraph("", "TableText"))
        else:
            style = {"table_caption": "TableCaption", "code": "Code", "formula": "Formula", "bullet": "Bullet"}.get(block.kind, "Normal")
            parts.append(paragraph(("• " if block.kind == "bullet" else "") + block.text, style))

    section = '<w:sectPr><w:footerReference w:type="default" r:id="footer"/><w:titlePg/><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1134" w:right="850" w:bottom="1134" w:left="1701" w:header="500" w:footer="500"/></w:sectPr>'
    namespaces = f'xmlns:w="{W}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"'
    xml_header = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    defaults = '<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/><w:sz w:val="28"/><w:lang w:val="ru-RU"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:jc w:val="both"/><w:spacing w:after="80" w:line="360" w:lineRule="auto"/><w:ind w:firstLine="709"/><w:widowControl/></w:pPr></w:pPrDefault></w:docDefaults>'
    styles = [f'<w:styles xmlns:w="{W}">{defaults}']
    style_specs = {
        "Normal": (28, False, False, "both", ""),
        "Cover": (28, False, False, "left", '<w:ind w:firstLine="0"/>'),
        "Title": (30, True, False, "center", '<w:ind w:firstLine="0"/>'),
        "Heading1": (28, True, False, "center", '<w:pageBreakBefore/><w:keepNext/><w:outlineLvl w:val="0"/><w:spacing w:before="0" w:after="350"/><w:ind w:firstLine="0"/>'),
        "Heading2": (28, True, False, "left", '<w:keepNext/><w:outlineLvl w:val="1"/><w:spacing w:before="250" w:after="140"/><w:ind w:firstLine="0"/>'),
        "Heading3": (28, True, False, "left", '<w:keepNext/><w:outlineLvl w:val="2"/><w:ind w:firstLine="0"/>'),
        "Caption": (24, False, True, "center", '<w:ind w:firstLine="0"/><w:spacing w:after="180" w:line="270"/>'),
        "TableCaption": (24, False, False, "left", '<w:keepNext/><w:ind w:firstLine="0"/>'),
        "TableText": (21, False, False, "left", '<w:ind w:firstLine="0"/><w:spacing w:after="50" w:line="250"/>'),
        "TableHead": (21, True, False, "left", '<w:ind w:firstLine="0"/><w:spacing w:after="50" w:line="250"/>'),
        "Code": (20, False, False, "left", '<w:ind w:firstLine="0"/><w:spacing w:line="240"/><w:shd w:fill="F4F4F4"/>'),
        "Formula": (24, False, False, "center", '<w:ind w:firstLine="0"/>'),
        "Bullet": (28, False, False, "both", '<w:ind w:firstLine="0" w:left="350"/>'),
        "TOC1": (24, False, False, "left", '<w:ind w:firstLine="0"/><w:spacing w:after="50" w:line="270"/>'),
        "TOC2": (24, False, False, "left", '<w:ind w:firstLine="0" w:left="300"/><w:spacing w:after="50" w:line="270"/>'),
    }
    for name, (size, bold, italic, align, props) in style_specs.items():
        display = {"Heading1": "heading 1", "Heading2": "heading 2", "Heading3": "heading 3"}.get(name, name)
        styles.append(f'<w:style w:type="paragraph" w:styleId="{name}"' + (' w:default="1"' if name == "Normal" else "") + f'><w:name w:val="{display}"/><w:pPr><w:jc w:val="{align}"/>{props}</w:pPr><w:rPr><w:sz w:val="{size}"/>{"<w:b/>" if bold else ""}{"<w:i/>" if italic else ""}</w:rPr></w:style>')
    styles.append("</w:styles>")
    with zipfile.ZipFile(package_path, "w", zipfile.ZIP_DEFLATED) as package:
        overrides = {"document": "document.main", "styles": "styles", "settings": "settings", "footer1": "footer"}
        content = '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'
        content += "".join(f'<Override PartName="/word/{name}.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.{kind}+xml"/>' for name, kind in overrides.items()) + "</Types>"
        package.writestr("[Content_Types].xml", xml_header + content)
        package.writestr("_rels/.rels", xml_header + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="document" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
        package.writestr("word/document.xml", xml_header + f'<w:document {namespaces}><w:body>' + "".join(parts) + section + "</w:body></w:document>")
        package.writestr("word/styles.xml", xml_header + "".join(styles))
        package.writestr("word/settings.xml", xml_header + f'<w:settings xmlns:w="{W}"><w:updateFields w:val="true"/><w:defaultTabStop w:val="708"/></w:settings>')
        package.writestr("word/_rels/document.xml.rels", xml_header + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + "".join(relations) + "</Relationships>")
        package.writestr("word/footer1.xml", xml_header + f'<w:ftr xmlns:w="{W}"><w:p><w:pPr><w:jc w:val="center"/><w:ind w:firstLine="0"/></w:pPr><w:r><w:rPr><w:sz w:val="24"/></w:rPr><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>2</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>')
        for name, image in images.items():
            package.writestr("word/media/" + name, image)
    return package_path
