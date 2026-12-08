"""Каталогизация результатов и краткий отчёт, сформированный из текущих таблиц."""

from __future__ import annotations

import json
import logging
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping
from xml.sax.saxutils import escape

import pandas as pd

ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger(__name__)


def json_ready(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if hasattr(value, "item"):
        value = value.item()
    if value is None or value is pd.NA or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(json_ready(payload), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _number(value: Any, digits: int = 0) -> str:
    if value is None or pd.isna(value):
        return "нет данных"
    return f"{float(value):,.{digits}f}".replace(",", " ").replace(".", ",")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_results(artifacts: Any, processed_dir: Path, output_dir: Path, *, matching_stats: dict[str, Any], quality: dict[str, Any], offline: bool) -> Path:
    report_dir = output_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    summary = artifacts.summary
    vacancies, infrastructure = artifacts.vacancies, artifacts.infrastructure
    manifest = _read_json(ROOT / "data/raw/trudvsem/manifest.json")
    uses_dump = "source" in vacancies and vacancies.source.eq("trudvsem_dump").any()
    source_url = manifest.get("source_url", "") if uses_dump else ""
    date_match = re.search(r"data-(\d{4})(\d{2})(\d{2})T", source_url)
    snapshot = "-".join(date_match.groups()) if date_match else "не установлена"
    bank_mask = infrastructure.object_type.isin(["bank", "atm"]) if not infrastructure.empty else pd.Series(False, index=infrastructure.index)
    banks = infrastructure.loc[bank_mask]
    verified = int(banks.get("verified", pd.Series(False, index=banks.index)).fillna(False).sum())
    diagnostics = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "region": artifacts.region.key, "offline": offline, "snapshot_date": snapshot,
        "source_url": source_url or None, "vacancies": quality, "matching": matching_stats,
        "banks": {"objects": len(banks), "names_matched": verified, "status": banks.verification_status.value_counts().to_dict() if "verification_status" in banks else {}},
        "infrastructure": {"rows": len(infrastructure), "address_available": int(infrastructure.address.notna().sum()) if "address" in infrastructure else 0},
    }
    osm_meta = _read_json(processed_dir / "infrastructure_pbf.meta.json")
    diagnostics["infrastructure"]["source_metadata"] = osm_meta
    diagnostics["infrastructure"]["city_methods"] = infrastructure.city_method.value_counts().to_dict() if "city_method" in infrastructure else {}
    _write_json(processed_dir / "quality_report.json", diagnostics)
    stats = {"summary": summary, "quality": diagnostics}
    for name, value in artifacts.statistics.items():
        if isinstance(value, pd.DataFrame):
            stats[name] = value.to_dict("records")
    _write_json(processed_dir / "report_stats.json", stats)

    cards = json.loads((ROOT / "source_catalog.json").read_text(encoding="utf-8"))["sources"]
    sources = vacancies.source.value_counts().to_dict() if "source" in vacancies else {}
    infra_sources = infrastructure.source.value_counts().to_dict() if "source" in infrastructure else {}
    sources.update(infra_sources)
    sources["cbr"] = len(artifacts.cbr) if artifacts.parser != "demo" else 0
    sources["osm"] = sum(infra_sources.get(key, 0) for key in ("overpass", "osm_api"))
    for card in cards:
        card["region"] = artifacts.region.name
        card["rows_used"] = int(sources.get(card["id"], 0))
        card["status"] = "used_in_run" if card["rows_used"] else "implemented_not_used" if card["implementation"] == "implemented" else card["implementation"]
        if card["id"] == "trudvsem_dump" and uses_dump:
            card["snapshot_date"] = snapshot
            card["snapshot_url"] = source_url
            card["sha256"] = manifest.get("dump_sha256")
        if card["id"] == "geofabrik_pbf" and card["rows_used"]:
            card["snapshot_date"] = osm_meta.get("replication_timestamp")
            card["snapshot_url"] = osm_meta.get("source_url")
        artifact = processed_dir / card["artifact"] if card["artifact"] else None
        card["local_path"] = str(artifact) if card["rows_used"] and artifact else None
        card["local_bytes"] = artifact.stat().st_size if card["rows_used"] and artifact and artifact.exists() else None
    _write_json(processed_dir / "source_catalog.json", {"generated_at": diagnostics["generated_at"], "sources": cards})
    pd.DataFrame(cards).to_csv(processed_dir / "source_catalog.csv", index=False, encoding="utf-8-sig")
    catalog_lines = ["# Каталог источников", "", "Статус относится к текущему прогону. Кандидаты ещё не подключены и не проверены.", ""]
    for card in cards:
        catalog_lines.extend([f"## {card['title']}", "", f"Статус: {card['status']}. Записей в прогоне: {card['rows_used']}.", "", f"Источник: {card.get('snapshot_url') or card['url'] or 'требуется отбор конкретных источников'}", "", f"Домен: {card['domain']}. Формат: {card['format']}. География: {card['spatial_resolution']}.", "", f"Поля: {card['fields']}.", "", f"Обновление: {card['refresh']}. Ограничения: {card['limitations']}.", "", f"Условия использования: {card['terms']}.", ""])
    (report_dir / "source_catalog.md").write_text("\n".join(catalog_lines), encoding="utf-8")

    by_category = artifacts.statistics.get("by_category", pd.DataFrame())
    categories = "; ".join(f"{row.category} — {_number(row.count)}" for row in by_category.head(3).itertuples())
    types = infrastructure.object_type.value_counts().to_dict() if not infrastructure.empty else {}
    source_description = "Вакансии получены из официального XML-дампа «Работы России», инфраструктура — из регионального PBF-дампа OpenStreetMap" if uses_dump and infra_sources.get("geofabrik_pbf") else "Фактически использованные источники и их объёмы указаны в каталоге текущего прогона"
    text = f"""# Краткий отчёт по проекту

**Сбор пространственных данных об экономической активности: {artifacts.region.name}.**
Дата подготовки: {diagnostics['generated_at'][:10]}. Снимок вакансий: {snapshot}.
Режим: {'пересборка из локальных файлов без сети' if offline else 'сбор / переиспользование файлов согласно настройкам'}.

## Цель и выполненная работа

Разработан инструмент автоматизированного сбора и структурирования открытых данных об экономике региона. В соответствии с постановкой А. Ю. Крылатова основной результат — данные с географической привязкой, пригодные для дальнейшего анализа рынков труда, денег и услуг.

{source_description}. Банковские названия сопоставляются со справочником Банка России. Сохраняются исходные файлы, обработанные таблицы, каталог источников и диагностика качества. В этом прогоне построено графиков: {len(artifacts.charts)}; карта: {'построена' if artifacts.map_path else 'построение пропущено'}. HeadHunter реализован; использование источников отражено в каталоге.

## Результаты текущего прогона

| Показатель | Значение |
|---|---:|
| Объявлений / уникальных ID | {_number(len(vacancies))} / {_number(vacancies.id.nunique())} |
| Различных названий должностей / работодателей | {_number(summary.get('unique_professions'))} / {_number(summary.get('unique_employers'))} |
| Заявленных мест в объявлениях | {_number(quality.get('declared_work_places'))} |
| Записей с пригодной для расчёта зарплатой | {_number(quality['salary_available'])} |
| Средняя / медианная предлагаемая зарплата, руб. | {_number(summary.get('avg_salary_total'))} / {_number(summary.get('median_salary_total'))} |
| Объектов инфраструктуры OSM | {_number(len(infrastructure))} |
| Вероятных связок «вакансия — объект» | {_number(summary.get('total_matched'))} |
| Уникальных вакансий с вероятной связью | {_number(summary.get('matched_vacancy_count'))} ({_number(summary.get('coverage_pct'), 2)} %) |
| Банковских объектов с сопоставленным названием | {_number(verified)} из {_number(len(banks))} |

Состав слоя OSM: магазины — {types.get('retail', 0)}, банкоматы — {types.get('atm', 0)}, салоны и услуги — {types.get('beauty', 0)}, банки — {types.get('bank', 0)}, производства — {types.get('industry', 0)}. Наиболее представленные категории объявлений: {categories or 'нет данных'}.

<!--pagebreak-->

## Улучшения и ограничения

Исправлена обработка зарплат: нулевая граница считается отсутствующей, используется положительная граница либо среднее двух границ; некорректные вилки исключаются из зарплатных расчётов. Сырые значения сохраняются. Добавлены число заявленных мест, график и тип занятости, дата изменения и статус объявления.

Все близкие объекты сохраняются в отдельной таблице кандидатов. В статистику объектов включаются только вероятные связи с совпадением работодателя и адресом, содержащим номер; лимит — три объекта на вакансию. Принадлежность работодателю остаётся предположением, ручная проверка точности ещё не проведена. Устранены выявленные ложные сопоставления банков с короткими общими названиями. Совпадение названия банка не подтверждает действующий статус или адрес отделения.

Полнота выгрузки относится к выбранному снимку портала, а слой OSM — к выбранным тегам. Объявление не равно одному рабочему месту; сумма заявленных мест не равна фактической занятости. Координаты и названия источников могут быть неточными. Нет надёжных данных о выручке, ценах услуг и мощностях для оценки ёмкости территории. Снижение покрытия после ужесточения связывания не является измерением точности: для этого нужна размеченная выборка.

## Следующий этап и воспроизведение

Приоритет — ручная проверка выборки связок и оценка их точности, затем объединение с конкретными наборами ФНС и Росстата. Региональные отчёты и Telegram-каналы внесены в каталог как направления поиска; их фактический сбор пока не выполнен.

Пересборка сохранённого снимка: `python main.py --parser trudvsem --full --offline --force --no-geocode`.
Артефакты: `data/processed/quality_report.json`, `source_catalog.csv`, `match_candidates.csv`, `matched.csv`; карта — `output/maps/{artifacts.region.key}_map.html`, графики — `output/charts/`.

Источники: Работа России (opendata.trudvsem.ru), OpenStreetMap / Geofabrik (© OpenStreetMap contributors, ODbL), Банк России (cbr.ru). Точная ссылка и контрольная сумма снимка сохранены в каталоге и манифесте. Кандидатные источники в итоговые числа не включены.
"""
    report = report_dir / "brief_report.md"
    report.write_text(text, encoding="utf-8")
    (report_dir / "report.md").write_text(text, encoding="utf-8")
    try:
        import shutil

        docx_path, pdf_path = export_documents(report)
        year = diagnostics["generated_at"][:4]
        for path in (docx_path, pdf_path):
            shutil.copyfile(path, report_dir / f"report_{artifacts.region.key}_{year}{path.suffix}")
    except ImportError:
        LOGGER.warning("Для PDF/DOCX установите зависимости из requirements.txt; Markdown сохранён")
    return report


def export_documents(source: Path) -> tuple[Path, Path]:
    """Небольшой документ A4 с кириллицей: одинаковый текст в PDF и DOCX."""
    import zipfile
    import fitz
    import matplotlib

    font_dir = Path(matplotlib.get_data_path()) / "fonts/ttf"
    html_parts, word_parts = [], []
    lines = source.read_text(encoding="utf-8").splitlines()
    clean = lambda value: value.replace("**", "").replace("`", "")
    def word_paragraph(text: str, style: str = "Normal") -> str:
        return f'<w:p><w:pPr><w:pStyle w:val="{style}"/></w:pPr><w:r><w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if line == "<!--pagebreak-->":
            html_parts.append(line)
            word_parts.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')
            index += 1
            continue
        if line.startswith("|"):
            rows = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                raw = lines[index].strip().strip("|")
                if not re.fullmatch(r"[\s:|\-]+", raw):
                    rows.append([clean(cell.strip()) for cell in raw.split("|")])
                index += 1
            if rows:
                html_parts.append("<table>" + "".join("<tr>" + "".join(f'<{"th" if row_index == 0 else "td"}>{escape(value)}</{"th" if row_index == 0 else "td"}>' for value in row) + "</tr>" for row_index, row in enumerate(rows)) + "</table>")
                word_rows = []
                for row_index, row in enumerate(rows):
                    cells = []
                    for value in row:
                        shade = '<w:shd w:fill="E8EEF5"/>' if row_index == 0 else ""
                        cells.append(f'<w:tc><w:tcPr>{shade}</w:tcPr>{word_paragraph(value)}</w:tc>')
                    repeat = '<w:trPr><w:tblHeader/></w:trPr>' if row_index == 0 else ""
                    word_rows.append("<w:tr>" + repeat + "".join(cells) + "</w:tr>")
                word_parts.append('<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/><w:tblBorders><w:bottom w:val="single" w:sz="4" w:color="DDDDDD"/><w:insideH w:val="single" w:sz="4" w:color="DDDDDD"/></w:tblBorders></w:tblPr>' + "".join(word_rows) + "</w:tbl>")
            continue
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            text = clean(line.lstrip("# "))
            html_parts.append(f"<h{min(level, 3)}>{escape(text)}</h{min(level, 3)}>")
            word_parts.append(word_paragraph(text, "Title" if level == 1 else "Heading1"))
        elif line:
            word_parts.append(word_paragraph(clean(line)))
            html_parts.append(f"<p>{escape(clean(line))}</p>")
        index += 1
    docx_path, pdf_path = source.with_suffix(".docx"), source.with_suffix(".pdf")
    css = """@font-face {font-family:Report;src:url(DejaVuSans.ttf)}
    @font-face {font-family:Report;src:url(DejaVuSans-Bold.ttf);font-weight:bold}
    body {font-family:Report;font-size:9pt;line-height:1.3;color:#222}
    h1 {font-size:16pt;color:#1f3864;margin-bottom:10pt}
    h2 {font-size:11pt;color:#1f3864;margin-top:10pt;margin-bottom:5pt;page-break-after:avoid}
    p {margin-top:0;margin-bottom:6pt} table {border-collapse:collapse;width:100%;font-size:9pt}
    td,th {border-bottom:0.5pt solid #ddd;padding:4pt;text-align:left} th {background:#e8eef5}
    """
    body = "".join(html_parts)
    html = "<html><head><meta charset=\"utf-8\"></head><body>" + body.replace("<!--pagebreak-->", '<div style="page-break-before:always"></div>') + "</body></html>"
    source.with_suffix(".html").write_text(html.replace("</head>", "<style>" + css.replace("font-family:Report", "font-family:Arial,sans-serif") + "</style></head>"), encoding="utf-8")
    page = fitz.paper_rect("a4")
    writer = fitz.DocumentWriter(str(pdf_path))
    try:
        for part in body.split("<!--pagebreak-->"):
            story = fitz.Story(html="<html><body>" + part + "</body></html>", user_css=css, archive=fitz.Archive(str(font_dir)))
            story.write(writer, lambda number, filled: (page, page + (44, 35, -44, -35), None))
    finally:
        writer.close()

    # DOCX — стандартный пакет OOXML, без дополнительного конвертера и Office.
    with zipfile.ZipFile(docx_path, "w", zipfile.ZIP_DEFLATED) as package:
        package.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/></Types>')
        package.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
        package.writestr("word/_rels/document.xml.rels", '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>')
        styles = '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:cs="Arial"/><w:sz w:val="20"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="100" w:line="260" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults><w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style><w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:pPr><w:keepNext/></w:pPr><w:rPr><w:b/><w:sz w:val="32"/><w:color w:val="1F3864"/></w:rPr></w:style><w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:pPr><w:keepNext/><w:spacing w:before="160" w:after="80"/></w:pPr><w:rPr><w:b/><w:sz w:val="24"/><w:color w:val="1F3864"/></w:rPr></w:style></w:styles>'
        package.writestr("word/styles.xml", '<?xml version="1.0" encoding="UTF-8"?>' + styles)
        package.writestr("word/document.xml", '<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>' + "".join(word_parts) + '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="900" w:right="1000" w:bottom="900" w:left="1000"/></w:sectPr></w:body></w:document>')
    return docx_path, pdf_path
