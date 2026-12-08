"""Регрессии ошибок, обнаруженных на реальном снимке Свердловской области."""

import json

import numpy as np
import pandas as pd
import pytest

from analyzers import BankAnalyzer, MatchingAnalyzer, StatisticsAnalyzer
from config import SVERDLOVSK
from data_quality import normalize_vacancies, salary_values
from visualizers import _salary_values, MapVisualizer


def test_zero_and_invalid_salary_bounds_are_not_wages():
    frame = pd.DataFrame({"salary_min": [120000, 0, 0, 90000, -1, 30000], "salary_max": [0, 80000, 0, 50000, np.inf, 50000]})
    values = salary_values(frame)
    assert values.iloc[[0, 1, 5]].tolist() == [120000, 80000, 40000]
    assert values.iloc[[2, 3, 4]].isna().all()
    pd.testing.assert_series_equal(values, _salary_values(frame))


def test_normalization_is_repeatable_and_preserves_source(vacancies_frame):
    frame = vacancies_frame.copy()
    frame.loc[0, ["salary_min", "salary_max"]] = [120000, 0]
    frame.loc[1, ["lat", "lon"]] = [44, 26]
    result = normalize_vacancies(frame, SVERDLOVSK)
    assert result.loc[0, "salary_max_raw"] == 0
    assert pd.isna(result.loc[0, "salary_max"])
    assert result.loc[0, "salary_value"] == 120000
    assert result.loc[1, "coordinate_status"] == "outside_region_bbox"
    assert len(result) == len(frame)
    pd.testing.assert_frame_equal(result, normalize_vacancies(result, SVERDLOVSK))


def test_bank_names_do_not_match_short_generic_names():
    analyzer = BankAnalyzer(['ЗАО "М БАНК"', 'ООО КБ "ГТ банк"', 'ПАО "Совкомбанк"', 'ПАО КБ "УБРиР"', 'Банк ГПБ (АО)'])
    assert analyzer._verify("Совкомбанк")[:2] == (True, 'ПАО "Совкомбанк"')
    assert analyzer._verify("Уральский банк реконструкции и развития")[:2] == (True, 'ПАО КБ "УБРиР"')
    assert analyzer._verify("Газпромбанк")[:2] == (True, 'Банк ГПБ (АО)')
    assert BankAnalyzer(['ЗАО "М БАНК"', 'ООО КБ "ГТ банк"'])._verify("Совкомбанк")[0] is False


def test_ambiguous_bank_names_are_not_marked_verified():
    verified, _, score = BankAnalyzer(['ПАО Сбербанк', 'АО Сбербанк'])._verify("Сбербанк")
    assert verified is False
    assert score == 1


def _vacancy(employer="Больница", address="Асбест, Больничный Городок, 7"):
    return pd.DataFrame([{"id": "doctor", "job_name": "Врач", "employer_name": employer, "address": address, "lat": 57.014, "lon": 61.461, "city": "Асбест", "category": "Медицина", "salary_min": 80000, "salary_max": 0}])


def test_nearby_salon_does_not_employ_hospital_doctor():
    objects = pd.DataFrame([{"name": "Николь", "lat": 57.014, "lon": 61.461, "address": "Асбест, 7", "object_type": "beauty", "osm_id": "node/1"}])
    analyzer = MatchingAnalyzer()
    assert analyzer.analyze({"vacancies": _vacancy(), "infrastructure": objects}).empty
    assert len(analyzer.candidates) == 1
    assert analyzer.candidates.match_basis.tolist() == ["proximity_only"]


def test_city_only_address_is_retained_as_candidate():
    objects = pd.DataFrame([{"name": "Ромашка", "lat": 57.014, "lon": 61.461, "address": "", "object_type": "retail"}])
    analyzer = MatchingAnalyzer()
    assert analyzer.analyze({"vacancies": _vacancy("Ромашка", "Город Асбест"), "infrastructure": objects}).empty
    assert analyzer.candidates.match_basis.tolist() == ["employer_and_locality"]


def test_limit_is_global_and_distinct_osm_ids_survive_statistics(tmp_path):
    objects = pd.DataFrame([{"name": "Ромашка", "lat": 57.014, "lon": 61.461, "address": "Асбест, Ленина, 1", "object_type": kind, "osm_id": f"node/{index}"} for index, kind in enumerate(["retail", "retail", "bank", "beauty", "industry"])])
    vacancies = _vacancy("Ромашка", "Асбест, Ленина, 1")
    analyzer = MatchingAnalyzer(max_objects_per_vacancy=2)
    matched = analyzer.analyze({"vacancies": vacancies, "infrastructure": objects})
    assert len(matched) == 2
    assert len(analyzer.candidates) == 5
    assert matched.requires_review.all()
    stats = StatisticsAnalyzer().analyze({"vacancies": vacancies, "infrastructure": objects, "matched": matched})
    assert len(stats["objects"]) == 5
    assert stats["objects"].object_id.nunique() == 5
    path = MapVisualizer(tmp_path).visualize({"region": SVERDLOVSK, "infrastructure": objects, "vacancies": vacancies, "matched": matched, "stats": stats})
    text = path.read_text(encoding="utf-8")
    assert text.count("var marker_") == 5
    assert "вакансий: 1" in text and "связок: 2" in text


def test_source_catalog_distinguishes_candidates():
    from reporting import ROOT
    cards = json.loads((ROOT / "source_catalog.json").read_text(encoding="utf-8"))["sources"]
    ids = [item["id"] for item in cards]
    assert len(ids) == len(set(ids))
    telegram = next(item for item in cards if item["id"] == "telegram")
    assert telegram["implementation"] == "discovery_required" and telegram["url"] is None


def test_report_exports_cyrillic_and_table_to_pdf_and_docx(tmp_path):
    import fitz
    import zipfile
    from xml.etree import ElementTree as ET
    from reporting import export_documents

    source = tmp_path / "report.md"
    source.write_text("# Отчёт\n\nСвердловская область.\n\n| Показатель | Значение |\n|---|---|\n| Зарплата | 120 000 |\n\n<!--pagebreak-->\n\n## Ограничения\n\nВероятные связи требуют проверки.\n", encoding="utf-8")
    docx, pdf = export_documents(source)
    with fitz.open(pdf) as document:
        assert len(document) == 2
        text = "".join(page.get_text() for page in document)
        assert "Свердловская область" in text and "120 000" in text
        assert "Ограничения" in document[1].get_text()
    with zipfile.ZipFile(docx) as document:
        text = "".join(ET.fromstring(document.read("word/document.xml")).itertext())
        assert "Свердловская область" in text and "120 000" in text


def test_osm_city_origin_is_explicit():
    from osm_pbf import OsmPbfParser
    parser = OsmPbfParser(SVERDLOVSK, download=False, use_boundary=False)
    tagged = parser._row({"addr:city": "Екатеринбург"}, "retail", 56.8389, 60.6057, "node", 1)
    inferred = parser._row({}, "retail", 56.8389, 60.6057, "node", 2)
    assert tagged["city_method"] == "osm_addr_city"
    assert inferred["city_method"] == "nearest_city"
    assert inferred["nearest_city_distance_km"] == 0


def test_chain_branches_have_separate_bars_and_labels():
    import matplotlib.pyplot as plt
    from visualizers import ChartVisualizer

    frame = pd.DataFrame([
        {"object_name": "Пятёрочка", "city": "Екатеринбург", "lat": 56.8, "lon": 60.6, "object_id": "node/1"},
        {"object_name": "Пятёрочка", "city": "Екатеринбург", "lat": 56.9, "lon": 60.7, "object_id": "node/2"},
    ])
    labels = ChartVisualizer._object_labels(frame, {})
    assert len(set(labels)) == 2
    figure, axis = plt.subplots()
    try:
        bars = ChartVisualizer._barh(axis, ["Одинаковая подпись"] * 2, [50000, 60000], ["blue"] * 2)
        assert len({bar.get_y() for bar in bars}) == 2
    finally:
        plt.close(figure)


def test_folium_tooltip_escapes_javascript_template_delimiters(tmp_path):
    objects = pd.DataFrame([{"name": "Emmer`s ${text} \\ salon", "lat": 56.8389, "lon": 60.6057, "address": "Екатеринбург", "object_type": "beauty"}])
    path = MapVisualizer(tmp_path).visualize({"region": SVERDLOVSK, "infrastructure": objects})
    html = path.read_text(encoding="utf-8")
    assert "Emmer`s" not in html
    assert "${text}" not in html
    assert "Emmer&#96;s &#36;{text} &#92; salon" in html
