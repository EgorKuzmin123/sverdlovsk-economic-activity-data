"""Офлайн-тесты слоя Extract (``parsers.py``).

Тесты не обращаются к сети: проверяются чистые функции нормализации, разбор
фикстур ответов и валидация схемами из :mod:`schemas`. Живые проверки
(trudvsem / ЦБ / OSM API) выполняются отдельными командами при сдаче работы.
"""

from __future__ import annotations

import pandas as pd
import pytest

import parsers
from config import SVERDLOVSK
from schemas import InfrastructureSchema, SchemaValidationError, VacancySchema


# ---------------------------------------------------------------------------
# 1. Нормализация зарплат
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("salary_text", "expected"),
    [
        ("от 33000", (33000.0, None)),
        ("до 50000", (None, 50000.0)),
        ("33000-50000", (33000.0, 50000.0)),
        ("50000 - 33000", (33000.0, 50000.0)),
        ("от 30 000 до 50 000 руб.", (30000.0, 50000.0)),
        ("45000 руб.", (45000.0, 45000.0)),
        ("по договорённости", (None, None)),
        ("", (None, None)),
        (None, (None, None)),
    ],
)
def test_parse_salary_range(salary_text, expected):
    """Зарплатная строка разбирается в корректную пару границ."""
    assert parsers.parse_salary_range(salary_text) == expected


# ---------------------------------------------------------------------------
# 2. Нормализация опыта и образования
# ---------------------------------------------------------------------------
def test_normalize_experience_and_education():
    """Опыт приводится к годам, образование — к четырём укрупнённым группам."""
    assert parsers.normalize_experience(0) == 0.0
    assert parsers.normalize_experience("3") == 3.0
    assert parsers.normalize_experience(2.5) == 2.5
    assert parsers.normalize_experience("без опыта") == 0.0
    assert parsers.normalize_experience("от 1 года до 3 лет") == 1.0
    assert parsers.normalize_experience(None) is None
    assert parsers.normalize_experience(120) == 60.0  # ограничение схемы

    assert (
        parsers.normalize_education("Требования не предъявляются")
        == "Не указано"
    )
    assert (
        parsers.normalize_education(
            "Высшее образование — специалитет, магистратура"
        )
        == "Высшее"
    )
    assert (
        parsers.normalize_education("Среднее профессиональное образование")
        == "Среднее профессиональное"
    )
    assert parsers.normalize_education("Среднее общее") == "Общее"
    assert parsers.normalize_education(None) == "Не указано"


# ---------------------------------------------------------------------------
# 3. Извлечение города из адреса
# ---------------------------------------------------------------------------
def test_extract_city_from_address():
    """Город распознаётся по алиасам региона, включая словоформы и «г.»."""
    examples = {
        "Свердловская область, г. Нижний Тагил, ул. Ленина, 1": "Нижний Тагил",
        "г. Екатеринбурга, ул. Мира, 10": "Екатеринбург",
        "Реж, ул. Советская": "Реж",
        "Ирбите, ул. Кирова": "Ирбит",
        "Свердловская область, Каменск-Уральский, ул. Ленина": "Каменск-Уральский",
        "неизвестный адрес без города": "",
    }
    for address, expected in examples.items():
        assert parsers.extract_city_from_address(address, SVERDLOVSK) == expected
    # normalize_city дополнительно убирает приставку «г.»
    assert parsers.normalize_city("г. Берёзовский", SVERDLOVSK) == "Берёзовский"


# ---------------------------------------------------------------------------
# 4. Нормализация отрасли
# ---------------------------------------------------------------------------
def test_normalize_category():
    """Специальность trudvsem и название вакансии сводятся к одной отрасли."""
    assert (
        parsers.normalize_category("Здравоохранение и социальное обеспечение")
        == "Здравоохранение и социальное обеспечение"
    )
    assert (
        parsers.normalize_category(
            "Банки, кредит, страхование, пенсионное обеспечение"
        )
        == "Финансы и страхование"
    )
    assert (
        parsers.normalize_category("Продажи, закупки, снабжение, торговля")
        == "Торговля и продажи"
    )
    assert (
        parsers.normalize_category(None, "Водитель автомобиля")
        == "Транспорт и логистика"
    )
    assert (
        parsers.normalize_category(None, "Повар горячего цеха") == "Услуги и сервис"
    )
    assert (
        parsers.normalize_category(None, "Инженер-программист")
        == "IT и телекоммуникации"
    )
    assert parsers.normalize_category(None, "Неизвестная профессия-загадка") == "Другое"


# ---------------------------------------------------------------------------
# 5. OSM: демо-режим, конвертация элементов, дедупликация и схемы
# ---------------------------------------------------------------------------
def test_osm_demo_conversion_dedup_and_schema(tmp_path):
    """OSM-слой в demo-режиме валиден, а элементы Overpass дедуплицируются."""
    demo = parsers.OSMParser(SVERDLOVSK, mode="demo").parse()
    assert demo.empty
    valid, problems = InfrastructureSchema.is_valid(demo)
    assert valid, problems

    parser = parsers.OSMParser(SVERDLOVSK, mode="demo", cache_dir=tmp_path)
    elements = [
        {
            "type": "node",
            "id": 1,
            "lat": 56.8417,
            "lon": 60.6367,
            "tags": {
                "amenity": "bank",
                "name": "Альфа-Банк",
                "addr:street": "ул. Ленина",
                "addr:housenumber": "1",
                "addr:city": "Екатеринбург",
            },
        },
        {
            "type": "way",
            "id": 2,
            "center": {"lat": 56.85, "lon": 60.62},
            "tags": {"amenity": "bank", "brand": "Банк Б", "addr:city": "Екатеринбург"},
        },
        # Дубликат того же node/1 — после дедупликации остаётся одна строка.
        {
            "type": "node",
            "id": 1,
            "lat": 56.8417,
            "lon": 60.6367,
            "tags": {"amenity": "bank", "name": "Альфа-Банк"},
        },
        # Банкомат в выборке банков не должен попасть в слой bank.
        {
            "type": "node",
            "id": 3,
            "lat": 56.86,
            "lon": 60.63,
            "tags": {"amenity": "atm", "name": "Банкомат В"},
        },
    ]
    rows = parser._overpass_elements_to_rows("bank", elements)
    frame = parser._rows_to_frame(rows)

    assert len(frame) == 2
    assert set(frame["object_type"]) == {"bank"}
    assert set(frame["source"]) == {"overpass"}
    assert frame["osm_id"].is_unique
    assert set(frame["amenity"]) == {"bank"}
    assert "Екатеринбург" in set(frame["city"])
    valid, problems = InfrastructureSchema.is_valid(frame)
    assert valid, problems

    # Шаблонный метод обязан отклонять DataFrame, не соответствующий схеме.
    class BrokenParser(parsers.BaseVacancyParser):
        def _parse_impl(self) -> pd.DataFrame:
            return pd.DataFrame([{"id": "1"}])

    with pytest.raises(SchemaValidationError):
        BrokenParser(SVERDLOVSK).parse()


# ---------------------------------------------------------------------------
# 6. trudvsem: разбор фикстуры вакансии и схема
# ---------------------------------------------------------------------------
def test_trudvsem_vacancy_mapping():
    """Элемент выдачи trudvsem корректно раскладывается по колонкам схемы."""
    parser = parsers.TrudvsemParser(SVERDLOVSK, limit=1, save_raw=False)
    item = {
        "vacancy": {
            "id": "b6139f08-c94d-11f1-b192-3d046a6f7d61",
            "job-name": "Продавец-консультант",
            "salary": "до 90000",
            "salary_min": None,
            "salary_max": None,
            "company": {"name": 'ООО "Ромашка"'},
            "creation-date": "2026-10-16",
            "category": {"specialisation": "Продажи, закупки, снабжение, торговля"},
            "requirement": {
                "education": "Среднее профессиональное образование",
                "experience": 1,
            },
            "addresses": {
                "address": [
                    {
                        "location": (
                            "Свердловская область, г. Нижний Тагил, "
                            "ул. Ленина, 1"
                        ),
                        "lat": "57.9101",
                        "lng": "59.9813",
                    }
                ]
            },
        }
    }
    row = parser._vacancy_to_row(item)
    assert row is not None

    frame = VacancySchema.validate(pd.DataFrame([row]))
    assert frame.loc[0, "id"] == "b6139f08-c94d-11f1-b192-3d046a6f7d61"
    assert frame.loc[0, "job_name"] == "Продавец-консультант"
    assert pd.isna(frame.loc[0, "salary_min"])
    assert frame.loc[0, "salary_max"] == 90000.0
    assert frame.loc[0, "experience"] == 1.0
    assert frame.loc[0, "education"] == "Среднее профессиональное"
    assert frame.loc[0, "city"] == "Нижний Тагил"
    assert frame.loc[0, "category"] == "Торговля и продажи"
    assert frame.loc[0, "source"] == "trudvsem"
    assert frame.loc[0, "source_date"] == "2026-10-16"
    assert frame.loc[0, "lat"] == pytest.approx(57.9101)
    assert frame.loc[0, "lon"] == pytest.approx(59.9813)

    # Пустые/некорректные элементы не превращаются в строки.
    assert parser._vacancy_to_row({"vacancy": {"id": "", "job-name": ""}}) is None


# ---------------------------------------------------------------------------
# 7. HeadHunter: разбор фикстуры вакансии и схема
# ---------------------------------------------------------------------------
def test_hh_vacancy_mapping():
    """Вакансия HH маппится в схему, опыт переводится в годы, source = hh."""
    parser = parsers.HhParser(
        SVERDLOVSK, client_id="test-id", client_secret="test-secret", save_raw=False
    )
    item = {
        "id": "123456789",
        "name": "Менеджер по продажам",
        "salary": {"from": 40000, "to": 60000},
        "experience": {"id": "between1And3", "name": "От 1 года до 3 лет"},
        "employer": {"name": "ООО Ромашка"},
        "address": {
            "raw": "Екатеринбург, ул. Мира, 10",
            "lat": 56.8389,
            "lng": 60.6057,
        },
        "area": {"id": "1261", "name": "Екатеринбург"},
        "professional_roles": [{"id": "70", "name": "Менеджер по продажам"}],
        "published_at": "2026-10-16T10:00:00+0300",
    }
    row = parser._vacancy_to_row(item)
    assert row is not None

    frame = VacancySchema.validate(pd.DataFrame([row]))
    assert frame.loc[0, "experience"] == 1.5
    assert frame.loc[0, "education"] == "Не указано"
    assert frame.loc[0, "category"] == "Торговля и продажи"
    assert frame.loc[0, "city"] == "Екатеринбург"
    assert frame.loc[0, "source"] == "hh"
    assert frame.loc[0, "salary_min"] == 40000.0
    assert frame.loc[0, "salary_max"] == 60000.0
    assert frame.loc[0, "lat"] == pytest.approx(56.8389)


# ---------------------------------------------------------------------------
# 8. ЦБ РФ: разбор XML-фрагмента (windows-1251) без сети
# ---------------------------------------------------------------------------
def test_cbr_xml_parsing(tmp_path):
    """XML справочника БИК разбирается с сохранением кириллицы и ведущих нулей."""
    fragment = (
        '<?xml version="1.0" encoding="windows-1251"?>'
        '<BicCode name="BIC CODES">'
        '<Record ID="1"><ShortName>"СИБСОЦБАНК" ООО</ShortName>'
        "<Bic>040173745</Bic><Inn>2224009042</Inn></Record>"
        '<Record ID="2"><ShortName>ПАО "Сбербанк"</ShortName>'
        "<Bic>044525225</Bic><City>Москва</City><Regnum>1481</Regnum></Record>"
        "</BicCode>"
    ).encode("windows-1251")

    parser = parsers.CBRParser(cache_file=tmp_path / "cbr_bic.xml")
    frame = parser._parse_xml(fragment)

    assert len(frame) == 2
    assert list(frame.columns[:2]) == ["name", "bic"]
    assert frame.loc[0, "name"] == '"СИБСОЦБАНК" ООО'
    assert frame.loc[0, "bic"] == "040173745"  # ведущий ноль не потерян
    assert frame.loc[1, "bic"] == "044525225"
    assert "Москва" in set(frame["city"].dropna())
    assert frame.loc[1, "regnum"] == "1481"
    assert all(
        any("а" <= char.lower() <= "я" for char in str(name))
        for name in frame["name"]
    )

    parser._bank_frame = frame
    assert parser.get_bank_names() == ['"СИБСОЦБАНК" ООО', 'ПАО "Сбербанк"']

    # Повреждённый XML не роняет пайплайн: возвращается пустой каркас.
    empty = parser._parse_xml(b"<BicCode><Record>")
    assert empty.empty
    assert list(empty.columns) == ["name", "bic"]


# ---------------------------------------------------------------------------
# 9. OSM API: разбор XML-фрагмента (ноды, way, relation) и кэш
# ---------------------------------------------------------------------------
_OSM_API_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6" generator="test">
  <node id="1" lat="56.84" lon="60.60">
    <tag k="amenity" v="bank"/>
    <tag k="name" v="\xd0\x91\xd0\xb0\xd0\xbd\xd0\xba \xd0\x90"/>
    <tag k="addr:city" v="\xd0\x95\xd0\xba\xd0\xb0\xd1\x82\xd0\xb5\xd1\x80\xd0\xb8\xd0\xbd\xd0\xb1\xd1\x83\xd1\x80\xd0\xb3"/>
  </node>
  <node id="2" lat="56.85" lon="60.61">
    <tag k="amenity" v="atm"/>
    <tag k="name" v="\xd0\x91\xd0\xb0\xd0\xbd\xd0\xba\xd0\xbe\xd0\xbc\xd0\xb0\xd1\x82 \xd0\x91"/>
  </node>
  <node id="3" lat="56.86" lon="60.62"/>
  <node id="4" lat="56.87" lon="60.63">
    <tag k="shop" v="supermarket"/>
  </node>
  <way id="10">
    <nd ref="1"/>
    <nd ref="2"/>
    <tag k="amenity" v="bank"/>
    <tag k="name" v="\xd0\x91\xd0\xb0\xd0\xbd\xd0\xba \xd0\x92"/>
  </way>
  <relation id="20">
    <member type="node" ref="4" role="outer"/>
    <tag k="amenity" v="bank"/>
    <tag k="name" v="\xd0\x91\xd0\xb0\xd0\xbd\xd0\xba \xd0\x93"/>
  </relation>
</osm>
"""


def test_osm_api_xml_parsing_and_cache(tmp_path):
    """OSM API XML разбирается: way/relation получают средние координаты."""
    parser = parsers.OSMParser(
        SVERDLOVSK, categories=["bank", "atm"], mode="osm_api", cache_dir=tmp_path
    )
    objects = parser._parse_osm_api_xml(_OSM_API_XML)
    assert objects is not None
    by_id = {(obj["type"], str(obj["id"])): obj for obj in objects}
    assert ("node", "1") in by_id
    assert ("way", "10") in by_id
    assert ("relation", "20") in by_id
    # У way 10 средние координаты узлов 1 и 2; у relation 20 — координаты node 4.
    assert by_id[("way", "10")]["lat"] == pytest.approx(56.845)
    assert by_id[("way", "10")]["lon"] == pytest.approx(60.605)
    assert by_id[("relation", "20")]["lat"] == pytest.approx(56.87)

    rows = parser._api_objects_to_rows(objects, "Екатеринбург")
    frame = parser._rows_to_frame(rows)
    # bank: node/1, way/10, relation/20; atm: node/2. Объекты без тегов отброшены.
    assert set(frame["object_type"]) == {"bank", "atm"}
    assert len(frame) == 4
    assert set(frame["source"]) == {"osm_api"}
    valid, problems = InfrastructureSchema.is_valid(frame)
    assert valid, problems

    # Повреждённый XML не роняет парсер.
    assert parser._parse_osm_api_xml(b"<osm><node") is None

    # Кэш сырого XML пишется и читается обратно.
    parser._save_osm_api_cache("Нижний Тагил", _OSM_API_XML)
    cache_path = parser._osm_api_cache_path("Нижний Тагил")
    assert cache_path.is_file()
    assert cache_path.name == "osm_api_Нижний_Тагил.xml"
    assert parser._load_osm_api_cache("Нижний Тагил") == _OSM_API_XML


# ---------------------------------------------------------------------------
# 10. OSM API: адаптивное уменьшение bbox и повторное использование кэша
# ---------------------------------------------------------------------------
class _FakeResponse:
    """Минимальная заглушка ответа requests для офлайн-теста."""

    def __init__(self, status_code: int, content: bytes = b"") -> None:
        self.status_code = status_code
        self.content = content


class _FakeSession:
    """Fake HTTP-сессия: первый (большой) bbox получает 400, второй — 200."""

    def __init__(self, xml: bytes) -> None:
        self.xml = xml
        self.calls: list[str] = []

    def get(self, url, params=None, timeout=None, **kwargs):
        bbox = params["bbox"]
        self.calls.append(bbox)
        west, _, east, _ = (float(value) for value in bbox.split(","))
        if east - west > 0.06:
            return _FakeResponse(400, b"too many nodes (limit is 50000)")
        return _FakeResponse(200, self.xml)


def test_osm_api_adaptive_bbox_and_cache_reuse(tmp_path, monkeypatch):
    """При HTTP 400 рамка сужается вдвое, успешный XML кэшируется."""
    monkeypatch.setattr(parsers.time, "sleep", lambda _seconds: None)

    parser = parsers.OSMParser(
        SVERDLOVSK, categories=["bank"], mode="osm_api", cache_dir=tmp_path
    )
    fake = _FakeSession(_OSM_API_XML)
    parser._session = fake  # подменяем HTTP-сессию, сеть не используется

    rows = parser._parse_via_osm_api()
    assert rows is not None and len(rows) > 0
    # По каждому городу: первая попытка (delta 0.045) -> 400, вторая -> 200.
    assert len(fake.calls) == 2 * len(SVERDLOVSK.key_cities)
    assert any(float(c.split(",")[2]) - float(c.split(",")[0]) > 0.06 for c in fake.calls[::2])
    assert any(float(c.split(",")[2]) - float(c.split(",")[0]) < 0.06 for c in fake.calls[1::2])
    for city in SVERDLOVSK.key_cities:
        assert parser._osm_api_cache_path(city).is_file()

    # Второй прогон берёт данные из кэша и не делает ни одного запроса.
    parser_cached = parsers.OSMParser(
        SVERDLOVSK, categories=["bank"], mode="osm_api", cache_dir=tmp_path
    )
    fake_cached = _FakeSession(_OSM_API_XML)
    parser_cached._session = fake_cached
    rows_cached = parser_cached._parse_via_osm_api()
    assert rows_cached is not None and len(rows_cached) == len(rows)
    assert fake_cached.calls == []
