"""Офлайн-тесты полной выгрузки вакансий из дампов «Работы в России».

Тесты принципиально не ходят в сеть: страница датасета и XML-снимок берутся из
фикстур в ``tests/fixtures``, а HTTP-слой подменяется через
``monkeypatch.setattr(requests, "get", ...)``. Рабочие каталоги проекта
(``data/cache``) не затрагиваются — автоподстановка ``tmp_path`` в
:func:`_isolated_cache`.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import time
from pathlib import Path

import pandas as pd
import pytest
import requests

import trudvsem_bulk as bulk
from config import SVERDLOVSK
from schemas import VacancySchema

FIXTURES = Path(__file__).resolve().parent / "fixtures"
DATASET_ID = "7710538364-vacancy_8"
DATASET_PAGE = FIXTURES / "dataset_page_ural.xml"
VACANCIES_XML = FIXTURES / "ural_vacancies_sample.xml"

LATEST_URL = (
    "https://opendata.trudvsem.ru/7710538364-vacancy_8/"
    "data-20261016T135126-structure-20161130T143000.xml"
)

EVGENIA_ID = "11111111-1111-1111-1111-111111111111"
FRESER_ID = "22222222-2222-2222-2222-222222222222"
SELLER_ID = "33333333-3333-3333-3333-333333333333"
REGION_RESOURCE_ID = "88888888-8888-8888-8888-888888888888"
MINIMAL_ID = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
DOCTOR_ID = "cccccccc-cccc-cccc-cccc-cccccccccccc"
COMPANY_ID = "dddddddd-dddd-dddd-dddd-dddddddddddd"

SVERDLOVSK_IDS = {
    EVGENIA_ID,
    FRESER_ID,
    SELLER_ID,
    REGION_RESOURCE_ID,
    MINIMAL_ID,
    DOCTOR_ID,
    COMPANY_ID,
}


# ---------------------------------------------------------------------------
# Вспомогательные объекты и фикстуры
# ---------------------------------------------------------------------------
class _FakeResponse:
    """Минимальная замена ``requests.Response`` для потокового скачивания."""

    def __init__(
        self,
        content: bytes,
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.content = content
        self.status_code = status_code
        self.headers = dict(headers or {})
        self.closed = False

    def iter_content(self, chunk_size: int = 1 << 20):
        for start in range(0, len(self.content), chunk_size):
            yield self.content[start : start + chunk_size]

    def json(self) -> object:
        return json.loads(self.content.decode("utf-8"))

    def close(self) -> None:
        self.closed = True


def _fake_get(
    content: bytes,
    *,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
    calls: list | None = None,
):
    """Собрать подмену ``requests.get``, отдающую заранее известные байты."""

    def fake_get(url, **kwargs):
        if calls is not None:
            calls.append((url, kwargs))
        response_headers = dict(headers or {})
        if status_code == 200 and "Content-Length" not in response_headers:
            response_headers["Content-Length"] = str(len(content))
        return _FakeResponse(content, status_code=status_code, headers=response_headers)

    return fake_get


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    """Изолировать модуль от рабочего ``data/cache``.

    Заодно уменьшается порог «уже скачанного дампа»: тестовые фикстуры весят
    килобайты, и без этого повторный прогон всегда считал бы их недокачанными.
    """
    monkeypatch.setattr(bulk, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(bulk, "_MIN_COMPLETE_DUMP_BYTES", 1)
    yield


def _write_url_cache(url: str, *, age_seconds: float) -> Path:
    """Положить в кэш запись с заданным возрастом (для проверки TTL)."""
    cache_file = bulk._url_cache_path(DATASET_ID)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps(
            {
                "dataset_id": DATASET_ID,
                "page_url": f"https://opendata.trudvsem.ru/{DATASET_ID}",
                "url": url,
                "retrieved_ts": time.time() - age_seconds,
                "retrieved_at": "2026-01-01T00:00:00+03:00",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return cache_file


def _build_parser(tmp_path, monkeypatch, *, limit: int | None = None):
    """Создать парсер, «скачав» вместо сети локальную XML-фикстуру."""
    parser = bulk.TrudvsemDumpParser(
        SVERDLOVSK,
        cache_dir=tmp_path / "cache",
        raw_dir=tmp_path / "raw",
        dataset_id=DATASET_ID,
        limit=limit,
    )
    parser.dump_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(VACANCIES_XML, parser.dump_path)
    monkeypatch.setattr(bulk, "latest_dump_url", lambda *args, **kwargs: LATEST_URL)
    return parser


# ---------------------------------------------------------------------------
# latest_dump_url
# ---------------------------------------------------------------------------
def test_latest_dump_url_selects_latest_dataversion_and_caches(monkeypatch):
    """Из страницы выбирается последний <dataversion>, ссылка кэшируется на 24 ч."""
    calls: list = []
    monkeypatch.setattr(
        requests,
        "get",
        _fake_get(
            DATASET_PAGE.read_bytes(),
            headers={"Content-Type": "text/xml; charset=utf-8"},
            calls=calls,
        ),
    )

    assert bulk.latest_dump_url(DATASET_ID) == LATEST_URL
    assert len(calls) == 1
    assert DATASET_ID in calls[0][0]

    cache_file = bulk._url_cache_path(DATASET_ID)
    assert cache_file.is_file()
    payload = json.loads(cache_file.read_text(encoding="utf-8"))
    assert payload["url"] == LATEST_URL
    assert payload["dataset_id"] == DATASET_ID
    # Свежий кэш: повторный вызов не должен обращаться к сети (даже не той подменой).
    monkeypatch.setattr(
        requests,
        "get",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("свежий кэш должен исключать сетевой запрос")
        ),
    )
    assert bulk.latest_dump_url(DATASET_ID) == LATEST_URL


def test_latest_dump_url_survives_network_failure(monkeypatch):
    """Сетевая ошибка: с просроченным кэшем берём его, без кэша — RuntimeError."""

    def failing_get(*args, **kwargs):
        raise requests.ConnectionError("нет сети")

    monkeypatch.setattr(requests, "get", failing_get)
    with pytest.raises(RuntimeError, match=DATASET_ID):
        bulk.latest_dump_url(DATASET_ID)

    _write_url_cache(LATEST_URL, age_seconds=3 * 24 * 3600)
    assert bulk.latest_dump_url(DATASET_ID) == LATEST_URL


def test_latest_dump_url_rejects_foreign_host_and_broken_page(monkeypatch):
    """Ссылка вне opendata.trudvsem.ru и «чужая» разметка — явная RuntimeError."""
    foreign_page = (
        b'<meta><dataversion><source>https://evil.example/dump.xml</source>'
        b"<created>20261016T135126</created></dataversion></meta>"
    )
    monkeypatch.setattr(requests, "get", _fake_get(foreign_page))
    with pytest.raises(RuntimeError, match="opendata.trudvsem.ru"):
        bulk.latest_dump_url(DATASET_ID)

    monkeypatch.setattr(
        requests, "get", _fake_get(b"<html><body>maintenance</body></html>")
    )
    with pytest.raises(RuntimeError, match="формат страницы"):
        bulk.latest_dump_url(DATASET_ID)


# ---------------------------------------------------------------------------
# download_dump
# ---------------------------------------------------------------------------
def test_download_dump_streams_and_writes_atomically(tmp_path, monkeypatch):
    """Загрузка идёт блоками, .part исчезает после атомарного переименования."""
    content = VACANCIES_XML.read_bytes()
    calls: list = []
    monkeypatch.setattr(requests, "get", _fake_get(content, calls=calls))
    destination = tmp_path / "dump.xml"

    result = bulk.download_dump(LATEST_URL, destination, chunk_size=7)

    assert result == destination
    assert destination.read_bytes() == content
    assert not destination.with_name("dump.xml.part").exists()
    assert calls[0][1]["headers"].get("Range") is None


def test_download_dump_resumes_interrupted_part_with_range(tmp_path, monkeypatch):
    """Недокачанный .part продолжается запросом Range (HTTP 206)."""
    content = VACANCIES_XML.read_bytes()
    half = len(content) // 2
    destination = tmp_path / "dump.xml"
    destination.with_name("dump.xml.part").write_bytes(content[:half])
    seen_ranges: list[str | None] = []

    def fake_get(url, **kwargs):
        range_header = (kwargs.get("headers") or {}).get("Range")
        seen_ranges.append(range_header)
        if range_header:
            start = int(range_header.split("=", 1)[1].split("-", 1)[0])
            body = content[start:]
            return _FakeResponse(
                body,
                status_code=206,
                headers={
                    "Content-Range": f"bytes {start}-{len(content) - 1}/{len(content)}",
                    "Content-Length": str(len(body)),
                },
            )
        return _FakeResponse(
            content, headers={"Content-Length": str(len(content))}
        )

    monkeypatch.setattr(requests, "get", fake_get)
    bulk.download_dump(LATEST_URL, destination)

    assert destination.read_bytes() == content
    assert seen_ranges == [f"bytes={half}-"]


def test_download_dump_reuses_complete_file(tmp_path, monkeypatch):
    """Полный (по размеру) файл не перекачивается без force."""
    destination = tmp_path / "dump.xml"
    destination.write_bytes(b"existing-dump-content")

    monkeypatch.setattr(
        requests,
        "get",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("перекачивать уже скачанный дамп нельзя")
        ),
    )
    assert bulk.download_dump(LATEST_URL, destination) == destination
    assert destination.read_bytes() == b"existing-dump-content"


# ---------------------------------------------------------------------------
# TrudvsemDumpParser
# ---------------------------------------------------------------------------
def test_parser_filters_region_and_maps_fields(tmp_path, monkeypatch):
    """В выборку попадают только вакансии региона, поля маппятся по контракту."""
    parser = _build_parser(tmp_path, monkeypatch)
    frame = parser.parse()

    assert len(frame) == 7
    assert set(frame["id"]) == SVERDLOVSK_IDS
    # Вакансии чужих регионов отфильтрованы.
    foreign_regions = {"Челябинская область", "Тюменская область", "Курганская область", "Белгородская область"}
    assert not frame["region_name"].isin(foreign_regions).any()

    by_id = frame.set_index("id")
    first = by_id.loc[EVGENIA_ID]
    assert first["job_name"] == "Бункеровщик"
    assert first["salary_min"] == pytest.approx(70000.0)
    assert first["salary_max"] == pytest.approx(70500.0)
    assert first["experience"] == pytest.approx(0.0)
    assert first["education"] == "Общее"
    assert first["employer_name"] == 'АКЦИОНЕРНОЕ ОБЩЕСТВО "СВЯТОГОР"'
    assert first["address"] == "Свердловская область, Город Красноуральск, Кирова улица, 2"
    assert first["category"] == "Промышленность и производство"
    assert first["city"] == "Красноуральск"
    assert first["source_date"] == "2026-08-06"
    assert first["lat"] == pytest.approx(58.349237)
    assert first["lon"] == pytest.approx(60.065834)
    assert first["source"] == "trudvsem_dump"
    assert first["code_profession"] == "100722"
    assert first["code_professional_sphere"] == "Metallurgy"
    assert first["region_name"] == "Свердловская область"
    assert first["vacancy_url"].startswith("https://trudvsem.ru/")
    assert first["work_places"] == 4
    assert first["schedule_type"] == "Сменная работа"
    assert first["employment_type"] == "Полная занятость"
    assert first["source_status"] == "Одобрено"

    # Нет <geo>, зарплата разобрана из строки <salary>, отрасль — из сферы.
    second = by_id.loc[FRESER_ID]
    assert second["salary_min"] == pytest.approx(55000.0)
    assert pd.isna(second["salary_max"])
    assert pd.isna(second["lat"]) and pd.isna(second["lon"])
    assert second["education"] == "Среднее профессиональное"
    assert second["category"] == "Транспорт и логистика"
    assert second["city"] == "Кушва"

    # «По договорённости» → NaN; дата берётся из <changeTime>.
    third = by_id.loc[SELLER_ID]
    assert pd.isna(third["salary_min"]) and pd.isna(third["salary_max"])
    assert pd.isna(third["experience"])
    assert third["education"] == "Не указано"
    assert third["source_date"] == "2026-01-15"

    # Регион определён по <region resource>, хотя <stateRegionCode> отсутствует.
    via_resource = by_id.loc[REGION_RESOURCE_ID]
    assert via_resource["salary_min"] == pytest.approx(45000.0)
    assert via_resource["city"] == "Нижний Тагил"
    assert via_resource["category"] == "Промышленность и производство"

    # Минимум полей: пустые зарплаты/координаты/образование, отрасль из названия.
    minimal = by_id.loc[MINIMAL_ID]
    assert pd.isna(minimal["salary_min"]) and pd.isna(minimal["lat"])
    assert minimal["education"] == "Не указано"
    assert minimal["category"] == "Неквалифицированный труд"
    assert minimal["city"] == "Каменск-Уральский"
    assert minimal["source_date"] == "2025-12-31"

    # Высшее образование и здравоохранение.
    doctor = by_id.loc[DOCTOR_ID]
    assert doctor["education"] == "Высшее"
    assert doctor["category"] == "Здравоохранение и социальное обеспечение"
    assert doctor["experience"] == pytest.approx(3.0)

    # Работодатель из <company>, дом дописан из <vacancyAddressHouse>,
    # максимум зарплаты разобран из <salary>.
    company = by_id.loc[COMPANY_ID]
    assert company["employer_name"] == "ООО «Ромашка»"
    assert company["address"] == "Свердловская область, город Первоуральск, улица Ленина, д. 5"
    assert company["salary_min"] == pytest.approx(60000.0)
    assert company["salary_max"] == pytest.approx(80000.0)
    assert company["category"] == "Административная работа"


def test_parser_deduplicates_and_returns_valid_schema(tmp_path, monkeypatch):
    """Результат уникален по id, валиден по VacancySchema и учтён в manifest."""
    parser = _build_parser(tmp_path, monkeypatch)
    frame = parser.parse()

    assert frame["id"].is_unique
    VacancySchema.validate(frame, allow_empty=False)  # не должно бросать
    assert list(frame.columns)[: len(VacancySchema.column_names())] == VacancySchema.column_names()
    assert pd.api.types.is_float_dtype(frame["salary_min"])
    assert pd.api.types.is_float_dtype(frame["experience"])
    assert frame["source"].eq("trudvsem_dump").all()
    assert set(frame.loc[frame["id"] == EVGENIA_ID, "job_name"]) == {"Бункеровщик"}

    manifest = json.loads((tmp_path / "raw" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_in_dump_filtered"] == 8
    assert manifest["total_in_dump_scanned"] == 13
    assert manifest["unique_ids"] == 7
    assert manifest["duplicates_dropped"] == 1
    assert manifest["skipped_invalid"] == 1
    assert manifest["region"] == "sverdlovsk"
    assert manifest["region_code"] == SVERDLOVSK.code_trudvsem


def test_parser_limit_stops_early(tmp_path, monkeypatch):
    """limit ограничивает число найденных вакансий и останавливает разбор."""
    parser = _build_parser(tmp_path, monkeypatch, limit=2)
    frame = parser.parse()

    assert len(frame) == 2
    assert set(frame["job_name"]) == {
        "Бункеровщик",
        "Фрезеровщик (фрезеровщик-универсал)",
    }
    manifest = json.loads((tmp_path / "raw" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["limit"] == 2
    assert manifest["total_in_dump_filtered"] == 2
    assert manifest["total_in_dump_scanned"] == 2


def test_parser_writes_csv_jsonl_manifest_and_updates_on_rerun(tmp_path, monkeypatch):
    """CSV (UTF-8 с BOM), JSONL (без \\u-экранирования) и манифест дополняются."""
    parser = _build_parser(tmp_path, monkeypatch)
    frame = parser.parse()

    raw_dir = tmp_path / "raw"
    csv_path = raw_dir / "sverdlovsk_all.csv"
    jsonl_path = raw_dir / "sverdlovsk_all.jsonl"
    manifest_path = raw_dir / "manifest.json"
    assert csv_path.is_file() and jsonl_path.is_file() and manifest_path.is_file()

    assert csv_path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert len(pd.read_csv(csv_path, encoding="utf-8-sig")) == len(frame)

    jsonl_text = jsonl_path.read_text(encoding="utf-8")
    lines = [line for line in jsonl_text.splitlines() if line.strip()]
    assert len(lines) == len(frame)
    records = [json.loads(line) for line in lines]
    assert records[0]["source"] == "trudvsem_dump"
    assert "«" in jsonl_text  # force_ascii=False

    first_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert first_manifest["run_count"] == 1
    assert first_manifest["dataset_id"] == DATASET_ID
    assert first_manifest["source_url"] == LATEST_URL
    assert first_manifest["dump_size_bytes"] == VACANCIES_XML.stat().st_size
    assert (
        first_manifest["dump_sha256"]
        == hashlib.sha256(VACANCIES_XML.read_bytes()).hexdigest()
    )
    assert first_manifest["columns"] == list(frame.columns)
    assert first_manifest["outputs"]["csv"] == str(csv_path)
    assert first_manifest["generated_at"]
    assert first_manifest["history"] == []

    # Повторный прогон не затирает историю, а дополняет манифест.
    _build_parser(tmp_path, monkeypatch).parse()
    second_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert second_manifest["run_count"] == 2
    assert len(second_manifest["history"]) == 1
    assert second_manifest["history"][0]["unique_ids"] == 7


def test_parser_tolerates_illegal_control_character(tmp_path, monkeypatch):
    """Управляющий байт U+001E в тексте не должен обнулять всю выгрузку.

    Официальный дамп УрФО от 2026-10-16 содержит ровно один такой символ;
    expat падает на нём с ``ParseError``. Парсер обязан заменить его пробелом
    на лету, сохранить вакансию и не переписывать кэш-файл.
    """
    parser = _build_parser(tmp_path, monkeypatch)
    job_name = "Уборщик производственных помещений".encode("utf-8")
    malformed = VACANCIES_XML.read_bytes().replace(job_name, b"\x1e" + job_name, 1)
    assert malformed != VACANCIES_XML.read_bytes()
    parser.dump_path.write_bytes(malformed)

    frame = parser.parse()

    assert len(frame) == 7  # битая запись не отброшена, остальные целы
    minimal = frame.set_index("id").loc[MINIMAL_ID]
    assert minimal["job_name"] == "Уборщик производственных помещений"
    # Санация потоковая: кэш-файл остаётся побайтово исходным.
    assert parser.dump_path.read_bytes() == malformed

    manifest = json.loads((tmp_path / "raw" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["sanitized"] is True
    assert manifest["sanitized_bytes_replaced"] >= 1
    assert manifest["parse_recovery"] is None


def test_module_import_is_offline_and_exposes_public_api(monkeypatch):
    """Импорт модуля не ходит в сеть и публичный контракт на месте."""
    monkeypatch.setattr(
        requests,
        "get",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("импорт модуля не должен обращаться к сети")
        ),
    )

    module = importlib.reload(bulk)

    assert module.DATASET_IDS["sverdlovsk"] == DATASET_ID
    assert module.DEFAULT_DATASET_ID == DATASET_ID
    assert callable(module.latest_dump_url)
    assert callable(module.download_dump)
    assert module.region_code_from_dataset(DATASET_ID) == SVERDLOVSK.code_trudvsem
    assert module.region_code_from_dataset("unknown-dataset") is None
    assert issubclass(module.TrudvsemDumpParser, bulk.BaseVacancyParser)
    assert module.TrudvsemDumpParser.schema is VacancySchema


def test_offline_dump_uses_recorded_source_and_never_queries_api(tmp_path, monkeypatch):
    parser = _build_parser(tmp_path, monkeypatch)
    parser.offline = True
    parser.raw_dir.mkdir(parents=True, exist_ok=True)
    (parser.raw_dir / "manifest.json").write_text(json.dumps({"source_url": LATEST_URL}), encoding="utf-8")
    monkeypatch.setattr(bulk, "latest_dump_url", lambda *_: pytest.fail("offline must not request the latest snapshot"))
    frame = parser.parse()
    assert len(frame) == 7
    assert {"work_places", "schedule_type", "employment_type", "source_updated_at", "source_status"} <= set(frame.columns)
    manifest = json.loads((parser.raw_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_url"] == LATEST_URL and manifest["dump_reused"] is True


@pytest.mark.parametrize("changed", [False, True])
def test_new_snapshot_is_not_mislabeled_as_cached_xml(tmp_path, monkeypatch, changed):
    parser = _build_parser(tmp_path, monkeypatch)
    parser.raw_dir.mkdir(parents=True, exist_ok=True)
    previous_url = LATEST_URL.replace("20261016", "20251016") if changed else LATEST_URL
    (parser.raw_dir / "manifest.json").write_text(json.dumps({"source_url": previous_url}), encoding="utf-8")
    download = bulk._download_with_hash
    forces = []
    def recorded_download(url, dest, *, force=False):
        forces.append(force)
        return download(url, dest, force=False)
    monkeypatch.setattr(bulk, "_download_with_hash", recorded_download)
    parser.parse()
    assert forces == [changed]
