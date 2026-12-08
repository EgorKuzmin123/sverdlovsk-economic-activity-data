"""Полная выгрузка вакансий региона из открытых дампов «Работы в России».

Зачем нужен этот модуль
-----------------------
Официальный API портала (``https://opendata.trudvsem.ru/api/v1``) отдаёт
вакансии страницами ``offset``/``limit``, но у него есть скрытый предохранитель:
как только ``offset * limit >= 10 000``, сервер отвечает HTTP 500 (проверено
эмпирически в октябре 2026). Поэтому обычной пагинацией из API нельзя получить
все ~17 036 вакансий Свердловской области: доступно лишь около сотни страниц по
100 записей.

Портал публикует зато полные ежедневные дампы в формате XML. Для Уральского
федерального округа это датасет ``7710538364-vacancy_8`` (~331 МБ). Дамп
содержит вакансии всех субъектов УрФО, поэтому нужный регион выбирается
фильтром ``stateRegionCode`` (для Свердловской области — ``6600000000000``).
Именно этот код лежит в :attr:`config.RegionConfig.code_trudvsem`. Качать ради
одного региона дамп всех субъектов РФ (``7710538364-vacancy``, ~2 ГБ) не нужно.

Как устроена страница датасета
------------------------------
Страница ``https://opendata.trudvsem.ru/<dataset_id>`` — XML ``<meta>`` с
тысячами узлов ``<dataversion>`` (у датасета УрФО их 2334). В каждом узле есть
``<source>`` — прямая ссылка на снимок XML, ``<created>`` — дата-время снимка,
``<structure>`` — версия структуры. Актуальный снимок — последний
``<dataversion>`` (см. :func:`latest_dump_url`).

Структура XML-снимка (проверено на снимке от 2026-10-16)::

    <vacancies vocabulary="http://opendata.gosmonitor.ru/standard/3.0">
      <vacancy typeof="JobPosting" about="https://...#UUID">
        <region rel="dc:references" resource="...#6600000000000"></region>
        <organization rel="dc:references" resource="...#ORG"></organization>
        <profession rel="dc:references" resource="...#100722"></profession>
        <federal_district rel="dc:references" resource="...#5"></federal_district>
        <id>UUID</id>
        <stateRegionCode>6600000000000</stateRegionCode>
        <vacancyName>...</vacancyName>
        <codeProfession>100722</codeProfession>
        <codeProfessionalSphere>Metallurgy</codeProfessionalSphere>
        <professionalSphereName>Металлургия, металлообработка</professionalSphereName>
        <vacancyAddress>...</vacancyAddress>
        <vacancyAddressHouse>2</vacancyAddressHouse>
        <salary>от 70000</salary>
        <salaryMin>70000</salaryMin>
        <salaryMax>70500</salaryMax>
        <experienceRequirements>0</experienceRequirements>
        <educationRequirements>
          <educationType>Общее образование</educationType>
        </educationRequirements>
        <fullCompanyName>...</fullCompanyName>
        <changeTime>2026-03-04T10:18:22+0300</changeTime>
        <datePublished>2026-08-06T13:38:27+0300</datePublished>
        <geo><latitude>58.34</latitude><longitude>60.06</longitude></geo>
        <vacancyUrl>https://trudvsem.ru/vacancy/card/.../...</vacancyUrl>
        <regionName>Свердловская область</regionName>
        <company><companyCode>...</companyCode>...</company>
      </vacancy>
      ...
    </vacancies>

Часть полей необязательна: у некоторых вакансий нет ``<geo>``,
``<salaryMin>``/``<salaryMax>`` (тогда парсится ``<salary>``), образования,
даты публикации (тогда берётся ``<changeTime>``).

Производительность и память
---------------------------
Файл читается потоково: :class:`TrudvsemDumpParser` строит дерево через
``xml.etree.ElementTree.iterparse``, обрабатывает очередной ``<vacancy>`` и
сразу очищает узел и корень, поэтому память не растёт вместе с размером дампа
(331 МБ разбираются в пределах ~1,5 ГБ RSS). Разбор остановится досрочно, если
задан ``limit``.

Устойчивость к не вполне корректному XML
----------------------------------------
Официальный снимок УрФО от 2026-10-16 формально не является корректным XML:
внутри ``<responsibilities>`` встречается управляющий символ ``U+001E``, на
котором expat из :mod:`xml.etree.ElementTree` падает с ``ParseError`` (и терял
бы всю выгрузку из 47 023 вакансий). Парсер потоково заменяет недопустимые для
XML 1.0 C0-байты пробелом ещё до разбора — сам кэш-файл при этом не меняется,
поэтому SHA-256 в манифесте остаётся честным. Если XML сломан иначе, включается
аварийное восстановление: ``lxml`` с ``recover=True`` (если установлен) либо
ремонт XML во временную копию с повторным разбором. Факт санации фиксируется в
``manifest.json`` (``sanitized``, ``sanitized_bytes_replaced``,
``parse_recovery``).

Публичный контракт модуля
-------------------------
* :data:`DATASET_IDS` — регион → идентификатор датасета федерального округа;
* :func:`latest_dump_url` — актуальная ссылка на XML-снимок (кэш URL на 24 ч);
* :func:`download_dump` — потоковая загрузка с докачкой и атомарной записью;
* :func:`region_code_from_dataset` — код региона для известного датасета;
* :class:`TrudvsemDumpParser` — парсер в контракте :class:`schemas.VacancySchema`
  (наследник :class:`parsers.BaseVacancyParser`).

Модуль импортируется без сетевых запросов: сеть трогают только явные вызовы
:func:`latest_dump_url` / :func:`download_dump` / :meth:`TrudvsemDumpParser.parse`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping
from urllib.parse import urljoin

import pandas as pd
import requests

from config import (
    CACHE_DIR,
    NOMINATIM_USER_AGENT,
    RAW_DIR,
    REGIONS,
    RegionConfig,
)
from parsers import (
    BaseVacancyParser,
    _clean,
    _safe_coord,
    _to_float,
    extract_city_from_address,
    normalize_category,
    normalize_education,
    normalize_experience,
    parse_salary_range,
)
from schemas import VacancySchema

__all__ = [
    "DATASET_IDS",
    "DEFAULT_DATASET_ID",
    "OPENDATA_BASE_URL",
    "TrudvsemDumpParser",
    "latest_dump_url",
    "download_dump",
    "region_code_from_dataset",
]

_LOGGER = logging.getLogger(__name__)

#: Базовый адрес портала открытых данных «Работа в России».
OPENDATA_BASE_URL: str = "https://opendata.trudvsem.ru"

#: Регион (ключ :data:`config.RegionConfig.key`) → датасет федерального округа.
#:
#: Дампы публикуются не по субъектам РФ, а по федеральным округам, поэтому
#: вакансии региона — это подмножество дампа округа, отфильтрованное по
#: ``stateRegionCode``. Для Свердловской области используется дамп УрФО
#: ``7710538364-vacancy_8``. Для субъекта из другого округа нужно добавить своё
#: соответствие (Центральный ФО — ``7710538364-vacancy_9``, Приволжский —
#: ``7710538364-vacancy_4`` и т. д.); если соответствия нет,
#: :class:`TrudvsemDumpParser` подскажет это понятной ошибкой.
DATASET_IDS: dict[str, str] = {
    "sverdlovsk": "7710538364-vacancy_8",
}

#: Датасет по умолчанию (Уральский федеральный округ).
DEFAULT_DATASET_ID: str = DATASET_IDS["sverdlovsk"]

#: Адрес страницы датасета должен начинаться с этого префикса.
_OPENDATA_URL_PREFIX: str = OPENDATA_BASE_URL.rstrip("/") + "/"

#: Время жизни кэша ссылки на актуальный снимок (24 часа).
_URL_CACHE_TTL_S: float = 24 * 3600.0

#: Тайм-ауты HTTP: соединение и чтение. Чтение дампа заведомо длинное
#: (снимок ~331 МБ), поэтому тайм-аут чтения не меньше 120 с.
_CONNECT_TIMEOUT_S: float = 20.0
_READ_TIMEOUT_S: float = 150.0

#: Размер блока потокового чтения при скачивании и хэшировании (1 МиБ).
_CHUNK_SIZE: int = 1 << 20

#: Минимальный размер файла, которому доверяем как «уже скачанному дампу».
#: Снимок УрФО — ~331 МБ; файл меньше 100 МБ считается недокачанным.
_MIN_COMPLETE_DUMP_BYTES: int = 100 * 1024 * 1024

#: Периодичность логирования прогресса загрузки дампа (50 МиБ).
_PROGRESS_LOG_BYTES: int = 50 * 1024 * 1024

#: Сколько всего попыток скачивания (с докачкой по Range).
_DOWNLOAD_ATTEMPTS: int = 3

#: Пауза между попытками скачивания, секунды (умножается на номер попытки).
_DOWNLOAD_RETRY_DELAY_S: float = 3.0

#: Периодичность логирования прогресса разбора (обработанных вакансий региона).
_PROGRESS_EVERY_VACANCIES: int = 10_000

#: Дополнительные (не входящие в :class:`schemas.VacancySchema`) колонки.
_EXTRA_COLUMNS: tuple[str, ...] = (
    "source",
    "code_profession",
    "code_professional_sphere",
    "vacancy_url",
    "region_name",
    "work_places",
    "schedule_type",
    "employment_type",
    "source_updated_at",
    "source_status",
)

#: Источник данных в колонке ``source``.
_SOURCE_NAME: str = "trudvsem_dump"

_USER_AGENT: str = NOMINATIM_USER_AGENT

#: Идентификатор датасета попадает в имя файла кэша — допускаем только
#: безопасные символы, чтобы исключить выход за пределы каталога.
_DATASET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

#: Дата-время снимка внутри имени файла: ``data-20261016T135126-structure-...``.
_DATE_IN_URL_RE = re.compile(r"data-(\d{8}T\d{6})")

#: Регулярные выражения резервного разбора страницы датасета (не XML).
_DATAVERSION_BLOCK_RE = re.compile(r"<dataversion\b.*?</dataversion>", re.DOTALL | re.IGNORECASE)
_SOURCE_RE = re.compile(r"<source\b[^>]*>(.*?)</source>", re.DOTALL | re.IGNORECASE)
_CREATED_RE = re.compile(r"<created\b[^>]*>(.*?)</created>", re.DOTALL | re.IGNORECASE)

#: Байты, недопустимые в XML 1.0: C0-управляющие символы, кроме табуляции,
#: перевода строки и возврата каретки. Официальный дамп УрФО от 2026-10-16
#: содержит один такой символ (``U+001E``) внутри ``<responsibilities>``;
#: expat из :mod:`xml.etree.ElementTree` на нём падает с ``ET.ParseError``.
#: Поэтому поток дампа «на лету» очищается от этих байтов (замена на пробел):
#: теряется только сам управляющий символ, остальные ~47 000 вакансий
#: разбираются штатно, а сам кэш-файл остаётся побайтово равным официальному
#: снимку (SHA-256 в манифесте остаётся честным).
_ILLEGAL_XML_BYTES: bytes = bytes(
    list(range(0x00, 0x09)) + [0x0B, 0x0C] + list(range(0x0E, 0x20))
)

#: Таблица замены «1 байт → 1 байт» для потоковой санации XML.
_ILLEGAL_XML_REPLACE_TABLE: bytes = bytes(
    0x20 if byte in set(_ILLEGAL_XML_BYTES) else byte for byte in range(256)
)

#: «Голый» амперсанд (не начало сущности или числовой ссылки) — ещё одна
#: частая причина ``ParseError``, которую умеет починить аварийный ремонт.
_BARE_AMPERSAND_RE = re.compile(
    rb"&(?!(?:amp|lt|gt|quot|apos|#\d{1,7}|#x[0-9A-Fa-f]{1,6});)"
)


class _SanitizingReader:
    """Файловая обёртка, заменяющая недопустимые для XML 1.0 байты пробелом.

    :func:`xml.etree.ElementTree.iterparse` читает источник через ``read``,
    поэтому достаточно обернуть бинарный файл: управляющие C0-байты (кроме
    ``\\t``, ``\\n``, ``\\r``) заменяются пробелом ещё до того, как их увидит
    expat. Это дешевле и надёжнее перезаписи 331-МБ файла: кэш остаётся
    побайтово равным официальному снимку, а ``manifest.json`` сохраняет его
    настоящий SHA-256. Количество заменённых байтов доступно в :attr:`removed`
    и попадает в лог и манифест.
    """

    def __init__(self, raw: Any, illegal: bytes = _ILLEGAL_XML_BYTES) -> None:
        self._raw = raw
        self._illegal = illegal
        self.removed = 0

    def read(self, size: int = -1) -> bytes:
        """Прочитать блок источника и заменить в нём недопустимые байты."""
        data = self._raw.read(size)
        if not data:
            return data
        illegal_count = len(data) - len(data.translate(None, self._illegal))
        if illegal_count:
            self.removed += illegal_count
            return data.translate(_ILLEGAL_XML_REPLACE_TABLE)
        return data


@dataclass(frozen=True)
class _PassResult:
    """Итог одного прохода потокового разбора дампа."""

    rows: list[dict[str, Any]]
    scanned: int
    matched: int
    skipped: int
    sanitized_bytes: int


# ---------------------------------------------------------------------------
# Общие вспомогательные функции
# ---------------------------------------------------------------------------
def _iso_now() -> str:
    """Вернуть текущий момент в локальной зоне в формате ISO 8601."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _iso_from_mtime(path: Path) -> str:
    """Вернуть время последнего изменения файла в формате ISO 8601."""
    try:
        timestamp = path.stat().st_mtime
    except OSError:  # pragma: no cover - файл исчез между проверками
        return _iso_now()
    return datetime.fromtimestamp(timestamp).astimezone().isoformat(timespec="seconds")


def _sha256_file(path: Path, *, chunk_size: int = _CHUNK_SIZE) -> str:
    """Потоково посчитать SHA-256 файла (не загружая его в память)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _local_name(tag: Any) -> str:
    """Вернуть имя тега без XML-namespace (``{ns}tag`` → ``tag``)."""
    text = str(tag)
    return text.rsplit("}", 1)[-1] if "}" in text else text


def _http_timeout(read_timeout: float) -> tuple[float, float]:
    """Собрать пару ``(connect, read)`` тайм-аутов для запроса."""
    resolved = max(1.0, float(read_timeout))
    return (min(_CONNECT_TIMEOUT_S, resolved), resolved)


def _validate_dataset_id(dataset_id: str) -> str:
    """Проверить идентификатор датасета и вернуть его без изменений.

    Идентификатор попадает в URL и в имя файла кэша, поэтому допускаются
    только буквы, цифры, точка, дефис и подчёркивание.
    """
    if not isinstance(dataset_id, str):
        raise ValueError(f"Идентификатор датасета должен быть строкой, получено {type(dataset_id)!r}")
    value = dataset_id.strip()
    if not value or not _DATASET_ID_RE.match(value):
        raise ValueError(
            f"Некорректный идентификатор датасета {dataset_id!r}: "
            "допустимы латинские буквы, цифры, '.', '_' и '-'"
        )
    return value


# ---------------------------------------------------------------------------
# Кэш ссылки на актуальный снимок
# ---------------------------------------------------------------------------
def _url_cache_path(dataset_id: str) -> Path:
    """Путь к JSON-файлу кэша ссылки на снимок конкретного датасета."""
    return Path(CACHE_DIR) / f"trudvsem_dump_url_{dataset_id}.json"


def _cache_age_seconds(payload: Mapping[str, Any]) -> float | None:
    """Вернуть возраст записи кэша в секундах (``None``, если он неизвестен)."""
    timestamp = payload.get("retrieved_ts")
    try:
        if timestamp is not None:
            return max(0.0, time.time() - float(timestamp))
    except (TypeError, ValueError):
        pass
    retrieved_at = payload.get("retrieved_at")
    if isinstance(retrieved_at, str):
        try:
            parsed = datetime.fromisoformat(retrieved_at)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return max(0.0, datetime.now(timezone.utc).timestamp() - parsed.timestamp())
    return None


def _read_url_cache(cache_file: Path, dataset_id: str) -> dict[str, Any] | None:
    """Прочитать кэш ссылки; вернуть ``None``, если кэша нет или он испорчен."""
    try:
        if not cache_file.is_file():
            return None
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _LOGGER.warning("trudvsem_dump: кэш URL %s не читается: %s", cache_file, exc)
        return None
    if not isinstance(payload, dict):
        return None
    url = payload.get("url")
    if not isinstance(url, str) or not url.startswith(_OPENDATA_URL_PREFIX):
        _LOGGER.warning("trudvsem_dump: в кэше URL %s некорректная ссылка", cache_file)
        return None
    payload.setdefault("dataset_id", dataset_id)
    return payload


def _write_url_cache(cache_file: Path, *, dataset_id: str, page_url: str, url: str) -> None:
    """Атомарно сохранить ссылку на снимок в кэш (ошибки не роняют выгрузку)."""
    payload = {
        "dataset_id": dataset_id,
        "page_url": page_url,
        "url": url,
        "retrieved_at": _iso_now(),
        "retrieved_ts": time.time(),
    }
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_file.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temporary, cache_file)
        _LOGGER.info("trudvsem_dump: ссылка на снимок закэширована в %s", cache_file)
    except OSError as exc:
        _LOGGER.warning("trudvsem_dump: не удалось сохранить кэш URL %s: %s", cache_file, exc)


# ---------------------------------------------------------------------------
# Разбор страницы датасета
# ---------------------------------------------------------------------------
def _regex_dataversions(content: bytes) -> list[tuple[str, str]]:
    """Резервно достать пары ``(source, created)`` регулярными выражениями.

    Используется, если страница датасета перестала быть корректным XML: тогда
    это хотя бы частично защищает от смены обёртки HTML-страницы.
    """
    text = content.decode("utf-8", "replace")
    pairs: list[tuple[str, str]] = []
    for block in _DATAVERSION_BLOCK_RE.findall(text):
        source_match = _SOURCE_RE.search(block)
        if source_match is None:
            continue
        source = _clean(source_match.group(1))
        if not source:
            continue
        created_match = _CREATED_RE.search(block)
        created = _clean(created_match.group(1)) if created_match is not None else ""
        pairs.append((source, created))
    return pairs


def _parse_dataversions(content: bytes) -> list[tuple[str, str]]:
    """Разобрать страницу датасета в список пар ``(source, created)``.

    Основной путь — XML-парсинг (``<dataversion><source>...</source>``),
    резервный — регулярные выражения, если разметку не удалось разобрать как
    XML или если XML не содержит ``dataversion``.
    """
    pairs: list[tuple[str, str]] = []
    try:
        root = ET.fromstring(content)
    except ET.ParseError:
        _LOGGER.debug("trudvsem_dump: страница датасета не XML, пробую regex-разбор")
        return _regex_dataversions(content)

    for element in root.iter():
        if _local_name(element.tag) != "dataversion":
            continue
        source = ""
        created = ""
        for child in element:
            name = _local_name(child.tag)
            if name == "source" and not source:
                source = _clean(child.text)
            elif name == "created" and not created:
                created = _clean(child.text)
        if source:
            pairs.append((source, created))
    if pairs:
        return pairs
    return _regex_dataversions(content)


def _dataversion_timestamp(source: str, created: str) -> str:
    """Нормализовать дату-время снимка для сортировки ``(YYYYMMDDTHHMMSS)``.

    Приоритет — у ``<created>``; если его нет, дата берётся из имени файла
    ``data-20261016T135126-structure-...xml``. Пустая строка сортируется раньше
    любой даты, поэтому «бездатные» снимки не могут стать последними.
    """
    created_normalized = created if re.fullmatch(r"\d{8}T\d{6}", created.strip()) else ""
    match = _DATE_IN_URL_RE.search(source)
    from_source = match.group(1) if match is not None else ""
    return created_normalized or from_source


def _extract_latest_source(content: bytes, page_url: str) -> str:
    """Выбрать ``<source>`` последнего ``<dataversion>`` страницы датасета."""
    dataversions = _parse_dataversions(content)
    if not dataversions:
        raise RuntimeError(
            f"Страница датасета {page_url} не содержит ни одного <dataversion><source> — "
            "формат страницы изменился, актуальную ссылку определить нельзя"
        )

    best_key: tuple[str, str] | None = None
    best_source: str | None = None
    for raw_source, created in dataversions:
        source = urljoin(page_url.rstrip("/") + "/", raw_source.strip())
        if not source.startswith(_OPENDATA_URL_PREFIX):
            _LOGGER.debug(
                "trudvsem_dump: пропускаю ссылку вне %s: %s", OPENDATA_BASE_URL, source
            )
            continue
        key = (_dataversion_timestamp(source, created), source)
        if best_key is None or key > best_key:
            best_key, best_source = key, source

    if best_source is None:
        raise RuntimeError(
            f"Страница датасета {page_url} не содержит ссылок на {OPENDATA_BASE_URL} — "
            "формат страницы изменился, скачать дамп нельзя"
        )
    return best_source


# ---------------------------------------------------------------------------
# Публичная функция: актуальная ссылка на дамп
# ---------------------------------------------------------------------------
def latest_dump_url(
    dataset_id: str = "7710538364-vacancy_8", *, timeout: float = 90.0
) -> str:
    """Вернуть ссылку на последний (актуальный) XML-снимок датасета.

    Ссылка кэшируется в ``data/cache/trudvsem_dump_url_<dataset_id>.json`` на
    24 часа, поэтому повторный запуск пайплайна не скачивает страницу датасета
    (в ней тысячи ``<dataversion>``) заново. Если сеть недоступна или страница
    датасета изменилась, но кэш существует (даже просроченный), возвращается
    закэшированная ссылка: устаревший на день снимок лучше, чем отсутствие
    данных.

    Параметры
    ---------
    dataset_id:
        Идентификатор датасета на портале (например, ``7710538364-vacancy_8``).
    timeout:
        Тайм-аут чтения страницы датасета, секунды (по умолчанию 90).

    Возвращает
    ----------
    str
        Абсолютный URL XML-снимка на ``https://opendata.trudvsem.ru/``.

    Исключения
    ----------
    RuntimeError
        Сеть недоступна и кэша нет; страница вернула ошибку; формат страницы
        изменился или в ней нет ссылок на портал.
    ValueError
        Некорректный ``dataset_id``.
    """
    dataset_id = _validate_dataset_id(dataset_id)
    cache_file = _url_cache_path(dataset_id)
    cached = _read_url_cache(cache_file, dataset_id)

    if cached is not None:
        age = _cache_age_seconds(cached)
        if age is not None and age <= _URL_CACHE_TTL_S:
            _LOGGER.info(
                "trudvsem_dump: ссылка на снимок взята из кэша %s (возраст %.1f ч)",
                cache_file,
                age / 3600.0,
            )
            return str(cached["url"])

    page_url = f"{OPENDATA_BASE_URL.rstrip('/')}/{dataset_id}"
    _LOGGER.info("trudvsem_dump: запрашиваю страницу датасета %s", page_url)
    try:
        response = requests.get(
            page_url,
            headers={"User-Agent": _USER_AGENT, "Accept-Encoding": "identity"},
            timeout=_http_timeout(float(timeout)),
        )
    except requests.RequestException as exc:
        if cached is not None:
            _LOGGER.warning(
                "trudvsem_dump: сеть недоступна (%s), использую устаревший кэш ссылки",
                exc,
            )
            return str(cached["url"])
        raise RuntimeError(
            f"Не удалось получить страницу датасета {page_url}: {exc}"
        ) from exc

    try:
        status = int(response.status_code)
        if status != 200:
            if cached is not None:
                _LOGGER.warning(
                    "trudvsem_dump: страница %s вернула HTTP %s, использую кэш",
                    page_url,
                    status,
                )
                return str(cached["url"])
            raise RuntimeError(
                f"Страница датасета {page_url} вернула HTTP {status}"
            )
        content = response.content
    finally:
        response.close()

    try:
        source = _extract_latest_source(content, page_url)
    except RuntimeError:
        if cached is not None:
            _LOGGER.warning(
                "trudvsem_dump: не удалось разобрать страницу %s, использую кэш",
                page_url,
            )
            return str(cached["url"])
        raise

    _write_url_cache(
        cache_file, dataset_id=dataset_id, page_url=page_url, url=source
    )
    _LOGGER.info("trudvsem_dump: актуальный снимок датасета %s: %s", dataset_id, source)
    return source


# ---------------------------------------------------------------------------
# Загрузка дампа
# ---------------------------------------------------------------------------
class _TransientDownloadError(RuntimeError):
    """Временная ошибка загрузки: имеет смысл повторить попытку (с докачкой)."""


class _RestartDownloadError(_TransientDownloadError):
    """Временная ошибка, после которой недокачанный ``.part`` нужно удалить.

    Так обрабатывается HTTP 416: сервер считает запрошенный диапазон
    недопустимым (например, ``.part`` повреждён или длиннее файла на сервере),
    поэтому докачка невозможна — загрузку надо начать с нуля.
    """


@dataclass(frozen=True)
class _DumpDownload:
    """Результат скачивания дампа вместе с метаданными для ``manifest.json``."""

    path: Path
    url: str
    size_bytes: int
    sha256: str
    downloaded_at: str
    reused: bool


def _content_length(response: Any) -> int | None:
    """Разобрать ``Content-Length`` ответа (``None``, если заголовка нет)."""
    value = response.headers.get("Content-Length")
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _content_range_total(response: Any) -> int | None:
    """Разобрать полный размер файла из ``Content-Range: bytes a-b/total``."""
    value = response.headers.get("Content-Range")
    if not value:
        return None
    match = re.search(r"/(\d+)\s*$", str(value))
    if match is None:
        return None
    try:
        return int(match.group(1))
    except ValueError:  # pragma: no cover - защита от экзотики
        return None


def _download_once(url: str, part: Path, *, chunk_size: int) -> None:
    """Одна попытка потокового скачивания в ``<dest>.part`` с докачкой по Range.

    Если файл ``.part`` уже существует, запрашивается диапазон
    ``bytes=<размер>-``; сервер, поддерживающий докачку, отвечает HTTP 206.
    Если сервер проигнорировал ``Range`` (HTTP 200), файл перезаписывается
    с нуля. После записи размер сверяется с ожидаемым — обрыв соединения
    превращается во временную ошибку, которую вызывающий код повторит.
    """
    offset = part.stat().st_size if part.is_file() else 0
    headers = {"User-Agent": _USER_AGENT, "Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
        _LOGGER.info(
            "trudvsem_dump: докачиваю %s с %d байт", part.name, offset
        )

    try:
        response = requests.get(
            url,
            headers=headers,
            stream=True,
            timeout=(_CONNECT_TIMEOUT_S, _READ_TIMEOUT_S),
        )
    except requests.RequestException as exc:
        raise _TransientDownloadError(f"сетевая ошибка при запросе: {exc}") from exc

    written = 0
    total: int | None = None
    started = time.perf_counter()
    try:
        status = int(response.status_code)
        if status == 200:
            if offset:
                _LOGGER.warning(
                    "trudvsem_dump: сервер проигнорировал Range — начинаю заново"
                )
            offset = 0
            mode = "wb"
            total = _content_length(response)
        elif status == 206:
            mode = "ab" if offset else "wb"
            total = _content_range_total(response)
        elif status == 416:
            raise _RestartDownloadError(
                f"HTTP 416: диапазон bytes={offset}- не принят сервером"
            )
        elif status in (408, 425, 429) or 500 <= status < 600:
            raise _TransientDownloadError(f"HTTP {status} (временная ошибка сервера)")
        else:
            raise RuntimeError(f"Дамп {url} недоступен: HTTP {status}")

        progress_mark = offset
        with part.open(mode) as handle:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                handle.write(chunk)
                written += len(chunk)
                done = offset + written
                if done - progress_mark >= _PROGRESS_LOG_BYTES:
                    progress_mark = done
                    if total:
                        _LOGGER.info(
                            "trudvsem_dump: загружено %.1f из %.1f МБ",
                            done / 1024 / 1024,
                            total / 1024 / 1024,
                        )
                    else:
                        _LOGGER.info(
                            "trudvsem_dump: загружено %.1f МБ",
                            done / 1024 / 1024,
                        )
    finally:
        response.close()

    final_size = part.stat().st_size if part.is_file() else 0
    if total is not None and final_size != total:
        raise _TransientDownloadError(
            f"получено {final_size} из {total} байт — соединение оборвалось"
        )
    elapsed = max(0.001, time.perf_counter() - started)
    _LOGGER.debug(
        "trudvsem_dump: блок загрузки завершён: %.1f МБ за %.1f с (%.1f МБ/с)",
        (final_size - offset) / 1024 / 1024,
        elapsed,
        (written / 1024 / 1024) / elapsed,
    )


def _download_with_hash(
    url: str, dest: Path, *, force: bool = False, chunk_size: int = _CHUNK_SIZE
) -> _DumpDownload:
    """Скачать дамп в ``dest`` (при необходимости) и вернуть метаданные.

    Повторная загрузка не выполняется, если ``dest`` существует, больше
    :data:`_MIN_COMPLETE_DUMP_BYTES` и не задан ``force``. Запись атомарная:
    данные пишутся в ``<dest>.part`` и переименовываются только после успешной
    проверки размера, поэтому частично скачанный файл никогда не выглядит как
    готовый дамп. SHA-256 считается потоково по готовому файлу.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f"{dest.name}.part")

    if not force and dest.is_file():
        existing_size = dest.stat().st_size
        if existing_size > _MIN_COMPLETE_DUMP_BYTES:
            digest = _sha256_file(dest)
            _LOGGER.info(
                "trudvsem_dump: использую уже скачанный дамп %s (%.1f МБ)",
                dest,
                existing_size / 1024 / 1024,
            )
            return _DumpDownload(
                path=dest,
                url=url,
                size_bytes=existing_size,
                sha256=digest,
                downloaded_at=_iso_from_mtime(dest),
                reused=True,
            )
        _LOGGER.warning(
            "trudvsem_dump: файл %s слишком мал (%.1f МБ) — перекачиваю",
            dest,
            existing_size / 1024 / 1024,
        )
        dest.unlink(missing_ok=True)
    if force:
        part.unlink(missing_ok=True)

    _LOGGER.info("trudvsem_dump: скачиваю дамп %s -> %s", url, dest)
    last_error: Exception | None = None
    for attempt in range(1, _DOWNLOAD_ATTEMPTS + 1):
        try:
            _download_once(url, part, chunk_size=chunk_size)
            last_error = None
            break
        except _RestartDownloadError as exc:
            last_error = exc
            _LOGGER.warning(
                "trudvsem_dump: попытка %d/%d не удалась (%s), начинаю загрузку заново",
                attempt,
                _DOWNLOAD_ATTEMPTS,
                exc,
            )
            part.unlink(missing_ok=True)
            if attempt < _DOWNLOAD_ATTEMPTS:
                time.sleep(_DOWNLOAD_RETRY_DELAY_S * attempt)
        except (_TransientDownloadError, requests.RequestException) as exc:
            last_error = exc
            _LOGGER.warning(
                "trudvsem_dump: попытка %d/%d не удалась: %s",
                attempt,
                _DOWNLOAD_ATTEMPTS,
                exc,
            )
            if attempt < _DOWNLOAD_ATTEMPTS:
                time.sleep(_DOWNLOAD_RETRY_DELAY_S * attempt)
        except OSError as exc:
            raise RuntimeError(
                f"Не удалось записать дамп {url} в {dest}: {exc}"
            ) from exc

    if last_error is not None:
        raise RuntimeError(
            f"Не удалось скачать дамп {url} за {_DOWNLOAD_ATTEMPTS} попыток: {last_error}"
        ) from last_error

    if not part.is_file() or part.stat().st_size == 0:
        raise RuntimeError(f"После загрузки {url} файл {part} пуст или отсутствует")

    size_bytes = part.stat().st_size
    digest = _sha256_file(part)
    os.replace(part, dest)
    downloaded_at = _iso_now()
    _LOGGER.info(
        "trudvsem_dump: загрузка завершена: %.1f МБ, sha256=%s",
        size_bytes / 1024 / 1024,
        digest,
    )
    return _DumpDownload(
        path=dest,
        url=url,
        size_bytes=size_bytes,
        sha256=digest,
        downloaded_at=downloaded_at,
        reused=False,
    )


def download_dump(
    url: str, dest: Path, *, force: bool = False, chunk_size: int = 1 << 20
) -> Path:
    """Потоково скачать XML-дамп по ссылке в файл ``dest``.

    Данные пишутся блоками в ``<dest>.part`` (прогресс логируется примерно
    каждые 50 МБ), затем файл атомарно переименовывается в ``dest``. При
    обрыве соединения загрузка повторяется до трёх раз; если сервер поддерживает
    ``Range`` (HTTP 206), недокачанный хвост докачивается, иначе файл качается
    заново.

    Параметры
    ---------
    url:
        Прямая ссылка на XML-снимок (см. :func:`latest_dump_url`).
    dest:
        Путь итогового файла.
    force:
        Перекачать дамп, даже если ``dest`` уже существует.
    chunk_size:
        Размер блока чтения/записи в байтах.

    Возвращает
    ----------
    Path
        Тот же путь ``dest`` после успешной загрузки.

    Исключения
    ----------
    RuntimeError
        Дамп недоступен (HTTP-ошибка без повторов или все попытки исчерпаны).
    """
    return _download_with_hash(
        url, Path(dest), force=force, chunk_size=chunk_size
    ).path


# ---------------------------------------------------------------------------
# Публичная функция: код региона для известного датасета
# ---------------------------------------------------------------------------
def region_code_from_dataset(dataset_id: str) -> str | None:
    """Вернуть код региона (``RegionConfig.code_trudvsem``) для датасета.

    Соответствие строится по :data:`DATASET_IDS` и профилям
    :data:`config.REGIONS`: датасет — это округ, поэтому «код датасета» в явном
    виде не существует, а для известных регионов проекта его можно вывести.
    Если датасет не связан ни с одним регионом проекта, возвращается ``None``.
    """
    for region in REGIONS.values():
        if DATASET_IDS.get(region.key) == dataset_id:
            return region.code_trudvsem
    return None


# ---------------------------------------------------------------------------
# Парсер дампа
# ---------------------------------------------------------------------------
def _children_map(element: ET.Element) -> dict[str, ET.Element]:
    """Собрать прямых потомков элемента в словарь «локальное имя тега → узел»."""
    children: dict[str, ET.Element] = {}
    for child in element:
        children.setdefault(_local_name(child.tag), child)
    return children


def _child_text(element: ET.Element, name: str) -> str:
    """Вернуть очищенный текст первого прямого потомка с именем ``name``."""
    for child in element:
        if _local_name(child.tag) == name:
            return _clean(child.text)
    return ""


def _children_text(children: Mapping[str, ET.Element], name: str) -> str:
    """Вернуть очищенный текст прямого потомка ``name`` (пустая строка, если нет)."""
    element = children.get(name)
    if element is None:
        return ""
    return _clean(element.text)


def _geo_coords(children: Mapping[str, ET.Element]) -> tuple[float | None, float | None]:
    """Достать ``(широта, долгота)`` из блока ``<geo>`` (или ``(None, None)``)."""
    geo = children.get("geo")
    if geo is None:
        return None, None
    latitude = _safe_coord(_child_text(geo, "latitude"), "lat")
    longitude = _safe_coord(_child_text(geo, "longitude"), "lon")
    return latitude, longitude


def _education_level(children: Mapping[str, ET.Element]) -> str:
    """Собрать исходный уровень образования из ``<educationRequirements>``."""
    element = children.get("educationRequirements")
    if element is None:
        return ""
    levels = [
        _clean(child.text)
        for child in element
        if _local_name(child.tag) == "educationType"
    ]
    levels = [level for level in levels if level]
    if levels:
        return "; ".join(levels)
    return _clean(element.text)


def _employer_name(children: Mapping[str, ET.Element]) -> str:
    """Наименование работодателя: ``fullCompanyName``, затем вложенный ``<company>``."""
    name = _children_text(children, "fullCompanyName")
    if name:
        return name
    company = children.get("company")
    if company is None:
        return ""
    name = _clean(company.text)
    if name:
        return name
    for child in company:
        if _local_name(child.tag) in {"name", "companyName", "shortName"}:
            name = _clean(child.text)
            if name:
                return name
    return ""


def _append_house(address: str, house: str) -> str:
    """Дописать номер дома к адресу, если его там ещё нет."""
    if not address or not house:
        return address
    if re.search(rf"(?<!\d){re.escape(house)}(?!\d)", address):
        return address
    return f"{address}, д. {house}"


def _normalize_date(value: Any) -> str:
    """Привести дату публикации к ``YYYY-MM-DD`` (или вернуть пустую строку)."""
    text = _clean(value)
    if not text:
        return ""
    match = re.match(r"(\d{4})-(\d{2})-(\d{2})", text)
    if match is not None:
        return match.group(0)
    match = re.match(r"(\d{2})\.(\d{2})\.(\d{4})", text)
    if match is not None:
        return f"{match.group(3)}-{match.group(2)}-{match.group(1)}"
    return text


def _json_ready(value: Any) -> Any:
    """Превратить значение из DataFrame в JSON-совместимый скаляр.

    ``NaN``/``NaT`` становятся ``null``, numpy-скаляры — обычными Python-типами,
    даты — строками ISO. Это нужно для записи JSONL без ``NaN`` (невалидный
    JSON) и без экранирования слешей, которое делает ``DataFrame.to_json``.
    """
    if value is None:
        return None
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except (ValueError, AttributeError):  # pragma: no cover - экзотические типы
            pass
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value


class TrudvsemDumpParser(BaseVacancyParser):
    """Полная выгрузка вакансий региона из официального XML-дампа.

    Парсер скачивает (или переиспользует из кэша) XML-снимок датасета
    федерального округа, потоково разбирает его ``ET.iterparse``, оставляет
    только вакансии нужного региона, приводит их к контракту
    :class:`schemas.VacancySchema` и сохраняет результат в
    ``data/raw/trudvsem/<region>_all.csv`` (UTF-8 с BOM),
    ``<region>_all.jsonl`` (по записи на строку) и ``manifest.json``.

    Параметры
    ---------
    region:
        Профиль региона; фильтрация идёт по ``region.code_trudvsem``.
    cache_dir:
        Каталог кэша (по умолчанию ``data/cache``): там лежат URL-кэш и сам
        XML-дамп ``trudvsem_dump_<dataset_id>.xml``.
    raw_dir:
        Каталог результатов (по умолчанию ``data/raw/trudvsem``).
    force_download:
        Перекачать дамп даже при наличии полного файла в кэше.
    dataset_id:
        Датасет федерального округа; по умолчанию берётся из
        :data:`DATASET_IDS` по ключу региона.
    limit:
        Остановиться после N найденных вакансий региона (для тестов и быстрых
        прогонов; ``None`` — обработать весь дамп).
    keep_dump:
        Оставлять ли XML-дамп после успешного разбора (по умолчанию ``True``;
        ``False`` экономит ~331 МБ, но следующий прогон скачает файл заново).
    logger:
        Логгер; по умолчанию — ``logging.getLogger(__name__)``.
    """

    def __init__(
        self,
        region: RegionConfig,
        *,
        cache_dir: Path | None = None,
        raw_dir: Path | None = None,
        force_download: bool = False,
        dataset_id: str | None = None,
        limit: int | None = None,
        keep_dump: bool = True,
        logger: logging.Logger | None = None,
        offline: bool = False,
    ) -> None:
        super().__init__(region, logger=logger if logger is not None else _LOGGER)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else Path(CACHE_DIR)
        self.raw_dir = Path(raw_dir) if raw_dir is not None else Path(RAW_DIR) / "trudvsem"
        self.force_download = bool(force_download)
        self.keep_dump = bool(keep_dump)
        self.offline = offline
        self.limit = max(0, int(limit)) if limit is not None else None
        #: Сколько недопустимых для XML 1.0 байтов заменено при последнем разборе.
        self._sanitized_bytes: int = 0
        #: Режим аварийного восстановления (``None`` — штатный разбор).
        self._recovery_mode: str | None = None

        if dataset_id is None:
            mapped = DATASET_IDS.get(region.key)
            if not mapped:
                raise RuntimeError(
                    f"Для региона {region.key!r} не задан датасет открытых данных. "
                    f"Известные соответствия DATASET_IDS: {sorted(DATASET_IDS)}. "
                    "Добавьте датасет федерального округа региона в DATASET_IDS "
                    "или передайте dataset_id явно."
                )
            self.dataset_id = mapped
        else:
            self.dataset_id = _validate_dataset_id(dataset_id)

        self._dump_path = self.cache_dir / f"trudvsem_dump_{self.dataset_id}.xml"

    # -- свойства и вспомогательные методы ----------------------------------
    @property
    def dump_path(self) -> Path:
        """Путь, по которому хранится (кэшируется) скачанный XML-дамп."""
        return self._dump_path

    def _empty_frame(self) -> pd.DataFrame:
        """Пустой каркас вакансий со всеми колонками, включая дополнительные."""
        frame = VacancySchema.empty()
        for column in _EXTRA_COLUMNS:
            frame[column] = pd.Series(dtype="object")
        return frame

    def _is_region_vacancy(self, children: Mapping[str, ET.Element]) -> bool:
        """Проверить, относится ли вакансия к региону парсера.

        Основной признак — ``<stateRegionCode>``; резервный — код в ссылке
        ``<region resource="...#6600000000000">``. Достаточно совпадения любого
        из них.
        """
        target = self.region.code_trudvsem
        code = _children_text(children, "stateRegionCode")
        if code and code == target:
            return True

        region_element = children.get("region")
        resource = _clean(region_element.get("resource")) if region_element is not None else ""
        if not resource:
            return False
        candidate = resource.rsplit("#", 1)[-1] if "#" in resource else resource
        return candidate == target

    def _vacancy_to_row(self, children: Mapping[str, ET.Element]) -> dict[str, Any] | None:
        """Преобразовать один узел ``<vacancy>`` в строку ``VacancySchema``.

        Возвращает ``None``, если у вакансии нет обязательных полей
        (``<id>`` или ``<vacancyName>``): такие записи не пройдут валидацию схемы.
        """
        vacancy_id = _children_text(children, "id")
        job_name = _children_text(children, "vacancyName")
        if not vacancy_id or not job_name:
            return None

        salary_min = _to_float(_children_text(children, "salaryMin"))
        salary_max = _to_float(_children_text(children, "salaryMax"))
        if salary_min is None or salary_max is None:
            parsed_min, parsed_max = parse_salary_range(_children_text(children, "salary"))
            if salary_min is None:
                salary_min = parsed_min
            if salary_max is None:
                salary_max = parsed_max

        address = _children_text(children, "vacancyAddress")
        address = _append_house(address, _children_text(children, "vacancyAddressHouse"))
        latitude, longitude = _geo_coords(children)
        source_date = _normalize_date(
            _children_text(children, "datePublished")
            or _children_text(children, "changeTime")
        )
        experience = normalize_experience(_children_text(children, "experienceRequirements"))
        education = normalize_education(_education_level(children))
        category = normalize_category(
            _children_text(children, "professionalSphereName"), job_name
        )

        return {
            "id": vacancy_id,
            "job_name": job_name,
            "salary_min": salary_min,
            "salary_max": salary_max,
            "experience": experience,
            "education": education,
            "employer_name": _employer_name(children),
            "address": address,
            "category": category,
            "lat": latitude,
            "lon": longitude,
            "source_date": source_date,
            "city": extract_city_from_address(address, self.region),
            "source": _SOURCE_NAME,
            "code_profession": _children_text(children, "codeProfession"),
            "code_professional_sphere": _children_text(
                children, "codeProfessionalSphere"
            ),
            "vacancy_url": _children_text(children, "vacancyUrl"),
            "region_name": _children_text(children, "regionName"),
            "work_places": _to_float(_children_text(children, "workPlaces")),
            "schedule_type": _children_text(children, "scheduleType"),
            "employment_type": _children_text(children, "busyType"),
            "source_updated_at": _children_text(children, "changeTime"),
            "source_status": _children_text(children, "status"),
        }

    # -- потоковый разбор XML -----------------------------------------------
    def _iterparse_vacancies(self, reader: Any) -> Iterator[ET.Element]:
        """Генератор узлов ``<vacancy>`` с очисткой дерева (паттерн iterparse).

        События запрашиваются как ``("start", "end")``, а не ``("end",)``:
        ссылка на корневой элемент в CPython заполняется только на
        ``start``-событии, без неё нельзя вызвать стандартную очистку
        ``root.clear()`` — иначе память росла бы вместе с числом вакансий.
        Обработка каждого узла выполняется вызывающим кодом на ``end``.
        """
        root: ET.Element | None = None
        context = ET.iterparse(reader, events=("start", "end"))
        try:
            for event, element in context:
                if event == "start":
                    if root is None:
                        root = element
                    continue
                if _local_name(element.tag) != "vacancy":
                    continue
                try:
                    yield element
                finally:
                    # Стандартная для iterparse очистка: сам узел и все уже
                    # разобранные дети корня, чтобы дерево не росло.
                    element.clear()
                    if root is not None:
                        root.clear()
        finally:
            del context

    def _parse_pass(self, path: Path, *, sanitize: bool) -> _PassResult:
        """Один проход по XML: потоково собрать строки вакансий региона.

        ``sanitize=True`` включает потоковую замену недопустимых для XML 1.0
        управляющих байтов (см. :class:`_SanitizingReader`). Исключение
        ``ET.ParseError`` не подавляется: вызывающий код переходит к
        восстановлению с нуля.
        """
        rows: list[dict[str, Any]] = []
        scanned = 0
        matched = 0
        skipped = 0
        limit = self.limit
        started = time.perf_counter()

        with Path(path).open("rb") as raw_handle:
            sanitizer: _SanitizingReader | None = None
            if sanitize:
                sanitizer = _SanitizingReader(raw_handle)
                reader: Any = sanitizer
            else:
                reader = raw_handle
            for element in self._iterparse_vacancies(reader):
                scanned += 1
                children = _children_map(element)
                if self._is_region_vacancy(children):
                    row = self._vacancy_to_row(children)
                    if row is None:
                        skipped += 1
                    else:
                        rows.append(row)
                        matched += 1
                        if matched % _PROGRESS_EVERY_VACANCIES == 0:
                            self.logger.info(
                                "trudvsem_dump: обработано %d вакансий региона "
                                "(отсканировано %d, %.1f с)",
                                matched,
                                scanned,
                                time.perf_counter() - started,
                            )
                if limit is not None and matched >= limit:
                    self.logger.info(
                        "trudvsem_dump: достигнут limit=%d — разбор дампа остановлен",
                        limit,
                    )
                    break

        sanitized_bytes = sanitizer.removed if sanitizer is not None else 0
        if sanitized_bytes:
            self.logger.warning(
                "trudvsem_dump: в XML дампа найдено и заменено пробелом %d "
                "недопустимых управляющих символов (XML 1.0)",
                sanitized_bytes,
            )
        self.logger.info(
            "trudvsem_dump: разбор дампа завершён за %.1f с: отсканировано %d, "
            "вакансий региона %d, пропущено невалидных %d, санировано байтов %d",
            time.perf_counter() - started,
            scanned,
            matched,
            skipped,
            sanitized_bytes,
        )
        return _PassResult(
            rows=rows,
            scanned=scanned,
            matched=matched,
            skipped=skipped,
            sanitized_bytes=sanitized_bytes,
        )

    def _parse_pass_lxml(self, path: Path) -> _PassResult:
        """Аварийный разбор через ``lxml`` с ``recover=True`` (если установлен)."""
        from lxml import etree as lxml_etree  # локальный импорт: зависимость опциональна

        rows: list[dict[str, Any]] = []
        scanned = 0
        matched = 0
        skipped = 0
        limit = self.limit
        started = time.perf_counter()

        root = None
        context = lxml_etree.iterparse(
            str(path), events=("end",), recover=True, huge_tree=True
        )
        for _event, element in context:
            if root is None:
                root = getattr(context, "root", None)
            if _local_name(element.tag) != "vacancy":
                continue
            scanned += 1
            children = _children_map(element)
            if self._is_region_vacancy(children):
                row = self._vacancy_to_row(children)
                if row is None:
                    skipped += 1
                else:
                    rows.append(row)
                    matched += 1
            element.clear()
            if root is not None:
                root.clear()
            if limit is not None and matched >= limit:
                break

        self.logger.info(
            "trudvsem_dump: аварийный разбор через lxml завершён за %.1f с: "
            "отсканировано %d, вакансий региона %d, пропущено %d",
            time.perf_counter() - started,
            scanned,
            matched,
            skipped,
        )
        return _PassResult(
            rows=rows,
            scanned=scanned,
            matched=matched,
            skipped=skipped,
            sanitized_bytes=0,
        )

    def _repair_xml_to_temp(self, path: Path) -> tuple[Path, int]:
        """Потоково «починить» XML во временном файле (аварийный резерв).

        Заменяет недопустимые управляющие байты пробелом и экранирует «голые»
        амперсанды. Исходный кэш-файл не изменяется. Возвращает пару
        ``(путь к временному файлу, число заменённых управляющих байтов)``.
        """
        source_path = Path(path)
        temp_path = source_path.with_name(f"{source_path.name}.repaired.tmp")
        replaced = 0
        carry = b""
        try:
            with source_path.open("rb") as source, temp_path.open("wb") as target:
                while True:
                    chunk = source.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    data = carry + chunk
                    # Хвост с незавершённой сущностью придержим до следующего блока.
                    cut = len(data)
                    ampersand = data.rfind(b"&", max(0, len(data) - 32))
                    if ampersand != -1 and b";" not in data[ampersand:]:
                        cut = ampersand
                    head, carry = data[:cut], data[cut:]
                    replaced += len(head) - len(head.translate(None, _ILLEGAL_XML_BYTES))
                    fixed = head.translate(_ILLEGAL_XML_REPLACE_TABLE)
                    target.write(_BARE_AMPERSAND_RE.sub(b"&amp;", fixed))
                if carry:
                    replaced += len(carry) - len(carry.translate(None, _ILLEGAL_XML_BYTES))
                    fixed = carry.translate(_ILLEGAL_XML_REPLACE_TABLE)
                    target.write(_BARE_AMPERSAND_RE.sub(b"&amp;", fixed))
        except OSError as exc:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:  # pragma: no cover - защита от экзотики
                pass
            raise RuntimeError(
                f"Не удалось подготовить исправленную копию дампа {source_path}: {exc}"
            ) from exc
        self.logger.warning(
            "trudvsem_dump: XML «отремонтирован» во временном файле %s "
            "(заменено управляющих байтов: %d)",
            temp_path,
            replaced,
        )
        return temp_path, replaced

    def _recover_pass(self, path: Path, primary_error: Exception) -> _PassResult:
        """Повторный разбор после ``ET.ParseError``: lxml либо ремонт в temp-файл.

        Строки, собранные до сбоя, отбрасываются: восстановление начинается с
        нуля, чтобы не получить полупустую выгрузку. Если ``lxml`` установлен,
        используется его ``recover=True``; иначе файл потоково «ремонтируется»
        во временную копию и разбирается заново.
        """
        self.logger.warning(
            "trudvsem_dump: штатный разбор XML упал (%s); собранные до сбоя "
            "строки отброшены — пробую восстановление с нуля",
            primary_error,
        )

        try:
            from lxml import etree as _lxml_etree  # noqa: F401  (проверка наличия)
        except ImportError:
            lxml_available = False
        else:
            lxml_available = True

        if lxml_available:
            try:
                result = self._parse_pass_lxml(Path(path))
                self._recovery_mode = "lxml_recover"
                self.logger.warning(
                    "trudvsem_dump: восстановление через lxml (recover=True) "
                    "разобрало %d вакансий региона",
                    result.matched,
                )
                return result
            except Exception as exc:  # noqa: BLE001 - резерв не должен скрывать причину
                self.logger.warning(
                    "trudvsem_dump: lxml-восстановление не удалось: %s", exc
                )

        temp_path, replaced = self._repair_xml_to_temp(Path(path))
        try:
            result = self._parse_pass(temp_path, sanitize=True)
        finally:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:  # pragma: no cover - защита от экзотики
                pass
        self._recovery_mode = "temp_sanitize"
        return _PassResult(
            rows=result.rows,
            scanned=result.scanned,
            matched=result.matched,
            skipped=result.skipped,
            sanitized_bytes=replaced + result.sanitized_bytes,
        )

    def _stream_dump(
        self, path: Path
    ) -> tuple[list[dict[str, Any]], int, int, int]:
        """Потоково разобрать XML-дамп в строки вакансий региона.

        Возвращает кортеж ``(строки, отсканировано, совпало по региону,
        пропущено как невалидные)``. Потоковая санация управляющих байтов
        обычно решает проблему ещё до expat; если XML сломан иначе, включается
        аварийный разбор (:meth:`_recover_pass`), поэтому одна битая запись не
        обнуляет всю выгрузку.
        """
        started = time.perf_counter()
        try:
            result = self._parse_pass(Path(path), sanitize=True)
        except ET.ParseError as exc:
            result = self._recover_pass(Path(path), exc)

        self._sanitized_bytes = result.sanitized_bytes
        self.logger.info(
            "trudvsem_dump: дамп разобран за %.1f с (режим восстановления: %s)",
            time.perf_counter() - started,
            self._recovery_mode or "штатный",
        )
        return result.rows, result.scanned, result.matched, result.skipped

    # -- сохранение результатов ---------------------------------------------
    def _read_manifest(self, path: Path) -> dict[str, Any] | None:
        """Прочитать прежний ``manifest.json`` (если он есть и корректен)."""
        try:
            if not path.is_file():
                return None
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self.logger.warning("trudvsem_dump: manifest %s не читается: %s", path, exc)
            return None
        return payload if isinstance(payload, dict) else None

    def _write_manifest(self, path: Path, payload: dict[str, Any]) -> None:
        """Атомарно записать ``manifest.json``, дополнив его историей прогонов.

        Прежний манифест не затирается молча: сведения о прошлом прогоне
        уходят в ``history``, а счётчик ``run_count`` увеличивается. Ошибка
        записи манифеста не прерывает выгрузку — сами данные уже сохранены.
        """
        existing = self._read_manifest(path)
        history: list[dict[str, Any]] = []
        run_count = 1
        if existing is not None:
            raw_history = existing.get("history")
            if isinstance(raw_history, list):
                history = [item for item in raw_history if isinstance(item, dict)][-19:]
            previous = {
                "dataset_id": existing.get("dataset_id"),
                "region": existing.get("region"),
                "generated_at": existing.get("generated_at"),
                "unique_ids": existing.get("unique_ids"),
                "source_url": existing.get("source_url"),
            }
            if previous.get("generated_at"):
                history.append(previous)
            try:
                run_count = int(existing.get("run_count") or 1) + 1
            except (TypeError, ValueError):
                run_count = 2
        payload["history"] = history
        payload["run_count"] = run_count

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            os.replace(temporary, path)
            self.logger.info("trudvsem_dump: манифест сохранён в %s", path)
        except OSError as exc:
            self.logger.warning(
                "trudvsem_dump: не удалось сохранить manifest %s: %s", path, exc
            )

    @staticmethod
    def _write_jsonl(frame: pd.DataFrame, path: Path) -> None:
        """Записать DataFrame в JSONL: ровно одна JSON-запись на строку (UTF-8)."""
        with Path(path).open("w", encoding="utf-8") as handle:
            for record in frame.to_dict(orient="records"):
                payload = {key: _json_ready(value) for key, value in record.items()}
                handle.write(json.dumps(payload, ensure_ascii=False))
                handle.write("\n")

    def _save_artifacts(
        self,
        frame: pd.DataFrame,
        *,
        download: _DumpDownload,
        source_url: str,
        scanned: int,
        matched: int,
        duplicates: int,
        skipped: int,
    ) -> None:
        """Сохранить CSV (UTF-8 с BOM), JSONL и ``manifest.json``."""
        csv_path = self.raw_dir / f"{self.region.key}_all.csv"
        jsonl_path = self.raw_dir / f"{self.region.key}_all.jsonl"
        frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
        self._write_jsonl(frame, jsonl_path)
        self.logger.info(
            "trudvsem_dump: сохранено %d строк: %s, %s",
            len(frame),
            csv_path,
            jsonl_path,
        )

        manifest: dict[str, Any] = {
            "dataset_id": self.dataset_id,
            "source_url": source_url,
            "downloaded_at": download.downloaded_at,
            "dump_size_bytes": download.size_bytes,
            # SHA-256 именно официального файла: потоковая санация кэш не меняет.
            "dump_sha256": download.sha256,
            "dump_path": str(download.path),
            "dump_reused": download.reused,
            "sanitized": bool(self._sanitized_bytes),
            "sanitized_bytes_replaced": int(self._sanitized_bytes),
            "parse_recovery": self._recovery_mode,
            "region": self.region.key,
            "region_name": self.region.name,
            "region_code": self.region.code_trudvsem,
            "total_in_dump_filtered": matched,
            "total_in_dump_scanned": scanned,
            "unique_ids": len(frame),
            "duplicates_dropped": duplicates,
            "skipped_invalid": skipped,
            "limit": self.limit,
            "columns": list(frame.columns),
            "outputs": {"csv": str(csv_path), "jsonl": str(jsonl_path)},
            "generated_at": _iso_now(),
        }
        self._write_manifest(self.raw_dir / "manifest.json", manifest)

    # -- публичный вход ------------------------------------------------------
    def _parse_impl(self) -> pd.DataFrame:
        """Скачать актуальный дамп, разобрать его и сохранить результаты."""
        started = time.perf_counter()
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.logger.info(
            "trudvsem_dump: старт (регион %s, код %s, датасет %s, limit=%s)",
            self.region.name,
            self.region.code_trudvsem,
            self.dataset_id,
            self.limit,
        )

        if self.limit is not None and self.limit <= 0:
            self.logger.warning("trudvsem_dump: limit=%d — загрузка не требуется", self.limit)
            return self._empty_frame()

        previous = {}
        manifest_path = self.raw_dir / "manifest.json"
        if manifest_path.exists():
            try:
                previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                pass
        if self.offline:
            if not self._dump_path.is_file():
                raise FileNotFoundError(f"Нет локального XML-дампа: {self._dump_path}")
            source_url = previous.get("source_url")
            if not source_url:
                raise RuntimeError("Для офлайн-разбора требуется manifest.json с источником снимка")
            download = _DumpDownload(
                path=self._dump_path, url=source_url, size_bytes=self._dump_path.stat().st_size,
                sha256=_sha256_file(self._dump_path), downloaded_at=_iso_from_mtime(self._dump_path), reused=True,
            )
        else:
            source_url = latest_dump_url(self.dataset_id)
            changed = bool(previous.get("source_url") and previous["source_url"] != source_url)
            download = _download_with_hash(
                source_url, self._dump_path, force=self.force_download or changed
            )
        self.logger.info(
            "trudvsem_dump: дамп готов (%s, %.1f МБ, sha256=%s)",
            download.path,
            download.size_bytes / 1024 / 1024,
            download.sha256,
        )

        rows, scanned, matched, skipped = self._stream_dump(download.path)

        duplicates = 0
        if rows:
            raw_frame = pd.DataFrame(rows)
            duplicates = int(raw_frame.duplicated(subset=["id"], keep="first").sum())
            frame = VacancySchema.validate(
                raw_frame.drop_duplicates(subset=["id"], keep="first").reset_index(drop=True)
            )
            if duplicates:
                self.logger.info(
                    "trudvsem_dump: отброшено дубликатов по id: %d", duplicates
                )
        else:
            frame = self._empty_frame()

        self._save_artifacts(
            frame,
            download=download,
            source_url=source_url,
            scanned=scanned,
            matched=matched,
            duplicates=duplicates,
            skipped=skipped,
        )

        if not self.keep_dump:
            try:
                download.path.unlink(missing_ok=True)
                self.logger.info(
                    "trudvsem_dump: XML-дамп удалён (keep_dump=False): %s", download.path
                )
            except OSError as exc:
                self.logger.warning(
                    "trudvsem_dump: не удалось удалить XML-дамп %s: %s",
                    download.path,
                    exc,
                )

        self.logger.info(
            "trudvsem_dump: готово: строк %d, отсканировано %d, вакансий региона %d, "
            "дубликатов %d, пропущено %d, время %.1f с",
            len(frame),
            scanned,
            matched,
            duplicates,
            skipped,
            time.perf_counter() - started,
        )
        return frame
