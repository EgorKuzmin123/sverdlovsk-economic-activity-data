"""Слой Extract ETL-пайплайна «Экономическая активность региона».

Модуль реализует четыре источника данных:

* :class:`OSMParser` — объекты инфраструктуры OpenStreetMap. Основной канал —
  Overpass API с ротацией зеркал и повторами, резервный — официальный OSM API
  (`/api/0.6/map`) по рамкам ключевых городов региона;
* :class:`TrudvsemParser` — вакансии портала «Работа в России» (offset/limit);
* :class:`HhParser` — вакансии HeadHunter (OAuth ``client_credentials`` и
  page/per_page);
* :class:`CBRParser` — справочник кредитных организаций ЦБ РФ (XML_bic.asp).

Все парсеры наследуют :class:`BaseParser` и возвращают ``pandas.DataFrame``,
проходящий валидацию соответствующей схемой из :mod:`schemas`
(:class:`schemas.VacancySchema` / :class:`schemas.InfrastructureSchema`).
Единая точка входа — шаблонный метод :meth:`BaseParser.parse`, который
вызывает реализацию :meth:`BaseParser._parse_impl`, валидирует результат и
логирует количество строк.

Дополнительно модуль экспортирует чистые офлайн-функции нормализации
(зарплаты, опыт, образование, город, отрасль). Они не обращаются к сети и
используются как самими парсерами, так и тестами — это позволяет проверять
логику разбора без живых запросов.

Геокодер подключается через duck-typing (объект может быть любым). Парсеры
используют такие методы, если они есть у переданного объекта:

* ``extract_city(address: str) -> str | None`` — город из строки адреса;
* ``reverse_geocode(lat: float, lon: float) -> str | None`` — адрес/город по
  координатам (возвращается ``display_name`` Nominatim);
* ``geocode(address: str) -> tuple[float, float] | None`` — прямое
  геокодирование.

Если ``geocoder`` не передан (по умолчанию ``None``), парсеры не делают
сетевых запросов к Nominatim: город извлекается только локально по
``region.city_aliases``, координаты остаются пропущенными (схема их допускает).

Модуль импортируется без сети и без побочных эффектов, кроме создания
кэш-каталогов (это делает импорт :mod:`config`).
"""

from __future__ import annotations

import json
import json
import logging
import math
import re
import time
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar, Mapping, Sequence

import pandas as pd
import requests

from config import (
    CACHE_DIR,
    CBR_BIC_URL,
    CBR_CACHE_FILE,
    CBR_CACHE_TTL_HOURS,
    CBR_ENCODING,
    CBR_MAX_RETRIES,
    CBR_TIMEOUT_S,
    GEOCODING_ENABLED,
    HH_BASE_URL,
    HH_CLIENT_ID,
    HH_CLIENT_SECRET,
    HH_MAX_RETRIES,
    HH_MAX_VACANCIES,
    HH_OAUTH_URL,
    HH_PER_PAGE,
    HH_RETRY_DELAY_S,
    HH_TIMEOUT_S,
    HH_TOKEN_FILE,
    HH_USER_AGENT,
    NOMINATIM_MAX_REQUESTS_PER_RUN,
    NOMINATIM_USER_AGENT,
    OSM_API_BBOX_DELTA,
    OSM_API_DELAY_S,
    OSM_API_MAX_BBOXES,
    OSM_API_TIMEOUT_S,
    OSM_API_URL,
    OSM_CATEGORY_TAGS,
    OSM_MODE,
    OVERPASS_ENDPOINTS,
    OVERPASS_MAX_RETRIES,
    OVERPASS_SWITCH_DELAY_S,
    OVERPASS_TIMEOUT_S,
    RAW_DIR,
    TRUDVSEM_BASE_URL,
    TRUDVSEM_FULL_TARGET_COVERAGE,
    TRUDVSEM_MAX_PAGES,
    TRUDVSEM_MAX_RETRIES,
    TRUDVSEM_PAGE_SIZE,
    TRUDVSEM_PARTITION_HARVEST_LIMIT,
    TRUDVSEM_PARTITION_HARVEST_MIN_LEN,
    TRUDVSEM_PARTITION_MAX_REQUESTS,
    TRUDVSEM_PARTITION_MAX_TERMS,
    TRUDVSEM_PARTITION_MIN_PAGE,
    TRUDVSEM_PARTITION_PAGE_SIZE,
    TRUDVSEM_PARTITION_PAUSE_S,
    TRUDVSEM_PARTITION_TERMS,
    TRUDVSEM_PAUSE_S,
    TRUDVSEM_RETRY_DELAY_S,
    TRUDVSEM_TIMEOUT_S,
    RegionConfig,
)
from schemas import DataFrameSchema, InfrastructureSchema, VacancySchema

__all__ = [
    "BaseParser",
    "BaseInfrastructureParser",
    "BaseVacancyParser",
    "OSMParser",
    "TrudvsemParser",
    "TrudvsemPartitionedParser",
    "HhParser",
    "CBRParser",
    "parse_salary_range",
    "normalize_experience",
    "normalize_education",
    "normalize_category",
    "normalize_city",
    "extract_city_from_address",
    "HH_EXPERIENCE_YEARS",
]

_LOGGER = logging.getLogger(__name__)

#: User-Agent по умолчанию (с контактом — требование политики Nominatim/OSM).
DEFAULT_USER_AGENT: str = NOMINATIM_USER_AGENT

#: Тайм-аут чтения Overpass. Ограничивается, чтобы ротация зеркал не «зависала»
#: на одном сервере дольше, чем это разумно для ETL-прогона.
_OVERPASS_READ_TIMEOUT_S: float = float(max(60.0, min(float(OVERPASS_TIMEOUT_S), 120.0)))

#: Типы элементов OSM, которые поддерживает Overpass/OSM API.
_OSM_ELEMENT_TYPES: tuple[str, ...] = ("node", "way", "relation")

#: Скрытый предохранитель API «Работа в России»: запросы с произведением
#: ``offset * limit`` вблизи 10 000 возвращают HTTP 500 (проверено эмпирически:
#: 9 950 — успех, 9 984 — ошибка). Берём 9 900 с запасом.
_TRUDVSEM_OFFSET_GUARD: int = 9900
#: Минимальный размер страницы, после которого глубокую пагинацию прекращаем:
#: иначе число запросов растёт квадратично и сбор становится нецелесообразным.
_TRUDVSEM_MIN_PAGE: int = 10

#: Ограничения резервного OSM API на площадь bbox и число узлов.
#: Официальный сервер отвечает HTTP 400 «too many nodes», если рамка слишком
#: велика, поэтому delta последовательно уменьшается, но не ниже минимума.
OSM_API_MIN_BBOX_DELTA: float = 0.005
OSM_API_BBOX_ATTEMPTS: int = 3

#: Названия по умолчанию, если у объекта в OSM нет тега ``name``.
_FALLBACK_NAMES: dict[str, str] = {
    "bank": "Банк",
    "atm": "Банкомат",
    "industry": "Производство",
    "beauty": "Салон красоты",
    "retail": "Магазин",
}

#: Соответствие кодов опыта HeadHunter количеству лет (середина интервала).
HH_EXPERIENCE_YEARS: dict[str, float] = {
    "noExperience": 0.0,
    "between1And3": 1.5,
    "between3And6": 4.5,
    "moreThan6": 7.0,
}

#: Категория-заглушка для вакансий, отрасль которых определить не удалось.
CATEGORY_OTHER: str = "Другое"

#: Канонические отрасли (единый словарь для статистики и визуализации).
CATEGORY_HEALTHCARE: str = "Здравоохранение и социальное обеспечение"
CATEGORY_TRADE: str = "Торговля и продажи"
CATEGORY_FINANCE: str = "Финансы и страхование"
CATEGORY_ENERGY: str = "Энергетика"
CATEGORY_INDUSTRY: str = "Промышленность и производство"
CATEGORY_CONSTRUCTION: str = "Строительство"
CATEGORY_TRANSPORT: str = "Транспорт и логистика"
CATEGORY_EDUCATION: str = "Образование"
CATEGORY_IT: str = "IT и телекоммуникации"
CATEGORY_ADMIN: str = "Административная работа"
CATEGORY_UNSKILLED: str = "Неквалифицированный труд"
CATEGORY_AGRICULTURE: str = "Сельское хозяйство"
CATEGORY_SERVICES: str = "Услуги и сервис"


# ---------------------------------------------------------------------------
# Общие чистые функции нормализации
# ---------------------------------------------------------------------------
def _clean(value: Any) -> str:
    """Привести произвольное значение к строке без «мусорных» пропусков.

    В отличие от ``str(None)``, пропуски (None/NaN) превращаются в пустую
    строку — это важно, чтобы в схемы не попадали строки ``"nan"``/``"None"``.
    """
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, (dict, list, tuple, set)):
        return str(value).strip()
    try:
        if bool(pd.isna(value)):
            return ""
    except (TypeError, ValueError):  # pragma: no cover - экзотические типы
        pass
    return str(value).replace("\u00a0", " ").strip()


def _to_float(value: Any) -> float | None:
    """Аккуратно привести значение к ``float`` (``None``, если не получилось)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = _clean(value).replace(",", ".").replace(" ", "")
        if not text:
            return None
        match = re.search(r"-?\d+(?:\.\d+)?", text)
        if match is None:
            return None
        try:
            number = float(match.group())
        except ValueError:  # pragma: no cover - защита от экзотики
            return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _safe_coord(value: Any, kind: str) -> float | None:
    """Проверить и вернуть координату в допустимом диапазоне.

    ``kind`` — ``"lat"`` (диапазон ±90) или ``"lon"`` (диапазон ±180).
    Невалидные значения превращаются в ``None``, чтобы не ломать схему.
    """
    number = _to_float(value)
    if number is None:
        return None
    limit = 90.0 if kind == "lat" else 180.0
    if not -limit <= number <= limit:
        return None
    return number


_CURRENCY_RE = re.compile(r"(?:руб(?:лей|ля|\.)?|₽|р\.|rub|rur)", re.IGNORECASE)
_FROM_RE = re.compile(r"(?<![а-яa-z])от(?![а-яa-z])", re.IGNORECASE)
_TO_RE = re.compile(r"(?<![а-яa-z])до(?![а-яa-z])", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def parse_salary_range(text: Any) -> tuple[float | None, float | None]:
    """Разобрать зарплатную строку в пару ``(минимум, максимум)``.

    Поддерживаются форматы портала «Работа в России» и HeadHunter:
    ``"от 33000"``, ``"до 50000"``, ``"33000-50000"``, ``"от 30 000 до 50 000"``,
    ``"33000"``. Формулировки ``"по договорённости"`` и пустые значения дают
    ``(None, None)`` — зарплата неизвестна (схема допускает пропуск).
    """
    if text is None:
        return None, None
    if isinstance(text, bool):
        return None, None
    if isinstance(text, (int, float)):
        number = _to_float(text)
        if number is None or number <= 0:
            return None, None
        return number, number

    normalized = _clean(text).lower().replace("\u00a0", " ")
    if not normalized:
        return None, None
    if any(marker in normalized for marker in ("договор", "не указан", "не указана", "нет данных")):
        return None, None

    normalized = _CURRENCY_RE.sub(" ", normalized)
    # Убираем пробелы-разделители тысяч: "30 000" -> "30000".
    normalized = re.sub(r"(?<=\d)\s+(?=\d)", "", normalized)
    normalized = normalized.replace("ё", "е").replace(",", ".")

    numbers = [float(match) for match in _NUMBER_RE.findall(normalized)]
    if not numbers:
        return None, None

    has_from = bool(_FROM_RE.search(normalized))
    has_to = bool(_TO_RE.search(normalized))
    if has_from and has_to and len(numbers) >= 2:
        return numbers[0], numbers[1]
    if has_from:
        return numbers[0], None
    if has_to:
        return None, numbers[0]
    if len(numbers) >= 2:
        low, high = sorted(numbers[:2])
        return low, high
    return numbers[0], numbers[0]


def normalize_experience(value: Any) -> float | None:
    """Нормализовать требуемый опыт работы в годы.

    Принимает числа, строки вида ``"3"``/``"от 1 года"`` и коды HeadHunter
    (``noExperience`` и т.п.). Значение ограничивается отрезком [0; 60] — это
    диапазон, который допускает :class:`schemas.VacancySchema`. Пропуски
    возвращаются как ``None`` (в DataFrame станут ``NaN``).
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = _clean(value).lower().replace("ё", "е")
        if not text:
            return None
        if text in {"нет", "без опыта", "не требуется", "noexperience", "no experience"}:
            return 0.0
        if text in HH_EXPERIENCE_YEARS:
            return HH_EXPERIENCE_YEARS[text]
        match = re.search(r"\d+(?:[.,]\d+)?", text)
        if match is None:
            return None
        try:
            number = float(match.group().replace(",", "."))
        except ValueError:  # pragma: no cover - защита от экзотики
            return None
    if math.isnan(number) or number < 0:
        return None
    if number > 60:
        return 60.0
    return number


#: Канонические уровни образования (единые подписи для графиков).
EDUCATION_UNKNOWN: str = "Не указано"
EDUCATION_HIGHER: str = "Высшее"
EDUCATION_VOCATIONAL: str = "Среднее профессиональное"
EDUCATION_GENERAL: str = "Общее"


def normalize_education(value: Any) -> str:
    """Нормализовать уровень образования к четырём укрупнённым группам.

    Справочник «Работы в России» содержит десятки формулировок; для
    сопоставимой статистики они сводятся к группам «Высшее», «Среднее
    профессиональное», «Общее» и «Не указано».
    """
    text = _clean(value).lower().replace("ё", "е")
    if not text:
        return EDUCATION_UNKNOWN
    if "не предъяв" in text or "не указан" in text or "не требуется" in text:
        return EDUCATION_UNKNOWN
    if "высшее" in text or "магистратура" in text or "бакалавриат" in text:
        return EDUCATION_HIGHER
    if "профессиональное" in text:
        return EDUCATION_VOCATIONAL
    if "общее" in text or "среднее" in text or "начальное" in text:
        return EDUCATION_GENERAL
    return _clean(value)


#: Правила отраслевой нормализации специальностей «Работы в России».
_SPECIALISATION_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (CATEGORY_HEALTHCARE, ("здравоохран", "медицин", "социальн", "фармацевт")),
    (CATEGORY_EDUCATION, ("образован", "педагог", "наук")),
    (CATEGORY_IT, ("информационн", "телекоммуникац", "программн", "связь")),
    (CATEGORY_FINANCE, ("банк", "кредит", "страхов", "финанс", "пенсион", "бухгалтер")),
    (CATEGORY_TRADE, ("продаж", "закупк", "снабжен", "торгов")),
    (
        CATEGORY_TRANSPORT,
        ("транспорт", "логистик", "автомобильн", "железнодорож", "складск", "перевоз"),
    ),
    (CATEGORY_CONSTRUCTION, ("строительств", "монтаж", "отделк")),
    (CATEGORY_ENERGY, ("электроэнерг", "энергетик", "нефт", "газов", "теплоэнерг")),
    (CATEGORY_AGRICULTURE, ("сельск", "агро", "животновод", "растениевод", "рыбовод")),
    (CATEGORY_UNSKILLED, ("не требующ", "неквалифиц", "подсобн", "грузчик")),
    (
        CATEGORY_SERVICES,
        (
            "гостиниц",
            "ресторан",
            "туризм",
            "бытов",
            "услуг",
            "культур",
            "искусств",
            "спорт",
            "красот",
            "жилищно",
            "безопасн",
        ),
    ),
    (
        CATEGORY_ADMIN,
        (
            "административн",
            "управлен",
            "государственн",
            "муниципальн",
            "юридическ",
            "кадров",
            "офисн",
        ),
    ),
    (
        CATEGORY_INDUSTRY,
        (
            "производств",
            "машиностроен",
            "металлург",
            "химическ",
            "пищев",
            "легк",
            "лесн",
            "деревообраб",
            "добывающ",
            "обрабатывающ",
        ),
    ),
)

#: Правила эвристического определения отрасли по названию вакансии.
_JOB_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        CATEGORY_HEALTHCARE,
        ("врач", "медсестр", "медбрат", "фельдшер", "санитар", "фармацевт", "медицинск", "стоматолог", "психолог"),
    ),
    (CATEGORY_EDUCATION, ("учитель", "преподаватель", "воспитатель", "педагог", "репетитор", "методист")),
    (
        CATEGORY_IT,
        (
            "программист",
            "разработчик",
            "системный администратор",
            "1с",
            "devops",
            "тестировщик",
            "аналитик данных",
            "инженер-программист",
            "веб-",
        ),
    ),
    (CATEGORY_FINANCE, ("бухгалтер", "экономист", "банк", "кредитн", "страхов", "финанс", "аудитор")),
    (
        CATEGORY_TRADE,
        ("продавец", "кассир", "менеджер по продажам", "товаровед", "закупщик", "мерчендайзер", "торгов"),
    ),
    (
        CATEGORY_TRANSPORT,
        ("водитель", "машинист", "логист", "экспедитор", "курьер", "тракторист", "погрузчик", "диспетчер", "кондуктор"),
    ),
    (
        CATEGORY_CONSTRUCTION,
        (
            "строитель",
            "сварщик",
            "монтажник",
            "каменщик",
            "бетонщик",
            "маляр",
            "штукатур",
            "крановщик",
            "прораб",
            "кровельщик",
            "плиточник",
            "арматурщик",
        ),
    ),
    (
        CATEGORY_INDUSTRY,
        (
            "слесарь",
            "токарь",
            "фрезеровщик",
            "оператор станк",
            "мастер",
            "инженер",
            "технолог",
            "электрик",
            "электромонтер",
            "механик",
            "станочник",
            "литейщик",
            "металлург",
            "наладчик",
            "сборщик",
        ),
    ),
    (
        CATEGORY_UNSKILLED,
        ("уборщик", "дворник", "подсобный", "грузчик", "разнорабочий", "вахтер", "сторож", "укладчик", "мойщик"),
    ),
    (
        CATEGORY_AGRICULTURE,
        ("агроном", "доярка", "животновод", "птицевод", "ветеринар", "механизатор", "оператор машинного доения"),
    ),
    (
        CATEGORY_SERVICES,
        ("повар", "официант", "бармен", "парикмахер", "маникюр", "горничная", "охранник", "тренер", "администратор салона"),
    ),
    (
        CATEGORY_ADMIN,
        ("менеджер", "секретарь", "администратор", "делопроизводитель", "руководитель", "директор", "специалист по кадрам"),
    ),
)


def normalize_category(raw_specialisation: Any, job_name: Any = None) -> str:
    """Нормализовать отрасль вакансии.

    Сначала используется справочник специальностей trudvsem (``category.
    specialisation``), затем — эвристика по названию вакансии. Если ничего не
    совпало, возвращается очищенный исходный текст специальности либо
    :data:`CATEGORY_OTHER`.
    """
    text = _clean(raw_specialisation)
    if text:
        lowered = text.lower().replace("ё", "е")
        for canonical, keywords in _SPECIALISATION_RULES:
            if any(keyword in lowered for keyword in keywords):
                return canonical
        return text[:80].strip()

    job = _clean(job_name).lower().replace("ё", "е")
    if job:
        for canonical, keywords in _JOB_RULES:
            if any(keyword in job for keyword in keywords):
                return canonical
    return CATEGORY_OTHER


# Кэш скомпилированных шаблонов городов: ключ региона -> (regex, канон. имя).
_CITY_PATTERN_CACHE: dict[str, tuple[tuple[re.Pattern[str], str], ...]] = {}


def _city_patterns(region: RegionConfig) -> tuple[tuple[re.Pattern[str], str], ...]:
    """Собрать и закэшировать регулярные выражения для распознавания городов."""
    cached = _CITY_PATTERN_CACHE.get(region.key)
    if cached is not None:
        return cached

    pairs: list[tuple[str, str]] = []
    for canonical, variants in region.city_aliases.items():
        for alias in (canonical, *variants):
            normalized = _clean(alias).casefold().replace("ё", "е")
            if normalized:
                pairs.append((normalized, canonical))

    seen: set[str] = set()
    patterns: list[tuple[re.Pattern[str], str]] = []
    for alias, canonical in sorted(pairs, key=lambda item: len(item[0]), reverse=True):
        if alias in seen:
            continue
        seen.add(alias)
        boundary = r"(?<![0-9a-zа-яё])" + re.escape(alias) + r"(?![0-9a-zа-яё])"
        patterns.append((re.compile(boundary), canonical))
        # Мягкий вариант для словоформ: "Екатеринбурга", "Ирбите" и т.п.
        # Применяем только к достаточно длинным алиасам, чтобы не ловить
        # ложные срабатывания вроде "реж" -> "режим".
        if len(alias) >= 5 and " " not in alias:
            stem = (
                r"(?<![0-9a-zа-яё])"
                + re.escape(alias)
                + r"[а-яё]{0,2}(?![0-9a-zа-яё])"
            )
            patterns.append((re.compile(stem), canonical))
    result = tuple(patterns)
    _CITY_PATTERN_CACHE[region.key] = result
    return result


def extract_city_from_address(address: Any, region: RegionConfig) -> str:
    """Извлечь каноническое название города из строки адреса.

    Поиск ведётся по ``region.city_aliases`` (без учёта регистра, с учётом
    распространённых словоформ). Возвращается каноническое название либо
    пустая строка, если ни один город региона не найден.
    """
    text = _clean(address).casefold().replace("ё", "е")
    if not text:
        return ""
    for pattern, canonical in _city_patterns(region):
        if pattern.search(text):
            return canonical
    return ""


def normalize_city(city: Any, region: RegionConfig) -> str:
    """Нормализовать название города: убрать «г.» и привести к канону региона."""
    text = _clean(city)
    if not text:
        return ""
    found = extract_city_from_address(text, region)
    if found:
        return found
    cleaned = re.sub(r"^\s*(?:г\.?\s*|город\s+)", "", text, flags=re.IGNORECASE).strip()
    found = extract_city_from_address(cleaned, region)
    return found or cleaned


# ---------------------------------------------------------------------------
# Адаптеры геокодера (duck-typing)
# ---------------------------------------------------------------------------
def _call_geocoder(geocoder: Any, method_names: Sequence[str], *args: Any) -> Any:
    """Вызвать первый доступный метод геокодера, подавив сетевые исключения."""
    if geocoder is None:
        return None
    for method_name in method_names:
        method = getattr(geocoder, method_name, None)
        if not callable(method):
            continue
        try:
            return method(*args)
        except Exception as exc:  # noqa: BLE001 - геокодер не должен ронять парсер
            _LOGGER.debug("Геокодер.%s завершился ошибкой: %s", method_name, exc)
            return None
    return None


def _city_from_geocode_result(result: Any, region: RegionConfig) -> str:
    """Достать город из результата обратного геокодирования любого вида."""
    if result is None:
        return ""
    if isinstance(result, str):
        return extract_city_from_address(result, region)
    if isinstance(result, Mapping):
        address = result.get("address")
        if isinstance(address, Mapping):
            for key in ("city", "town", "village", "municipality", "county"):
                city = normalize_city(address.get(key), region)
                if city:
                    return city
        for key in ("city", "town", "village", "municipality", "display_name"):
            city = normalize_city(result.get(key), region)
            if city:
                return city
    return ""


def _parse_geocode_result(result: Any) -> tuple[float, float] | None:
    """Привести результат прямого геокодирования к паре ``(lat, lon)``."""
    if result is None:
        return None
    if isinstance(result, Mapping):
        lat = _safe_coord(result.get("lat", result.get("latitude")), "lat")
        lon = _safe_coord(result.get("lon", result.get("lng", result.get("longitude"))), "lon")
        if lat is not None and lon is not None:
            return lat, lon
        return None
    if isinstance(result, (tuple, list)) and len(result) >= 2:
        lat = _safe_coord(result[0], "lat")
        lon = _safe_coord(result[1], "lon")
        if lat is not None and lon is not None:
            return lat, lon
        return None
    if isinstance(result, str):
        numbers = re.findall(r"-?\d+(?:\.\d+)?", result)
        if len(numbers) >= 2:
            lat = _safe_coord(numbers[0], "lat")
            lon = _safe_coord(numbers[1], "lon")
            if lat is not None and lon is not None:
                return lat, lon
    return None


def _first_tag(tags: Mapping[str, Any], keys: Sequence[str]) -> str:
    """Вернуть первое непустое значение из тегов OSM по списку ключей."""
    for key in keys:
        value = _clean(tags.get(key))
        if value:
            return value
    return ""


def _empty_infrastructure_frame() -> pd.DataFrame:
    """Пустой каркас инфраструктуры с дополнительными колонками OSM-слоя."""
    frame = InfrastructureSchema.empty()
    for column in ("osm_id", "city", "source"):
        frame[column] = pd.Series(dtype="object")
    return frame


def _empty_vacancy_frame() -> pd.DataFrame:
    """Пустой каркас вакансий с обязательной колонкой-источником."""
    frame = VacancySchema.empty()
    frame["source"] = pd.Series(dtype="object")
    frame["specialisation"] = pd.Series(dtype="object")
    return frame


# ---------------------------------------------------------------------------
# Базовые классы парсеров
# ---------------------------------------------------------------------------
class BaseParser(ABC):
    """Базовый шаблонный парсер (паттерн «Template Method»).

    Наследник реализует только :meth:`_parse_impl`, а общая обвязка —
    создание HTTP-сессии, валидация схемы и логирование — сосредоточена здесь.
    """

    schema: ClassVar[type[DataFrameSchema] | None] = None
    """Схема, которой должен соответствовать результат (``None`` — без проверки)."""

    def __init__(
        self, region: RegionConfig, *, logger: logging.Logger | None = None
    ) -> None:
        self.region = region
        self.logger = logger if logger is not None else logging.getLogger(__name__)
        self._session: requests.Session | None = None
        self._user_agent: str = DEFAULT_USER_AGENT
        self._geocode_budget: int = NOMINATIM_MAX_REQUESTS_PER_RUN
        self._geocode_used: int = 0

    # -- имя и HTTP-сессия ---------------------------------------------------
    @property
    def name(self) -> str:
        """Имя парсера (имя класса) для логов и отчётов."""
        return type(self).__name__

    @property
    def session(self) -> requests.Session:
        """Лениво создаваемая HTTP-сессия с корректным User-Agent."""
        if self._session is None:
            session = requests.Session()
            session.headers.update(
                {
                    "User-Agent": self._user_agent,
                    "Accept": "application/json, application/xml, text/xml, */*",
                }
            )
            self._session = session
        return self._session

    def close(self) -> None:
        """Закрыть HTTP-сессию (если она создавалась)."""
        if self._session is not None:
            try:
                self._session.close()
            finally:
                self._session = None

    # -- общая обвязка -------------------------------------------------------
    def parse(self) -> pd.DataFrame:
        """Собрать данные, проверить схемой и залогировать результат."""
        started = time.perf_counter()
        raw = self._parse_impl()
        if raw is None:  # pragma: no cover - защитная ветка
            raw = self.schema.empty() if self.schema is not None else pd.DataFrame()
        if not isinstance(raw, pd.DataFrame):
            raw = pd.DataFrame(raw)
        if self.schema is not None:
            raw = self.schema.validate(raw)
        elapsed = time.perf_counter() - started
        self.logger.info(
            "%s: получено %d строк за %.1f с", self.name, len(raw), elapsed
        )
        return raw

    @abstractmethod
    def _parse_impl(self) -> pd.DataFrame:
        """Реализация сбора данных конкретным источником."""

    # -- вспомогательные методы для наследников ------------------------------
    def _forward_geocode(self, address: str) -> tuple[float, float] | None:
        """Попытаться определить координаты по адресу через переданный геокодер."""
        geocoder = getattr(self, "geocoder", None)
        if geocoder is None or not getattr(self, "use_geocoding", False):
            return None
        if not address or self._geocode_used >= self._geocode_budget:
            return None
        result = _call_geocoder(
            geocoder, ("geocode", "forward", "geocode_address"), address
        )
        self._geocode_used += 1
        return _parse_geocode_result(result)

    def _geocoder_extract_city(self, address: str) -> str:
        """Определить город по адресу через геокодер (если он подключён)."""
        geocoder = getattr(self, "geocoder", None)
        if geocoder is None or not getattr(self, "use_geocoding", False) or not address:
            return ""
        result = _call_geocoder(
            geocoder, ("extract_city", "city_from_address"), address
        )
        return _clean(result)


class BaseInfrastructureParser(BaseParser):
    """Базовый парсер объектов инфраструктуры (контракт ``InfrastructureSchema``)."""

    schema = InfrastructureSchema


class BaseVacancyParser(BaseParser):
    """Базовый парсер вакансий (контракт ``VacancySchema``)."""

    schema = VacancySchema


# ---------------------------------------------------------------------------
# OSMParser
# ---------------------------------------------------------------------------
class OSMParser(BaseInfrastructureParser):
    """Сбор объектов инфраструктуры из OpenStreetMap.

    Основной канал — Overpass API: для каждой категории из
    :data:`config.OSM_CATEGORY_TAGS` формируется запрос по bbox региона,
    объединяющий ``node``/``way``/``relation``. При тайм-ауте, 5xx или 429
    сервер откладывается, а запрос повторяется на следующем зеркале (до
    :data:`config.OVERPASS_MAX_RETRIES` кругов). Если Overpass недоступен
    полностью, в режиме ``auto`` используется резервный официальный OSM API
    по рамкам ключевых городов региона.

    Режимы (``mode``):

    * ``"auto"`` — Overpass, при полном отказе — OSM API (по умолчанию);
    * ``"overpass"`` — только Overpass;
    * ``"osm_api"`` — только официальный OSM API;
    * ``"demo"`` — пустой каркас без сетевых запросов (для офлайн-прогонов).
    """

    def __init__(
        self,
        region: RegionConfig,
        *,
        categories: Sequence[str] | None = None,
        endpoints: Sequence[str] | None = None,
        mode: str | None = None,
        cache_dir: Path | None = None,
        geocoder: Any = None,
        use_reverse_geocoding: bool = False,
    ) -> None:
        super().__init__(region)
        requested = tuple(categories) if categories is not None else tuple(OSM_CATEGORY_TAGS)
        unknown = [category for category in requested if category not in OSM_CATEGORY_TAGS]
        if unknown:
            self.logger.warning("OSM: неизвестные категории пропущены: %s", unknown)
        self.categories: tuple[str, ...] = tuple(
            category for category in requested if category in OSM_CATEGORY_TAGS
        )
        self.endpoints: tuple[str, ...] = (
            tuple(endpoint.strip() for endpoint in endpoints if endpoint and endpoint.strip())
            if endpoints
            else tuple(OVERPASS_ENDPOINTS)
        )
        self._endpoints_order: list[str] = list(self.endpoints)

        resolved_mode = (mode or OSM_MODE or "auto").strip().lower()
        if resolved_mode not in {"auto", "overpass", "osm_api", "demo"}:
            self.logger.warning("OSM: неизвестный режим %r, используется auto", resolved_mode)
            resolved_mode = "auto"
        self.mode = resolved_mode

        self.cache_dir = Path(cache_dir) if cache_dir is not None else Path(CACHE_DIR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.geocoder = geocoder
        self.use_reverse_geocoding = bool(use_reverse_geocoding)
        self._reverse_requests = 0
        # Флаг «Overpass недоступен в этом прогоне»: после полного отказа
        # зеркал не тратим время на остальные категории, а сразу переходим
        # к кэшу и резервному OSM API.
        self._overpass_unavailable = False

    # -- Overpass ------------------------------------------------------------
    def _overpass_query(self, category: str) -> str:
        """Собрать Overpass QL запрос по одной категории (union тегов)."""
        south, west, north, east = self.region.bbox
        bbox = f"{south:.6f},{west:.6f},{north:.6f},{east:.6f}"
        selectors: list[str] = []
        for key, values in OSM_CATEGORY_TAGS[category].items():
            for value in values:
                for element_type in _OSM_ELEMENT_TYPES:
                    selectors.append(f'{element_type}["{key}"="{value}"]({bbox});')
        body = "\n".join(selectors)
        return (
            f"[out:json][timeout:{OVERPASS_TIMEOUT_S}];\n"
            f"(\n{body}\n);\n"
            f"out center tags;"
        )

    def _post_overpass(self, endpoint: str, query: str) -> dict[str, Any] | None:
        """Отправить один запрос на конкретное зеркало Overpass."""
        try:
            response = self.session.post(
                endpoint,
                data={"data": query},
                timeout=(10.0, _OVERPASS_READ_TIMEOUT_S),
            )
        except requests.RequestException as exc:
            self.logger.warning("OSM/Overpass: %s недоступен (%s)", endpoint, exc)
            return None

        if response.status_code != 200:
            self.logger.warning(
                "OSM/Overpass: %s вернул HTTP %s", endpoint, response.status_code
            )
            return None
        try:
            payload = response.json()
        except ValueError:
            self.logger.warning("OSM/Overpass: %s вернул не-JSON ответ", endpoint)
            return None
        if not isinstance(payload, dict):
            self.logger.warning("OSM/Overpass: %s вернул неожиданный JSON", endpoint)
            return None
        return payload

    def _promote_endpoint(self, endpoint: str) -> None:
        """Поставить успешное зеркало в начало списка для следующих запросов."""
        if endpoint in self._endpoints_order:
            self._endpoints_order.remove(endpoint)
            self._endpoints_order.insert(0, endpoint)

    def _fetch_overpass(self, category: str) -> list[dict[str, Any]] | None:
        """Запросить категорию у Overpass с ротацией зеркал и повторами."""
        query = self._overpass_query(category)
        rounds = max(1, int(OVERPASS_MAX_RETRIES))
        for round_index in range(rounds):
            for endpoint in list(self._endpoints_order):
                payload = self._post_overpass(endpoint, query)
                if payload is None:
                    time.sleep(max(0.0, float(OVERPASS_SWITCH_DELAY_S)))
                    continue
                self._promote_endpoint(endpoint)
                self._save_overpass_cache(category, payload)
                elements = payload.get("elements")
                if not isinstance(elements, list):
                    self.logger.warning(
                        "OSM/Overpass: в ответе %s нет списка elements", endpoint
                    )
                    return []
                self.logger.info(
                    "OSM/%s: получено %d элементов с %s (круг %d)",
                    category,
                    len(elements),
                    endpoint,
                    round_index + 1,
                )
                return elements
        return None

    def _overpass_cache_path(self, category: str) -> Path:
        """Путь к файлу сырого ответа Overpass по категории."""
        return self.cache_dir / f"osm_{category}.json"

    def _save_overpass_cache(self, category: str, payload: Mapping[str, Any]) -> None:
        """Сохранить сырой JSON-ответ Overpass в кэш."""
        try:
            path = self._overpass_cache_path(category)
            path.write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
            self.logger.debug("OSM/%s: сырой ответ сохранён в %s", category, path)
        except OSError as exc:
            self.logger.warning("OSM/%s: не удалось сохранить кэш: %s", category, exc)

    def _load_overpass_cache(self, category: str) -> list[dict[str, Any]] | None:
        """Прочитать ранее сохранённый ответ Overpass (если он есть)."""
        path = self._overpass_cache_path(category)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self.logger.warning("OSM/%s: кэш повреждён: %s", category, exc)
            return None
        elements = payload.get("elements") if isinstance(payload, dict) else None
        if isinstance(elements, list):
            return elements
        return None

    # -- разбор элементов OSM ----------------------------------------------
    def _category_tag(
        self, tags: Mapping[str, Any], category: str
    ) -> tuple[str | None, str]:
        """Найти в тегах пару ``(ключ, значение)``, определяющую категорию."""
        for key, values in OSM_CATEGORY_TAGS.get(category, {}).items():
            value = _clean(tags.get(key))
            if value and value in values:
                return key, value
        return None, ""

    def _match_category(
        self, tags: Mapping[str, Any]
    ) -> tuple[str, str, str] | None:
        """Определить категорию объекта по его тегам (в порядке ``categories``)."""
        for category in self.categories:
            key, value = self._category_tag(tags, category)
            if key is not None:
                return category, key, value
        return None

    def _reverse_city(self, lat: float, lon: float) -> str:
        """Определить город по координатам через геокодер (с бюджетом запросов)."""
        if (
            not self.use_reverse_geocoding
            or self.geocoder is None
            or self._reverse_requests >= self._geocode_budget
        ):
            return ""
        self._reverse_requests += 1
        result = _call_geocoder(
            self.geocoder,
            ("reverse_geocode", "reverse", "city_for_coords", "reverse_city"),
            lat,
            lon,
        )
        return _city_from_geocode_result(result, self.region)

    def _build_row(
        self,
        osm_type: str,
        osm_id: Any,
        tags: Mapping[str, Any],
        lat: float,
        lon: float,
        category: str,
        source: str,
        default_city: str = "",
    ) -> dict[str, Any] | None:
        """Собрать строку таблицы инфраструктуры из одного объекта OSM."""
        tag_key, tag_value = self._category_tag(tags, category)
        if tag_key is None:
            return None

        name = _first_tag(tags, ("name", "name:ru", "operator", "brand"))
        osm_identifier = f"{osm_type}/{osm_id}"
        if not name:
            name = f"{_FALLBACK_NAMES.get(category, 'Объект')} {osm_identifier}"

        address_parts = [
            _clean(tags.get("addr:street")),
            _clean(tags.get("addr:housenumber")),
            _clean(tags.get("addr:city")),
        ]
        address = ", ".join(part for part in address_parts if part)

        raw_city = _clean(tags.get("addr:city"))
        if raw_city:
            city = normalize_city(raw_city, self.region)
        elif default_city:
            city = normalize_city(default_city, self.region) or default_city
        else:
            city = ""

        if not city:
            city = self._reverse_city(lat, lon)

        row: dict[str, Any] = {
            "name": name,
            "lat": lat,
            "lon": lon,
            "address": address,
            "object_type": category,
            "osm_id": osm_identifier,
            "city": city,
            "source": source,
        }
        row[tag_key] = tag_value
        return row

    def _overpass_elements_to_rows(
        self, category: str, elements: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        """Преобразовать элементы ответа Overpass в строки таблицы."""
        rows: list[dict[str, Any]] = []
        for element in elements:
            element_type = _clean(element.get("type"))
            element_id = element.get("id")
            if element_type not in _OSM_ELEMENT_TYPES or element_id is None:
                continue
            tags = element.get("tags") or {}
            if not isinstance(tags, Mapping) or not tags:
                continue
            if element_type == "node":
                lat = _safe_coord(element.get("lat"), "lat")
                lon = _safe_coord(element.get("lon"), "lon")
            else:
                center = element.get("center") or {}
                lat = _safe_coord(center.get("lat"), "lat")
                lon = _safe_coord(center.get("lon"), "lon")
            if lat is None or lon is None:
                continue
            row = self._build_row(
                element_type,
                element_id,
                tags,
                lat,
                lon,
                category,
                "overpass",
            )
            if row is not None:
                rows.append(row)
        return rows

    def _parse_via_overpass(self) -> list[dict[str, Any]]:
        """Собрать объекты всех категорий через Overpass (с кэшем ответов).

        Если ни одно зеркало не ответило уже на первой категории, сеть
        считается недоступной: остальные категории не опрашиваются (это
        экономит минуты тайм-аутов), используются сохранённые кэши, а в
        режиме ``auto`` вызывающий код перейдёт к резервному OSM API.
        """
        rows: list[dict[str, Any]] = []
        if self._overpass_unavailable:
            self.logger.info("OSM: Overpass в этом прогоне недоступен, читаю кэш")
            for category in self.categories:
                cached = self._load_overpass_cache(category)
                if cached is not None:
                    self.logger.warning("OSM/%s: использую кэш", category)
                    rows.extend(self._overpass_elements_to_rows(category, cached))
            return rows

        overpass_responses = 0
        for category in self.categories:
            elements = self._fetch_overpass(category)
            if elements is None:
                if overpass_responses == 0:
                    self._overpass_unavailable = True
                    self.logger.warning(
                        "OSM: Overpass недоступен (ни одно зеркало не ответило) — "
                        "прекращаю опрос и перехожу к резервным данным"
                    )
                    for cached_category in self.categories:
                        cached = self._load_overpass_cache(cached_category)
                        if cached is not None:
                            self.logger.warning(
                                "OSM/%s: использую сохранённый кэш", cached_category
                            )
                            rows.extend(
                                self._overpass_elements_to_rows(
                                    cached_category, cached
                                )
                            )
                    return rows
                cached = self._load_overpass_cache(category)
                if cached is None:
                    self.logger.warning(
                        "OSM/%s: все зеркала Overpass недоступны и кэш отсутствует",
                        category,
                    )
                    continue
                self.logger.warning(
                    "OSM/%s: Overpass недоступен, использую сохранённый кэш", category
                )
                elements = cached
            else:
                overpass_responses += 1
            rows.extend(self._overpass_elements_to_rows(category, elements))
        return rows

    # -- резервный OSM API ---------------------------------------------------
    def _parse_osm_api_xml(
        self, xml_bytes: bytes
    ) -> list[dict[str, Any]] | None:
        """Разобрать XML ответа ``/api/0.6/map`` в список объектов с координатами.

        Для ``way``/``relation`` координаты вычисляются как среднее по узлам
        (для полигонов это близко к центроиду), поскольку OSM API не отдаёт
        готовый ``center``.
        """
        try:
            root = ET.fromstring(xml_bytes)
        except ET.ParseError as exc:
            self.logger.warning("OSM API: не удалось разобрать XML: %s", exc)
            return None

        nodes: dict[str, tuple[float, float]] = {}
        ways: dict[str, list[str]] = {}
        node_tags: dict[str, dict[str, str]] = {}
        way_tags: dict[str, dict[str, str]] = {}
        relation_tags: dict[str, dict[str, str]] = {}
        relation_members: dict[str, list[tuple[str, str]]] = {}

        for child in root:
            element_type = child.tag
            if element_type not in _OSM_ELEMENT_TYPES:
                continue
            element_id = child.attrib.get("id", "")
            tags = {
                tag.attrib["k"]: tag.attrib.get("v", "")
                for tag in child.findall("tag")
                if "k" in tag.attrib
            }
            if element_type == "node":
                lat = _safe_coord(child.attrib.get("lat"), "lat")
                lon = _safe_coord(child.attrib.get("lon"), "lon")
                if lat is None or lon is None:
                    continue
                nodes[element_id] = (lat, lon)
                if tags:
                    node_tags[element_id] = tags
            elif element_type == "way":
                ways[element_id] = [
                    ref.attrib.get("ref", "") for ref in child.findall("nd")
                ]
                if tags:
                    way_tags[element_id] = tags
            else:
                relation_members[element_id] = [
                    (member.attrib.get("type", ""), member.attrib.get("ref", ""))
                    for member in child.findall("member")
                ]
                if tags:
                    relation_tags[element_id] = tags

        way_coords: dict[str, tuple[float, float]] = {}
        for way_id, refs in ways.items():
            coords = [nodes[ref] for ref in refs if ref in nodes]
            if coords:
                way_coords[way_id] = (
                    sum(point[0] for point in coords) / len(coords),
                    sum(point[1] for point in coords) / len(coords),
                )

        objects: list[dict[str, Any]] = []
        for element_id, tags in node_tags.items():
            lat, lon = nodes[element_id]
            objects.append(
                {"type": "node", "id": element_id, "tags": tags, "lat": lat, "lon": lon}
            )
        for element_id, tags in way_tags.items():
            coords = way_coords.get(element_id)
            if coords is None:
                continue
            objects.append(
                {
                    "type": "way",
                    "id": element_id,
                    "tags": tags,
                    "lat": coords[0],
                    "lon": coords[1],
                }
            )
        for element_id, tags in relation_tags.items():
            points: list[tuple[float, float]] = []
            for member_type, member_ref in relation_members.get(element_id, []):
                if member_type == "node" and member_ref in nodes:
                    points.append(nodes[member_ref])
                elif member_type == "way" and member_ref in way_coords:
                    points.append(way_coords[member_ref])
            if not points:
                continue
            objects.append(
                {
                    "type": "relation",
                    "id": element_id,
                    "tags": tags,
                    "lat": sum(point[0] for point in points) / len(points),
                    "lon": sum(point[1] for point in points) / len(points),
                }
            )
        return objects

    def _api_objects_to_rows(
        self, objects: Sequence[Mapping[str, Any]], default_city: str
    ) -> list[dict[str, Any]]:
        """Отфильтровать объекты OSM API по тегам и превратить их в строки."""
        rows: list[dict[str, Any]] = []
        for obj in objects:
            tags = obj.get("tags") or {}
            if not isinstance(tags, Mapping) or not tags:
                continue
            matched = self._match_category(tags)
            if matched is None:
                continue
            category, _, _ = matched
            lat = _safe_coord(obj.get("lat"), "lat")
            lon = _safe_coord(obj.get("lon"), "lon")
            if lat is None or lon is None:
                continue
            row = self._build_row(
                _clean(obj.get("type")) or "node",
                obj.get("id"),
                tags,
                lat,
                lon,
                category,
                "osm_api",
                default_city=default_city,
            )
            if row is not None:
                rows.append(row)
        return rows

    # -- кэш сырых XML-ответов OSM API --------------------------------------
    def _osm_api_cache_path(self, city: str) -> Path:
        """Путь к файлу кэша XML ответа OSM API по городу."""
        safe_city = re.sub(r"[^\w.-]+", "_", city, flags=re.UNICODE).strip("_")
        return self.cache_dir / f"osm_api_{safe_city or 'city'}.xml"

    def _load_osm_api_cache(self, city: str) -> bytes | None:
        """Прочитать закэшированный XML OSM API (если он есть)."""
        path = self._osm_api_cache_path(city)
        try:
            if path.is_file() and path.stat().st_size > 0:
                return path.read_bytes()
        except OSError as exc:
            self.logger.warning("OSM API (%s): не удалось прочитать кэш: %s", city, exc)
        return None

    def _save_osm_api_cache(self, city: str, content: bytes) -> None:
        """Сохранить сырой XML ответа OSM API в ``data/cache``."""
        try:
            path = self._osm_api_cache_path(city)
            path.write_bytes(content)
            self.logger.debug("OSM API (%s): сырой XML сохранён в %s", city, path)
        except OSError as exc:
            self.logger.warning("OSM API (%s): не удалось сохранить кэш: %s", city, exc)

    def _parse_via_osm_api(self) -> list[dict[str, Any]] | None:
        """Резервный сбор: официальный OSM API по рамкам ключевых городов.

        Официальный API ограничивает и площадь bbox, и число узлов (50 000).
        Поэтому при ответе HTTP 400/509 рамка последовательно уменьшается
        (``delta`` → ``delta/2`` → ``delta/4``, но не меньше
        :data:`OSM_API_MIN_BBOX_DELTA`): иначе плотная застройка областного
        центра не проходит по лимиту узлов. Успешные ответы кэшируются в
        ``data/cache/osm_api_{city}.xml``, поэтому повторный прогон не качает
        те же данные заново.
        """
        cities = list(self.region.key_cities)[: max(1, int(OSM_API_MAX_BBOXES))]
        if not cities:
            self.logger.warning("OSM API: в профиле региона нет ключевых городов")
            return None

        rows: list[dict[str, Any]] = []
        successful = 0
        for city in cities:
            cache_path = self._osm_api_cache_path(city)
            xml_bytes = self._load_osm_api_cache(city)
            from_cache = xml_bytes is not None
            final_delta: float | None = None
            objects: list[dict[str, Any]] | None = None

            if xml_bytes is not None:
                objects = self._parse_osm_api_xml(xml_bytes)
                if objects is None:
                    self.logger.warning(
                        "OSM API (%s): кэш повреждён, повторяю загрузку", city
                    )
                    xml_bytes = None
                    from_cache = False

            if objects is None:
                delta = float(OSM_API_BBOX_DELTA)
                for attempt in range(max(1, int(OSM_API_BBOX_ATTEMPTS))):
                    final_delta = delta
                    try:
                        south, west, north, east = self.region.city_bbox(
                            city, delta_deg=delta
                        )
                    except KeyError as exc:
                        self.logger.warning("OSM API: %s", exc)
                        objects = None
                        break
                    bbox = f"{west:.6f},{south:.6f},{east:.6f},{north:.6f}"
                    try:
                        response = self.session.get(
                            OSM_API_URL,
                            params={"bbox": bbox},
                            timeout=float(OSM_API_TIMEOUT_S),
                        )
                    except requests.RequestException as exc:
                        self.logger.warning(
                            "OSM API (%s): запрос не удался: %s", city, exc
                        )
                        objects = None
                        break
                    if response.status_code == 200:
                        xml_bytes = response.content
                        self._save_osm_api_cache(city, xml_bytes)
                        objects = self._parse_osm_api_xml(xml_bytes)
                        break
                    if response.status_code in (400, 509):
                        # «You requested too many nodes (limit is 50000)»
                        next_delta = delta / 2.0
                        if (
                            attempt + 1 < int(OSM_API_BBOX_ATTEMPTS)
                            and next_delta >= OSM_API_MIN_BBOX_DELTA
                        ):
                            self.logger.info(
                                "OSM API (%s): HTTP %s (слишком большая рамка), "
                                "уменьшаю delta %.5f -> %.5f",
                                city,
                                response.status_code,
                                delta,
                                next_delta,
                            )
                            delta = next_delta
                            continue
                        self.logger.warning(
                            "OSM API (%s): HTTP %s даже при delta=%.5f — пропускаю город",
                            city,
                            response.status_code,
                            delta,
                        )
                        objects = None
                        break
                    self.logger.warning(
                        "OSM API (%s): HTTP %s", city, response.status_code
                    )
                    objects = None
                    break

            if objects is None:
                self.logger.warning(
                    "OSM API (%s): не удалось получить данные, пропускаю город", city
                )
                continue
            city_rows = self._api_objects_to_rows(objects, city)
            rows.extend(city_rows)
            successful += 1
            delta_info = (
                "кэш" if from_cache else f"delta={final_delta:.5f}"
            )
            self.logger.info(
                "OSM API (%s): объектов категорий — %d (%s, кэш: %s)",
                city,
                len(city_rows),
                delta_info,
                cache_path,
            )
            time.sleep(max(0.0, float(OSM_API_DELAY_S)))

        if successful == 0:
            return None
        return rows

    # -- итоговый DataFrame --------------------------------------------------
    def _rows_to_frame(self, rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
        """Собрать DataFrame, удалив дубликаты по ``osm_id`` и пустые строки."""
        if not rows:
            return _empty_infrastructure_frame()
        frame = pd.DataFrame(rows)
        if "osm_id" in frame.columns:
            frame = frame.drop_duplicates(subset=["osm_id"], keep="first")
        frame = frame.dropna(subset=["name", "lat", "lon"])
        frame = frame[frame["object_type"].isin(tuple(OSM_CATEGORY_TAGS))]
        return frame.reset_index(drop=True)

    # -- публичный вход ------------------------------------------------------
    def _parse_impl(self) -> pd.DataFrame:
        """Собрать инфраструктуру согласно выбранному режиму."""
        if self.mode == "demo":
            self.logger.info("OSM: демо-режим, сетевые запросы не выполняются")
            return self._rows_to_frame([])

        self.logger.info(
            "OSM: старт (категорий %d, режим %s, bbox=%s)",
            len(self.categories),
            self.mode,
            self.region.bbox,
        )
        rows: list[dict[str, Any]] = []
        if self.mode in {"auto", "overpass"}:
            rows = self._parse_via_overpass()

        need_fallback = self.mode == "osm_api" or (self.mode == "auto" and not rows)
        if need_fallback:
            if self.mode == "auto" and not rows:
                self.logger.warning(
                    "OSM: Overpass не дал данных, переключаюсь на резервный OSM API"
                )
            api_rows = self._parse_via_osm_api()
            if api_rows is None:
                self.logger.error(
                    "OSM: не удалось получить объекты ни через Overpass, ни через OSM API"
                )
                return self._rows_to_frame([])
            rows = api_rows
        elif self.mode == "overpass" and not rows:
            self.logger.error("OSM: Overpass не вернул объектов, fallback отключён")

        return self._rows_to_frame(rows)


# ---------------------------------------------------------------------------
# TrudvsemParser
# ---------------------------------------------------------------------------
class TrudvsemParser(BaseVacancyParser):
    """Сбор вакансий портала «Работа в России» (``opendata.trudvsem.ru``).

    API отдаёт данные страницами ``offset``/``limit`` (не более 100 записей).
    Сначала читается ``meta.total``, затем страницы запрашиваются до исчерпания
    выдачи, предела ``max_pages`` или лимита ``limit``. Сетевые ошибки
    обрабатываются повторами с экспоненциальной паузой.
    """

    def __init__(
        self,
        region: RegionConfig,
        *,
        page_size: int | None = None,
        max_pages: int | None = None,
        limit: int | None = None,
        geocoder: Any = None,
        use_geocoding: bool = True,
        save_raw: bool = True,
        retries: int | None = None,
    ) -> None:
        super().__init__(region)
        self.page_size = max(1, int(page_size if page_size is not None else TRUDVSEM_PAGE_SIZE))
        self.max_pages = max(1, int(max_pages if max_pages is not None else TRUDVSEM_MAX_PAGES))
        self.limit = int(limit) if limit is not None else None
        self.geocoder = geocoder
        self.use_geocoding = bool(use_geocoding) and bool(GEOCODING_ENABLED)
        self.save_raw = bool(save_raw)
        self.retries = max(1, int(retries if retries is not None else TRUDVSEM_MAX_RETRIES))
        self._raw_dir = Path(RAW_DIR)
        self._saved_pages = 0

    # -- HTTP ----------------------------------------------------------------
    def _fetch_page(self, offset: int, limit: int) -> dict[str, Any] | None:
        """Запросить одну страницу вакансий с повторами и экспоненциальной паузой."""
        url = f"{TRUDVSEM_BASE_URL}/vacancies/region/{self.region.code_trudvsem}"
        params = {"offset": int(offset), "limit": int(limit)}
        for attempt in range(self.retries):
            try:
                response = self.session.get(
                    url, params=params, timeout=float(TRUDVSEM_TIMEOUT_S)
                )
            except requests.RequestException as exc:
                self.logger.warning(
                    "trudvsem: ошибка запроса (offset=%d, попытка %d/%d): %s",
                    offset,
                    attempt + 1,
                    self.retries,
                    exc,
                )
            else:
                if response.status_code == 200:
                    try:
                        return response.json()
                    except ValueError:
                        self.logger.warning(
                            "trudvsem: некорректный JSON (offset=%d)", offset
                        )
                else:
                    self.logger.warning(
                        "trudvsem: HTTP %s (offset=%d)", response.status_code, offset
                    )
                    if response.status_code not in (429, 500, 502, 503, 504):
                        return None
            if attempt < self.retries - 1:
                delay = float(TRUDVSEM_RETRY_DELAY_S) * (2 ** attempt)
                time.sleep(max(0.0, delay))
        return None

    def _save_page(self, page_number: int, payload: Mapping[str, Any]) -> None:
        """Сохранить сырую страницу ответа в ``data/raw``."""
        if not self.save_raw:
            return
        try:
            self._raw_dir.mkdir(parents=True, exist_ok=True)
            path = self._raw_dir / f"trudvsem_page_{page_number}.json"
            path.write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
            self._saved_pages += 1
        except OSError as exc:
            self.logger.warning("trudvsem: не удалось сохранить сырую страницу: %s", exc)

    # -- разбор вакансии -----------------------------------------------------
    def _vacancy_city(self, address: str, lat: float | None, lon: float | None) -> str:
        """Определить город вакансии: алиасы адреса → геокодер → пусто."""
        city = extract_city_from_address(address, self.region)
        if not city:
            city = self._geocoder_extract_city(address)
        return city

    def _vacancy_coords(
        self, address: str, lat: float | None, lon: float | None
    ) -> tuple[float | None, float | None]:
        """Вернуть координаты вакансии, при необходимости геокодировав адрес."""
        if lat is not None and lon is not None:
            return lat, lon
        geocoded = self._forward_geocode(address)
        if geocoded is not None:
            return geocoded
        return lat, lon

    def _vacancy_to_row(self, item: Mapping[str, Any]) -> dict[str, Any] | None:
        """Разобрать один элемент выдачи trudvsem в строку ``VacancySchema``."""
        vacancy = item.get("vacancy") if isinstance(item, Mapping) else None
        if not isinstance(vacancy, Mapping):
            vacancy = item
        if not isinstance(vacancy, Mapping):
            return None

        vacancy_id = _clean(vacancy.get("id"))
        job_name = _clean(vacancy.get("job-name") or vacancy.get("job_name"))
        if not vacancy_id or not job_name:
            return None

        salary_min = _to_float(vacancy.get("salary_min"))
        salary_max = _to_float(vacancy.get("salary_max"))
        if salary_min is None or salary_max is None:
            parsed_min, parsed_max = parse_salary_range(vacancy.get("salary"))
            salary_min = salary_min if salary_min is not None else parsed_min
            salary_max = salary_max if salary_max is not None else parsed_max

        requirement = vacancy.get("requirement")
        requirement = requirement if isinstance(requirement, Mapping) else {}
        experience = normalize_experience(requirement.get("experience"))
        education = normalize_education(requirement.get("education"))

        category_block = vacancy.get("category")
        if isinstance(category_block, Mapping):
            specialisation = _clean(category_block.get("specialisation"))
        else:
            specialisation = _clean(category_block)
        category = normalize_category(specialisation, job_name)

        company = vacancy.get("company")
        company = company if isinstance(company, Mapping) else {}
        employer_name = _clean(company.get("name"))

        addresses = vacancy.get("addresses")
        addresses = addresses if isinstance(addresses, Mapping) else {}
        address_list = addresses.get("address")
        address_entry: Mapping[str, Any] = {}
        if isinstance(address_list, list) and address_list:
            first = address_list[0]
            if isinstance(first, Mapping):
                address_entry = first
        elif isinstance(address_entry, Mapping):  # pragma: no cover - защита
            address_entry = {}

        address = _clean(address_entry.get("location"))
        lat = _safe_coord(address_entry.get("lat"), "lat")
        lon = _safe_coord(address_entry.get("lng", address_entry.get("lon")), "lon")

        city = self._vacancy_city(address, lat, lon)
        lat, lon = self._vacancy_coords(address, lat, lon)

        row: dict[str, Any] = {
            "id": vacancy_id,
            "job_name": job_name,
            "salary_min": salary_min,
            "salary_max": salary_max,
            "experience": experience,
            "education": education,
            "employer_name": employer_name,
            "address": address,
            "category": category,
            "lat": lat,
            "lon": lon,
            "source_date": _clean(vacancy.get("creation-date")),
            "city": city,
            "source": "trudvsem",
            "specialisation": specialisation,
        }
        return row

    # -- публичный вход ------------------------------------------------------
    def _parse_impl(self) -> pd.DataFrame:
        """Собрать вакансии региона через offset/limit-пагинацию.

        Эмпирически установлено (проверено на API в октябре 2026): сервер
        «Работы России» отвечает HTTP 500, если ``offset * limit >= 10000``
        (скрытый предохранитель от глубокой пагинации). Поэтому размер
        страницы остаётся фиксированным: offset — номер страницы. Изменение
        limit на глубокой странице привело бы к перекрытию/пропускам записей.
        При достижении границы глубины сбор завершается с предупреждением.
        """
        self.logger.info(
            "trudvsem: старт (регион %s, код %s, limit=%s, max_pages=%d)",
            self.region.name,
            self.region.code_trudvsem,
            self.limit,
            self.max_pages,
        )
        rows: list[dict[str, Any]] = []
        offset = 0
        page_number = 0
        total: int | None = None

        while page_number < self.max_pages:
            if self.limit is not None and len(rows) >= self.limit:
                break
            if total is not None and offset * self.page_size >= total:
                break

            page_limit = self.page_size

            if offset * page_limit > _TRUDVSEM_OFFSET_GUARD:
                self.logger.warning("trudvsem: предел глубины API; собрано %d из %s, для снимка используйте --full", len(rows), total)
                break

            page = self._fetch_page(offset, page_limit)
            if page is None:
                self.logger.error(
                    "trudvsem: страница с offset=%d не получена, завершаю сбор",
                    offset,
                )
                break

            page_number += 1
            self._save_page(page_number, page)

            meta = page.get("meta")
            meta = meta if isinstance(meta, Mapping) else {}
            if total is None:
                total = int(_to_float(meta.get("total")) or 0)
                self.logger.info("trudvsem: всего вакансий по региону — %d", total)

            results = page.get("results")
            results = results if isinstance(results, Mapping) else {}
            page_vacancies = results.get("vacancies")
            page_vacancies = page_vacancies if isinstance(page_vacancies, list) else []
            if not page_vacancies:
                self.logger.info("trudvsem: пустая страница, завершаю сбор")
                break

            for item in page_vacancies:
                row = self._vacancy_to_row(item)
                if row is not None:
                    rows.append(row)
                if self.limit is not None and len(rows) >= self.limit:
                    break

            offset += 1
            if page_number % 10 == 0:
                self.logger.info(
                    "trudvsem: страниц %d, собрано %d из %s",
                    page_number,
                    len(rows),
                    total if total is not None else "?",
                )
            time.sleep(max(0.0, float(TRUDVSEM_PAUSE_S)))

        self.logger.info(
            "trudvsem: собрано %d вакансий (страниц %d)", len(rows), page_number
        )
        if not rows:
            return _empty_vacancy_frame()
        frame = pd.DataFrame(rows)
        return frame.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Полная выгрузка: text-партиционирование выдачи trudvsem
# ---------------------------------------------------------------------------
class TrudvsemPartitionedParser(TrudvsemParser):
    """Полная выгрузка вакансий региона через партиционирование по ``text``.

    Зачем это нужно
    ---------------
    API «Работы в России» имеет скрытый предохранитель: любой запрос с
    ``offset * limit >= 10000`` возвращает HTTP 500. Обычной пагинацией регион
    (~17 тыс. вакансий) не выгрузить. Решение — разбить выдачу на срезы
    запросом ``text`` (AND-пересечение токенов) и обходить каждый срез
    отдельно: внутри среза вероятность упереться в предохранитель гораздо
    ниже, а суммарное покрытие контролируется по ``meta.total``.

    Важное ограничение API (проверено вживую): ``text`` индексирует название
    вакансии, требования, обязанности, компанию и название региона, но **не**
    адрес, профессиональную сферу и коды ОКПДТР/ОКЗ; логического NOT в запросах
    нет. Поэтому партиционирование по ``text`` не может гарантировать 100 %
    покрытия — остаток добирается официальным дампом (см. ``trudvsem_bulk.py``).

    Параметры
    ---------
    partition_terms:
        Словарь терминов для партиций (по умолчанию — ``config``).
    harvest:
        Дополнять словарь словами из названий уже собранных вакансий.
    """

    def __init__(
        self,
        region: RegionConfig,
        *,
        page_size: int | None = None,
        max_pages: int | None = None,
        limit: int | None = None,
        geocoder: Any = None,
        use_geocoding: bool = False,
        save_raw: bool = True,
        retries: int | None = None,
        partition_terms: Sequence[str] | None = None,
        max_terms: int | None = None,
        max_requests: int | None = None,
        min_page: int | None = None,
        pause_s: float | None = None,
        harvest: bool = True,
        harvest_min_len: int | None = None,
        harvest_limit: int | None = None,
        raw_dir: Path | str | None = None,
    ) -> None:
        super().__init__(
            region,
            page_size=page_size or TRUDVSEM_PARTITION_PAGE_SIZE,
            max_pages=max_pages,
            limit=limit,
            geocoder=geocoder,
            use_geocoding=use_geocoding,
            save_raw=save_raw,
            retries=retries,
        )
        terms = partition_terms if partition_terms is not None else TRUDVSEM_PARTITION_TERMS
        self.partition_terms: list[str] = self._dedupe_terms(terms)
        self.max_terms = max(1, int(max_terms if max_terms is not None else TRUDVSEM_PARTITION_MAX_TERMS))
        self.max_requests = max(1, int(
            max_requests if max_requests is not None else TRUDVSEM_PARTITION_MAX_REQUESTS
        ))
        self.min_page = max(1, int(min_page if min_page is not None else TRUDVSEM_PARTITION_MIN_PAGE))
        self.pause_s = max(0.0, float(pause_s if pause_s is not None else TRUDVSEM_PARTITION_PAUSE_S))
        self.harvest = bool(harvest)
        self.harvest_min_len = max(
            2, int(harvest_min_len if harvest_min_len is not None else TRUDVSEM_PARTITION_HARVEST_MIN_LEN)
        )
        self.harvest_limit = max(
            0, int(harvest_limit if harvest_limit is not None else TRUDVSEM_PARTITION_HARVEST_LIMIT)
        )
        self.raw_dir = (
            Path(raw_dir) if raw_dir is not None else (RAW_DIR / "trudvsem" / "partitions")
        )
        self.raw_dir.mkdir(parents=True, exist_ok=True)

        self._root_token = self._normalize_term(region.name.split()[0])
        self._requests = 0
        self.root_total: int | None = None
        self.coverage: float = 0.0
        self.partitions_report: list[dict[str, Any]] = []
        self._saved_partitions = 0

    # -- служебное ----------------------------------------------------------
    @staticmethod
    def _normalize_term(term: Any) -> str:
        text = str(term or "").strip().lower().replace("ё", "е")
        return re.sub(r"\s+", " ", text)

    @classmethod
    def _dedupe_terms(cls, terms: Sequence[str]) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for term in terms:
            normalized = cls._normalize_term(term)
            if normalized and normalized not in seen:
                seen.add(normalized)
                result.append(normalized)
        return result

    def _partition_text(self, terms: Sequence[str]) -> str:
        """Собрать текст запроса партиции.

        API трактует ``text`` как фразовый поиск, а не как AND независимых
        токенов, поэтому партиция — это один термин (регион уже ограничен
        эндпоинтом ``/vacancies/region/{code}``). Несколько терминов
        объединяются только если это осмысленная фраза.
        """
        normalized = [self._normalize_term(term) for term in terms]
        return " ".join(token for token in normalized if token)

    def _partition_slug(self, terms: Sequence[str]) -> str:
        raw = "_".join(terms) or "root"
        slug = re.sub(r"[^0-9a-zа-я]+", "-", raw)
        return slug[:80].strip("-") or "root"

    # -- HTTP ---------------------------------------------------------------
    def _request_partition(
        self, terms: Sequence[str], offset: int, limit: int
    ) -> dict[str, Any] | None:
        """Запросить страницу партиции с повторами и бэкоффом."""
        if self._requests >= self.max_requests:
            return None
        url = f"{TRUDVSEM_BASE_URL}/vacancies/region/{self.region.code_trudvsem}"
        params = {
            "offset": int(offset),
            "limit": int(limit),
            "text": self._partition_text(terms),
        }
        for attempt in range(self.retries):
            if self._requests >= self.max_requests:
                return None
            self._requests += 1
            try:
                response = self.session.get(
                    url, params=params, timeout=float(TRUDVSEM_TIMEOUT_S)
                )
                if response.status_code == 200:
                    return response.json()
                self.logger.warning(
                    "trudvsem-part: HTTP %s (offset=%d, text=%r)",
                    response.status_code,
                    offset,
                    params["text"],
                )
                if response.status_code not in (429, 500, 502, 503, 504):
                    return None
            except requests.RequestException as exc:
                self.logger.warning(
                    "trudvsem-part: сетевая ошибка (offset=%d): %s", offset, exc
                )
            if attempt < self.retries - 1:
                time.sleep(float(TRUDVSEM_RETRY_DELAY_S) * (2 ** attempt))
        return None

    # -- сбор одной партиции ------------------------------------------------
    def _collect_partition(self, terms: Sequence[str]) -> tuple[list[dict[str, Any]], int]:
        """Полностью обойти одну партицию (с учётом предохранителя API)."""
        rows: list[dict[str, Any]] = []
        total: int | None = None
        offset = 0

        while True:
            if self._requests >= self.max_requests:
                self.logger.warning(
                    "trudvsem-part: исчерпан бюджет запросов (%d), партиция %r урезана",
                    self.max_requests,
                    list(terms),
                )
                break
            page_limit = self.page_size
            if offset * page_limit > _TRUDVSEM_OFFSET_GUARD:
                break
            payload = self._request_partition(terms, offset, page_limit)
            if payload is None:
                break
            meta = payload.get("meta")
            meta = meta if isinstance(meta, Mapping) else {}
            if total is None:
                total = int(_to_float(meta.get("total")) or 0)
                if total == 0:
                    break
            results = payload.get("results")
            results = results if isinstance(results, Mapping) else {}
            items = results.get("vacancies")
            items = items if isinstance(items, list) else []
            if not items:
                break
            if self.save_raw:
                self._save_partition_raw(terms, payload, total or 0, len(items), offset=offset)
            for item in items:
                row = self._vacancy_to_row(item)
                if row is not None:
                    rows.append(row)
                    if self.limit is not None and len(rows) >= self.limit:
                        break
            offset += 1
            if self.limit is not None and len(rows) >= self.limit:
                break
            if offset * page_limit >= (total or 0):
                break
            time.sleep(self.pause_s)

        return rows, int(total or 0)

    def _save_partition_raw(
        self,
        terms: Sequence[str],
        payload: Mapping[str, Any],
        total: int,
        fetched: int,
        *, offset: int = 0,
    ) -> None:
        """Сохранить сырой ответ партиции и обновить manifest."""
        if not self.save_raw:
            return
        try:
            path = self.raw_dir / f"part_{self._saved_partitions + 1:04d}_{self._partition_slug(terms)}.json"
            path.write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
            self._saved_partitions += 1
            self.partitions_report.append(
                {
                    "terms": list(terms),
                    "text": self._partition_text(terms),
                    "total": total,
                    "fetched": fetched,
                    "offset": offset,
                    "raw_file": path.name,
                }
            )
        except OSError as exc:  # pragma: no cover - дисковая ошибка
            self.logger.warning("trudvsem-part: не удалось сохранить партицию: %s", exc)

    # -- дополнение словаря -------------------------------------------------
    def _harvest_terms(self, rows: Sequence[Mapping[str, Any]], known: set[str]) -> list[str]:
        """Извлечь новые термины из названий уже собранных вакансий."""
        if not self.harvest or self.harvest_limit <= 0:
            return []
        counter: dict[str, int] = {}
        for row in rows:
            job = self._normalize_term(row.get("job_name"))
            for word in re.split(r"[^0-9a-zа-я]+", job):
                if len(word) < self.harvest_min_len or word in known:
                    continue
                counter[word] = counter.get(word, 0) + 1
        new_terms = [
            word
            for word, _ in sorted(counter.items(), key=lambda item: -item[1])
            if word not in known
        ]
        return new_terms[: self.harvest_limit]

    # -- основной сценарий --------------------------------------------------
    def _parse_impl(self) -> pd.DataFrame:
        """Собрать максимум вакансий региона через text-партиционирование."""
        self.logger.info(
            "trudvsem-part: старт (регион %s, код %s, терминов %d, бюджет запросов %d)",
            self.region.name,
            self.region.code_trudvsem,
            len(self.partition_terms),
            self.max_requests,
        )
        # 1. Узнать общий объём выдачи региона (запрос без text).
        root_payload = self._request_partition([], 0, 1)
        if root_payload is not None:
            meta = root_payload.get("meta")
            meta = meta if isinstance(meta, Mapping) else {}
            self.root_total = int(_to_float(meta.get("total")) or 0)
        self.logger.info("trudvsem-part: всего вакансий региона — %s", self.root_total)

        # 2. Очередь партиций: сначала словарь терминов, затем автодополнение.
        queue: list[list[str]] = [[term] for term in self.partition_terms[: self.max_terms]]
        used_terms: set[str] = {term for term in self.partition_terms[: self.max_terms]}
        seen_ids: set[str] = set()
        all_rows: list[dict[str, Any]] = []

        while queue and self._requests < self.max_requests:
            terms = queue.pop(0)
            rows, total = self._collect_partition(terms)
            if total == 0:
                continue
            fresh = []
            for row in rows:
                row_id = str(row.get("id") or "")
                if row_id and row_id not in seen_ids:
                    seen_ids.add(row_id)
                    fresh.append(row)
            all_rows.extend(fresh)
            if len(all_rows) % 500 < len(fresh):
                self.logger.info(
                    "trudvsem-part: партиция %r — total=%d, новых=%d, всего=%d, запросов=%d",
                    terms,
                    total,
                    len(fresh),
                    len(all_rows),
                    self._requests,
                )
            if self.limit is not None and len(all_rows) >= self.limit:
                break
            # 3. Автодополнение словаря по свежим записям.
            if fresh and len(used_terms) < self.max_terms:
                for term in self._harvest_terms(fresh, used_terms):
                    if len(used_terms) >= self.max_terms:
                        break
                    used_terms.add(term)
                    queue.append([term])

        coverage = (
            len(all_rows) / self.root_total
            if self.root_total and self.root_total > 0
            else 0.0
        )
        self.coverage = min(coverage, 1.0)
        self._unique_count = len(all_rows)
        self.logger.info(
            "trudvsem-part: собрано %d уникальных вакансий из %s (покрытие %.1f%%), "
            "запросов %d",
            len(all_rows),
            self.root_total if self.root_total is not None else "?",
            self.coverage * 100,
            self._requests,
        )
        self._save_manifest()
        if not all_rows:
            return _empty_vacancy_frame()
        return pd.DataFrame(all_rows).reset_index(drop=True)

    def _save_manifest(self) -> None:
        """Сохранить manifest с результатами партиционирования и покрытием."""
        if not self.save_raw:
            return
        import json as _json

        path = self.raw_dir.parent / "partitions_manifest.json"
        try:
            path.write_text(
                _json.dumps(
                    {
                        "region": self.region.key,
                        "region_code": self.region.code_trudvsem,
                        "root_total": self.root_total,
                        "unique_vacancies": getattr(self, "_unique_count", 0),
                        "coverage": round(self.coverage, 5),
                        "requests": self._requests,
                        "target_coverage": TRUDVSEM_FULL_TARGET_COVERAGE,
                        "partitions": self.partitions_report,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except OSError as exc:  # pragma: no cover
            self.logger.warning("trudvsem-part: не удалось сохранить manifest: %s", exc)


# ---------------------------------------------------------------------------
# HhParser
# ---------------------------------------------------------------------------
class HhParser(BaseVacancyParser):
    """Сбор вакансий HeadHunter через официальный API.

    Авторизация — OAuth ``client_credentials`` (``HH_CLIENT_ID`` /
    ``HH_CLIENT_SECRET`` из переменных окружения). Токен кэшируется в
    ``.hh_token.json`` с полем ``expires_at`` и переиспользуется между
    запусками. Если учётные данные не заданы или сервер отвечает 403 после
    обновления токена, парсер логирует WARNING и возвращает пустой DataFrame —
    пайплайн продолжает работу на данных trudvsem.
    """

    def __init__(
        self,
        region: RegionConfig,
        *,
        client_id: str | None = None,
        client_secret: str | None = None,
        token_file: Path | str | None = None,
        limit: int | None = None,
        geocoder: Any = None,
        use_geocoding: bool = True,
        save_raw: bool = True,
    ) -> None:
        super().__init__(region)
        self.client_id = client_id if client_id is not None else HH_CLIENT_ID
        self.client_secret = client_secret if client_secret is not None else HH_CLIENT_SECRET
        self.token_file = (
            Path(token_file) if token_file is not None else Path(HH_TOKEN_FILE)
        )
        self.limit = (
            min(int(limit), int(HH_MAX_VACANCIES))
            if limit is not None
            else int(HH_MAX_VACANCIES)
        )
        self.geocoder = geocoder
        self.use_geocoding = bool(use_geocoding) and bool(GEOCODING_ENABLED)
        self.save_raw = bool(save_raw)
        self._raw_dir = Path(RAW_DIR)
        self._access_token: str | None = None
        self._token_refreshed = False
        self._user_agent = HH_USER_AGENT

    # -- OAuth ---------------------------------------------------------------
    def _load_cached_token(self) -> dict[str, Any] | None:
        """Прочитать кэш токена из файла (если он валиден и не истёк)."""
        try:
            if not self.token_file.is_file():
                return None
            payload = json.loads(self.token_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        if not _clean(payload.get("access_token")):
            return None
        return payload

    def _save_token(self, token: str, expires_in: float) -> None:
        """Сохранить токен и момент истечения в файл кэша."""
        try:
            self.token_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "access_token": token,
                "token_type": "bearer",
                "expires_at": time.time() + max(60.0, expires_in - 60.0),
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            self.token_file.write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
            self.logger.info("hh: токен сохранён в %s", self.token_file)
        except OSError as exc:
            self.logger.warning("hh: не удалось сохранить токен: %s", exc)

    def _request_token(self) -> str | None:
        """Запросить новый access-токен у OAuth-сервера HeadHunter."""
        data = {
            "grant_type": "client_credentials",
            "client_id": self.client_id,
            "client_secret": self.client_secret,
        }
        for attempt in range(max(1, int(HH_MAX_RETRIES))):
            try:
                response = self.session.post(
                    HH_OAUTH_URL, data=data, timeout=float(HH_TIMEOUT_S)
                )
            except requests.RequestException as exc:
                self.logger.warning(
                    "hh: ошибка OAuth-запроса (попытка %d/%d): %s",
                    attempt + 1,
                    HH_MAX_RETRIES,
                    exc,
                )
            else:
                if response.status_code == 200:
                    try:
                        payload = response.json()
                    except ValueError:
                        payload = {}
                    token = _clean(payload.get("access_token"))
                    if token:
                        expires_in = _to_float(payload.get("expires_in")) or 3600.0
                        self._save_token(token, expires_in)
                        return token
                    self.logger.warning("hh: OAuth-ответ не содержит access_token")
                    return None
                self.logger.warning("hh: OAuth вернул HTTP %s", response.status_code)
                if response.status_code in (400, 401, 403):
                    return None
            if attempt < max(1, int(HH_MAX_RETRIES)) - 1:
                time.sleep(max(0.0, float(HH_RETRY_DELAY_S) * (2 ** attempt)))
        return None

    def _ensure_token(self, force: bool = False) -> str | None:
        """Вернуть действующий токен: из кэша или после OAuth-запроса."""
        cached = self._load_cached_token()
        if (
            cached is not None
            and not force
            and float(_to_float(cached.get("expires_at")) or 0.0) > time.time() + 60.0
        ):
            self.logger.info("hh: использую кэшированный токен")
            return _clean(cached.get("access_token"))

        token = self._request_token()
        if token is not None:
            return token
        if cached is not None:
            self.logger.warning("hh: не удалось обновить токен, использую кэшированный")
            return _clean(cached.get("access_token"))
        return None

    # -- HTTP ----------------------------------------------------------------
    def _api_get_page(self, page: int) -> dict[str, Any] | None:
        """Запросить страницу вакансий HH с обновлением токена при 403."""
        params = {
            "area": int(self.region.code_hh),
            "page": int(page),
            "per_page": int(HH_PER_PAGE),
        }
        headers = {"Authorization": f"Bearer {self._access_token}"}
        for attempt in range(max(1, int(HH_MAX_RETRIES))):
            try:
                response = self.session.get(
                    f"{HH_BASE_URL}/vacancies",
                    params=params,
                    headers=headers,
                    timeout=float(HH_TIMEOUT_S),
                )
            except requests.RequestException as exc:
                self.logger.warning(
                    "hh: ошибка запроса страницы %d (попытка %d/%d): %s",
                    page,
                    attempt + 1,
                    HH_MAX_RETRIES,
                    exc,
                )
            else:
                if response.status_code == 403:
                    if not self._token_refreshed:
                        self._token_refreshed = True
                        self.logger.warning(
                            "hh: HTTP 403, пробую обновить токен один раз"
                        )
                        new_token = self._ensure_token(force=True)
                        if new_token:
                            self._access_token = new_token
                            headers = {"Authorization": f"Bearer {new_token}"}
                            continue
                    self.logger.warning("hh: доступ запрещён (HTTP 403)")
                    return None
                if response.status_code == 200:
                    try:
                        return response.json()
                    except ValueError:
                        self.logger.warning("hh: некорректный JSON страницы %d", page)
                        return None
                if response.status_code in (429, 500, 502, 503, 504):
                    self.logger.warning(
                        "hh: HTTP %s на странице %d", response.status_code, page
                    )
                else:
                    self.logger.warning(
                        "hh: неожиданный HTTP %s на странице %d",
                        response.status_code,
                        page,
                    )
                    return None
            if attempt < max(1, int(HH_MAX_RETRIES)) - 1:
                time.sleep(max(0.0, float(HH_RETRY_DELAY_S) * (2 ** attempt)))
        return None

    def _save_page(self, page_number: int, payload: Mapping[str, Any]) -> None:
        """Сохранить сырую страницу HH в ``data/raw``."""
        if not self.save_raw:
            return
        try:
            self._raw_dir.mkdir(parents=True, exist_ok=True)
            path = self._raw_dir / f"hh_page_{page_number}.json"
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        except OSError as exc:
            self.logger.warning("hh: не удалось сохранить сырую страницу: %s", exc)

    # -- разбор вакансии -----------------------------------------------------
    def _hh_city(self, item: Mapping[str, Any], address: str) -> str:
        """Определить город вакансии HH по area/адресу."""
        area = item.get("area")
        area = area if isinstance(area, Mapping) else {}
        area_name = _clean(area.get("name"))
        if area_name and area_name != self.region.name:
            city = normalize_city(area_name, self.region)
            if city:
                return city
        city = extract_city_from_address(address, self.region)
        if city:
            return city
        if str(area.get("id")) == str(self.region.code_hh):
            if self.region.key_cities:
                return self.region.key_cities[0]
            return "Екатеринбург"
        city = self._geocoder_extract_city(address)
        return city

    def _vacancy_to_row(self, item: Mapping[str, Any]) -> dict[str, Any] | None:
        """Преобразовать вакансию HH в строку ``VacancySchema``."""
        vacancy_id = _clean(item.get("id"))
        job_name = _clean(item.get("name"))
        if not vacancy_id or not job_name:
            return None

        salary = item.get("salary")
        salary = salary if isinstance(salary, Mapping) else {}
        salary_min = _to_float(salary.get("from"))
        salary_max = _to_float(salary.get("to"))

        experience_block = item.get("experience")
        experience: float | None
        if isinstance(experience_block, Mapping):
            code = _clean(experience_block.get("id"))
            experience = HH_EXPERIENCE_YEARS.get(code)
            if experience is None:
                experience = normalize_experience(experience_block.get("name"))
        else:
            experience = normalize_experience(experience_block)

        employer = item.get("employer")
        employer = employer if isinstance(employer, Mapping) else {}
        employer_name = _clean(employer.get("name"))

        address_block = item.get("address")
        address_block = address_block if isinstance(address_block, Mapping) else {}
        area = item.get("area")
        area = area if isinstance(area, Mapping) else {}
        address = _clean(address_block.get("raw")) or _clean(area.get("name"))

        lat = _safe_coord(address_block.get("lat"), "lat")
        lon = _safe_coord(address_block.get("lng", address_block.get("lon")), "lon")
        if (lat is None or lon is None) and address:
            geocoded = self._forward_geocode(address)
            if geocoded is not None:
                lat, lon = geocoded

        roles = item.get("professional_roles")
        role_name = ""
        if isinstance(roles, list) and roles:
            first_role = roles[0]
            if isinstance(first_role, Mapping):
                role_name = _clean(first_role.get("name"))
            else:
                role_name = _clean(first_role)
        category = normalize_category(role_name, job_name)

        row: dict[str, Any] = {
            "id": vacancy_id,
            "job_name": job_name,
            "salary_min": salary_min,
            "salary_max": salary_max,
            "experience": experience,
            "education": EDUCATION_UNKNOWN,
            "employer_name": employer_name,
            "address": address,
            "category": category,
            "lat": lat,
            "lon": lon,
            "source_date": _clean(item.get("published_at")),
            "city": self._hh_city(item, address),
            "source": "hh",
            "specialisation": role_name,
        }
        return row

    # -- публичный вход ------------------------------------------------------
    def _parse_impl(self) -> pd.DataFrame:
        """Собрать вакансии HH (не более :data:`config.HH_MAX_VACANCIES`)."""
        if not self.client_id or not self.client_secret:
            self.logger.warning(
                "hh: не заданы HH_CLIENT_ID/HH_CLIENT_SECRET — источник пропущен"
            )
            return _empty_vacancy_frame()

        self.logger.info(
            "hh: старт (area=%s, limit=%d)", self.region.code_hh, self.limit
        )
        self._token_refreshed = False
        self._access_token = self._ensure_token()
        if not self._access_token:
            self.logger.warning("hh: не удалось получить access-токен — источник пропущен")
            return _empty_vacancy_frame()

        rows: list[dict[str, Any]] = []
        page = 0
        pages_total: int | None = None
        max_pages_by_limit = int(math.ceil(self.limit / float(HH_PER_PAGE)))

        while len(rows) < self.limit and page < max_pages_by_limit:
            if page * HH_PER_PAGE >= HH_MAX_VACANCIES:
                break
            payload = self._api_get_page(page)
            if payload is None:
                if rows:
                    self.logger.warning(
                        "hh: страница %d недоступна, возвращаю частичный результат (%d)",
                        page,
                        len(rows),
                    )
                break
            self._save_page(page + 1, payload)
            items = payload.get("items")
            items = items if isinstance(items, list) else []
            if not items:
                break
            for item in items:
                if not isinstance(item, Mapping):
                    continue
                row = self._vacancy_to_row(item)
                if row is not None:
                    rows.append(row)
                if len(rows) >= self.limit:
                    break
            total_pages = _to_float(payload.get("pages"))
            pages_total = int(total_pages) if total_pages is not None else None
            page += 1
            if pages_total is not None and page >= pages_total:
                break
            if page * HH_PER_PAGE >= HH_MAX_VACANCIES:
                break
            time.sleep(0.2)

        self.logger.info(
            "hh: собрано %d вакансий (страниц %d, всего страниц %s)",
            len(rows),
            page,
            pages_total if pages_total is not None else "?",
        )
        if not rows:
            return _empty_vacancy_frame()
        return pd.DataFrame(rows).reset_index(drop=True)


# ---------------------------------------------------------------------------
# CBRParser
# ---------------------------------------------------------------------------
class CBRParser(BaseParser):
    """Справочник кредитных организаций ЦБ РФ (``XML_bic.asp``).

    Справочник нужен для верификации банковских объектов OSM по названию.
    XML отдаётся в кодировке windows-1251, поэтому он разбирается из байтов
    (объявление кодировки внутри документа учитывается ElementTree). Ответ
    кэшируется на диск; кэш переиспользуется в пределах
    :data:`config.CBR_CACHE_TTL_HOURS` часов.
    """

    schema = None

    def __init__(
        self,
        *,
        url: str | None = None,
        cache_file: Path | str | None = None,
        timeout: int | None = None,
        encoding: str | None = None,
    ) -> None:
        # Справочник ЦБ не привязан к региону, поэтому регион не передаётся.
        super().__init__(region=None)  # type: ignore[arg-type]
        self.url = url or CBR_BIC_URL
        self.cache_file = (
            Path(cache_file) if cache_file is not None else Path(CBR_CACHE_FILE)
        )
        self.timeout = int(timeout if timeout is not None else CBR_TIMEOUT_S)
        self.encoding = encoding or CBR_ENCODING
        self._bank_frame: pd.DataFrame | None = None

    # -- кэш и загрузка ------------------------------------------------------
    def _cache_is_fresh(self) -> bool:
        """Проверить, что файл кэша существует и не старше TTL."""
        try:
            if not self.cache_file.is_file():
                return False
            age_hours = (time.time() - self.cache_file.stat().st_mtime) / 3600.0
            return age_hours <= float(CBR_CACHE_TTL_HOURS)
        except OSError:
            return False

    def _read_cache(self) -> bytes | None:
        """Прочитать кэш XML с диска."""
        try:
            return self.cache_file.read_bytes()
        except OSError:
            return None

    def _download(self) -> bytes | None:
        """Скачать справочник XML с повторами и сохранить в кэш."""
        for attempt in range(max(1, int(CBR_MAX_RETRIES))):
            try:
                response = self.session.get(
                    self.url, timeout=float(self.timeout)
                )
            except requests.RequestException as exc:
                self.logger.warning(
                    "cbr: ошибка загрузки (попытка %d/%d): %s",
                    attempt + 1,
                    CBR_MAX_RETRIES,
                    exc,
                )
            else:
                if response.status_code == 200 and response.content:
                    try:
                        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
                        self.cache_file.write_bytes(response.content)
                    except OSError as exc:
                        self.logger.warning("cbr: не удалось сохранить кэш: %s", exc)
                    return response.content
                self.logger.warning(
                    "cbr: HTTP %s при загрузке справочника", response.status_code
                )
            if attempt < max(1, int(CBR_MAX_RETRIES)) - 1:
                time.sleep(2.0 * (2 ** attempt))
        return None

    def _parse_xml(self, xml_bytes: bytes) -> pd.DataFrame:
        """Разобрать XML справочника БИК в DataFrame ``name``/``bic`` (+extra)."""
        try:
            root = ET.fromstring(xml_bytes)
        except ET.ParseError as exc:
            self.logger.error("cbr: не удалось разобрать XML: %s", exc)
            return _empty_cbr_frame()

        records: list[dict[str, Any]] = []
        extra_keys: set[str] = set()
        for record in root.findall("Record"):
            name = _clean(record.findtext("ShortName"))
            bic = _clean(record.findtext("Bic"))
            if not name or not bic:
                continue
            row: dict[str, Any] = {"name": name, "bic": bic}
            for extra_tag, extra_column in (
                ("City", "city"),
                ("Regnum", "regnum"),
                ("Inn", "inn"),
            ):
                value = _clean(record.findtext(extra_tag))
                if value:
                    row[extra_column] = value
                    extra_keys.add(extra_column)
            records.append(row)

        if not records:
            self.logger.error("cbr: в ответе нет записей Record с ShortName/Bic")
            return _empty_cbr_frame()

        ordered_extras = [key for key in ("city", "regnum", "inn") if key in extra_keys]
        frame = pd.DataFrame(records, columns=["name", "bic", *ordered_extras])
        frame = frame.dropna(subset=["name", "bic"]).reset_index(drop=True)
        self.logger.info("cbr: загружено банков — %d", len(frame))
        return frame

    # -- публичный API -------------------------------------------------------
    def _parse_impl(self) -> pd.DataFrame:
        """Получить справочник: из кэша (если свежий) или из сети."""
        xml_bytes: bytes | None = None
        if self._cache_is_fresh():
            xml_bytes = self._read_cache()
            if xml_bytes is not None:
                self.logger.info("cbr: использую свежий кэш %s", self.cache_file)
        if xml_bytes is None:
            xml_bytes = self._download()
        if xml_bytes is None:
            stale = self._read_cache()
            if stale is not None:
                self.logger.warning("cbr: сеть недоступна, использую устаревший кэш")
                xml_bytes = stale
        if xml_bytes is None:
            self.logger.error("cbr: не удалось получить справочник БИК")
            return _empty_cbr_frame()
        return self._parse_xml(xml_bytes)

    def get_bank_names(self) -> list[str]:
        """Вернуть список кратких наименований банков (``ShortName``)."""
        if self._bank_frame is None:
            self._bank_frame = self.parse()
        return [str(name) for name in self._bank_frame["name"].dropna().tolist()]


def _empty_cbr_frame() -> pd.DataFrame:
    """Пустой каркас справочника БИК (колонки ``name``/``bic``)."""
    return pd.DataFrame(
        {
            "name": pd.Series(dtype="object"),
            "bic": pd.Series(dtype="object"),
        }
    )


# Имена функций-утилит, которые удобно использовать другим слоям пайплайна.
NORMALIZATION_HELPERS: tuple[str, ...] = (
    "parse_salary_range",
    "normalize_experience",
    "normalize_education",
    "normalize_category",
    "normalize_city",
    "extract_city_from_address",
)
