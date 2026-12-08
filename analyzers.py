"""Слой Analyze ETL-пайплайна «Экономическая активность региона».

Модуль содержит четыре независимых анализатора и вспомогательный геокодер:

* :class:`GeocoderModule` — обёртка над Nominatim (прямое/обратное геокодирование,
  жёсткий rate limit, JSON-кэш, лимит запросов на прогон, извлечение города из
  адреса по региональному профилю :class:`config.RegionConfig`);
* :class:`BankAnalyzer` — нечёткая верификация банковских объектов OSM по
  официальному справочнику кредитных организаций ЦБ РФ;
* :class:`MatchingAnalyzer` — пространственное связывание вакансий с объектами
  инфраструктуры (формула Haversine, пороги по типам объектов, бонус за
  совпадение названий);
* :class:`StatisticsAnalyzer` — агрегированные показатели рынка труда региона.

Архитектурные принципы:

* все классы анализаторов наследуют :class:`BaseAnalyzer` (Liskov substitution);
* зависимости — только ``config``, ``schemas``, stdlib, ``numpy``, ``pandas``,
  ``requests``; модуль импортируется без сети и не импортирует ``parsers`` /
  ``visualizers`` (иначе возникли бы циклические импорты);
* любые ошибки внешних сервисов логируются как WARNING и не роняют пайплайн;
* расстояния считаются векторизованно на ``numpy`` (без двойного Python-цикла
  по 17 тысячам вакансий и тысячам объектов).
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from data_quality import address_has_number, salary_values, with_object_ids

from config import (
    BANK_VERIFY_MIN_SCORE,
    BANK_VERIFY_MIN_TOKEN_LEN,
    DEFAULT_REGION,
    GEOCODING_ENABLED,
    MATCH_DISTANCE_KM,
    MATCH_MAX_DISTANCE_KM,
    MATCH_MAX_VACANCY_OBJECTS,
    MATCH_NAME_BONUS,
    MATCH_NAME_MIN_OVERLAP,
    NOMINATIM_BASE_URL,
    NOMINATIM_CACHE_FILE,
    NOMINATIM_MAX_REQUESTS_PER_RUN,
    NOMINATIM_MAX_RETRIES,
    NOMINATIM_RATE_LIMIT_S,
    NOMINATIM_TIMEOUT_S,
    NOMINATIM_USER_AGENT,
    REGIONS,
    RegionConfig,
)
from schemas import (
    OBJECT_TYPES,
    BankSchema,
    MatchedVacancySchema,
    StatisticsSchema,
)

try:  # pragma: no cover - requests обязателен в проекте, импорт не должен ломать слой
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore[assignment]

__all__ = [
    "BaseAnalyzer",
    "GeocoderModule",
    "BankAnalyzer",
    "MatchingAnalyzer",
    "StatisticsAnalyzer",
    "haversine_km",
    "normalize_text",
    "normalize_address",
    "extract_city_from_address",
]

LOGGER = logging.getLogger(__name__)

#: Средний радиус Земли (IUGG), км.
_EARTH_RADIUS_KM: float = 6371.0088

#: Заведомо нерабочий User-Agent: Nominatim отвечает 403 на placeholder-контакты.
_PLACEHOLDER_USER_AGENT_PATTERN = re.compile(
    r"(?:example\.(?:com|org|net)|your[-_.]?email|test@)", flags=re.IGNORECASE
)
#: Запасной User-Agent без контактных данных (Nominatim его принимает).
_FALLBACK_USER_AGENT: str = "Sverdlovsk-EconomicActivity-ETL/1.0"

#: Ожидаемый порядок типов объектов в таблицах и на карте.
_OBJECT_TYPE_ORDER: tuple[str, ...] = tuple(OBJECT_TYPES)

#: Колонки, которые обязана содержать таблица объектов инфраструктуры.
_INFRASTRUCTURE_STANDARD_COLUMNS: tuple[str, ...] = (
    "name",
    "address",
    "object_type",
    "lat",
    "lon",
)

#: Ключи таблицы объектов в статистике (уникальность объекта).
_OBJECT_KEY_COLUMNS: tuple[str, ...] = (
    "object_id",
    "object_name",
    "object_type",
    "__lat_key",
    "__lon_key",
)

#: Колонки таблицы ``objects`` в результате :class:`StatisticsAnalyzer`.
_OBJECTS_COLUMNS: dict[str, str] = {
    "object_name": "object",
    "object_type": "object",
    "city": "object",
    "lat": "float64",
    "lon": "float64",
    "vacancy_count": "int64",
    "avg_salary": "float64",
    "median_salary": "float64",
    "professions": "object",
    "object_id": "object",
}

#: Метки требований к опыту (порядок = порядок на графике).
_EXPERIENCE_ORDER: tuple[str, ...] = (
    "Без опыта (0)",
    "1-3 года",
    "3-6 лет",
    "Более 6 лет",
    "Не указано",
)

#: Значения по умолчанию для текстовых полей статистики.
_TEXT_DEFAULTS: dict[str, str] = {
    "job_name": "Не указано",
    "employer_name": "Не указано",
    "city": "Не указан город",
    "category": "Не указано",
    "education": "Не указано",
}


# ---------------------------------------------------------------------------
# Общие вспомогательные функции
# ---------------------------------------------------------------------------
def _default_region() -> RegionConfig:
    """Вернуть регион по умолчанию из :data:`config.DEFAULT_REGION`."""
    return REGIONS.get(DEFAULT_REGION) or next(iter(REGIONS.values()))


def _clean_text_value(value: Any) -> str | None:
    """Привести значение к непустой строке, не превращая пропуски в ``"nan"``."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.replace("\u00a0", " ").strip()
        return text or None
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        # ``pd.isna`` для списков/массивов возвращает массив — это не пропуск.
        pass
    text = str(value).replace("\u00a0", " ").strip()
    return text or None


def _is_missing(value: Any) -> bool:
    """Проверить, что скалярное значение пустое (None/NaN/NaT)."""
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def normalize_text(value: Any) -> str:
    """Нормализовать текст: нижний регистр, ``ё`` → ``е``, схлопывание пробелов."""
    text = _clean_text_value(value)
    if not text:
        return ""
    text = text.lower().replace("ё", "е")
    return re.sub(r"\s+", " ", text).strip()


#: Шестизначные почтовые индексы, которые в адресах только мешают.
_INDEX_PATTERN = re.compile(r"\b(?:индекс\s*)?\d{6}\b", flags=re.IGNORECASE)
#: Всё, что не буква/цифра/пробел (пунктуация, кавычки, дефисы, «№»).
_NOISE_PATTERN = re.compile(r"[^0-9a-zа-я\s]+")
_CITY_BOUNDARY_LEFT = r"(?<![0-9a-zа-я])"
_CITY_BOUNDARY_RIGHT = r"(?![0-9a-zа-я])"


def normalize_address(value: Any) -> str:
    """Нормализовать адрес для кэша/сравнений.

    Приводит строку к нижнему регистру, заменяет ``ё`` на ``е``, убирает
    почтовые индексы и пунктуацию, схлопывает пробелы. Именно такая форма
    используется в ключах JSON-кэша Nominatim.
    """
    text = normalize_text(value)
    if not text:
        return ""
    text = _INDEX_PATTERN.sub(" ", text)
    text = _NOISE_PATTERN.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def _find_alias_in_text(normalized_text: str, alias: str) -> bool:
    """Найти алиас в нормализованном тексте как отдельное словосочетание."""
    normalized_alias = normalize_address(alias)
    if not normalized_alias or not normalized_text:
        return False
    pattern = (
        _CITY_BOUNDARY_LEFT + re.escape(normalized_alias) + _CITY_BOUNDARY_RIGHT
    )
    return bool(re.search(pattern, normalized_text))


def extract_city_from_address(address: Any, region: RegionConfig) -> str | None:
    """Извлечь город из адреса по профилю региона.

    Алгоритм:

    1. адрес и алиасы нормализуются (:func:`normalize_address`);
    2. ищется самый длинный алиас из ``region.city_aliases`` (регистронезависимо,
       с учётом форм «г.», «город», падежей, зашитых в алиасы) — возвращается
       каноническое название города;
    3. дополнительно проверяются канонические названия из ``region.city_coords``;
    4. если ничего не найдено — регулярное выражение для конструкций
       «г. <Слово>» / «<Слово> г.»; возвращается исходное написание;
    5. иначе ``None``.
    """
    original = _clean_text_value(address)
    if not original:
        return None

    best_city: str | None = None
    best_length = 0

    normalized = normalize_address(original)
    if normalized:
        for city, aliases in region.city_aliases.items():
            for alias in aliases:
                if _find_alias_in_text(normalized, alias):
                    alias_length = len(normalize_address(alias))
                    if alias_length > best_length:
                        best_length = alias_length
                        best_city = city
        if best_city is None:
            # Города может не быть в алиасах — проверяем канонические названия.
            for city in region.city_coords:
                normalized_city = normalize_address(city)
                if not normalized_city:
                    continue
                pattern = (
                    _CITY_BOUNDARY_LEFT
                    + re.escape(normalized_city)
                    + _CITY_BOUNDARY_RIGHT
                )
                if re.search(pattern, normalized) and len(normalized_city) > best_length:
                    best_length = len(normalized_city)
                    best_city = city
        if best_city is not None:
            return best_city

    # Фолбэк: явные конструкции «г. X», «город X», «X г.» — исходное написание.
    for pattern in (
        r"(?:^|[\s,.;])(?:г\.?|город)\s+([А-ЯЁA-Z][\w\-]+)",
        r"([А-ЯЁA-Z][\w\-]+)\s+г\.?(?:[\s,.;]|$)",
    ):
        match = re.search(pattern, original)
        if match:
            return match.group(1)
    return None


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Расстояние между двумя точками по формуле Haversine, км.

    Радиус Земли — 6371.0088 км (IUGG). Функция скалярная; для матрицы
    расстояний используется внутренняя :func:`_haversine_matrix`.
    """
    lat1_rad = math.radians(float(lat1))
    lat2_rad = math.radians(float(lat2))
    delta_lat = lat2_rad - lat1_rad
    delta_lon = math.radians(float(lon2) - float(lon1))
    h = (
        math.sin(delta_lat / 2.0) ** 2
        + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(delta_lon / 2.0) ** 2
    )
    return 2.0 * _EARTH_RADIUS_KM * math.asin(math.sqrt(min(max(h, 0.0), 1.0)))


def _haversine_matrix(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: np.ndarray,
    lon2: np.ndarray,
) -> np.ndarray:
    """Векторизованная матрица расстояний ``len(lat1) × len(lat2)``, км."""
    lat1_rad = np.radians(np.asarray(lat1, dtype=float))[:, None]
    lon1_rad = np.radians(np.asarray(lon1, dtype=float))[:, None]
    lat2_rad = np.radians(np.asarray(lat2, dtype=float))[None, :]
    lon2_rad = np.radians(np.asarray(lon2, dtype=float))[None, :]
    delta_lat = lat2_rad - lat1_rad
    delta_lon = lon2_rad - lon1_rad
    h = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon / 2.0) ** 2
    )
    return 2.0 * _EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def _salary_series(frame: pd.DataFrame) -> pd.Series:
    """Средняя зарплата по вакансии из ``salary_min`` / ``salary_max``.

    Если задана только одна граница — используется она, если обе пусты —
    ``NaN`` (такая вакансия не участвует в зарплатной статистике).
    """
    return salary_values(frame)


def _empty_frame(columns: Mapping[str, str]) -> pd.DataFrame:
    """Создать пустой DataFrame с объявленными колонками и типами."""
    data: dict[str, pd.Series] = {}
    for column, dtype in columns.items():
        if dtype.startswith("int"):
            data[column] = pd.Series(dtype="int64")
        elif dtype.startswith("float"):
            data[column] = pd.Series(dtype="float64")
        else:
            data[column] = pd.Series(dtype="object")
    return pd.DataFrame(data)


def _experience_label(value: Any) -> str:
    """Перевести числовой опыт (лет) в человекочитаемую метку."""
    if _is_missing(value):
        return "Не указано"
    try:
        years = float(value)
    except (TypeError, ValueError):
        return "Не указано"
    if not math.isfinite(years):
        return "Не указано"
    if years <= 0:
        return "Без опыта (0)"
    if years <= 3:
        return "1-3 года"
    if years <= 6:
        return "3-6 лет"
    return "Более 6 лет"


# ---------------------------------------------------------------------------
# Базовый класс анализатора
# ---------------------------------------------------------------------------
class BaseAnalyzer(ABC):
    """Базовый класс всех анализаторов (контракт «вход → результат»).

    Наследники реализуют :meth:`analyze`. Единая точка входа позволяет
    подменять реализацию без изменения вызывающего кода (Liskov substitution).
    """

    @abstractmethod
    def analyze(self, payload: Any) -> Any:
        """Выполнить анализ над ``payload`` и вернуть результат."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Геокодер Nominatim
# ---------------------------------------------------------------------------
class GeocoderModule:
    """Клиент Nominatim с кэшем, лимитами и извлечением города.

    Параметры
    ---------
    region:
        Региональный профиль (нужен для :meth:`extract_city`).
    user_agent:
        User-Agent для Nominatim; по умолчанию из ``config``.
    rate_limit_s:
        Минимальный интервал между сетевыми запросами, секунды.
    cache_file:
        Путь к JSON-кэшу результатов.
    max_requests:
        Жёсткий лимит сетевых запросов за прогон.
    enabled:
        ``False`` превращает модуль в заглушку (все методы возвращают ``None``).
    timeout_s:
        Таймаут HTTP-запроса, секунды.

    Кэш — плоский JSON: ``{"q:<нормализованный адрес>": [lat, lon] | null,
    "r:<lat>,<lon>": "<адрес>"}``. Пропуски (``null``) тоже кэшируются, чтобы
    не повторять заведомо неудачные запросы.

    Если в User-Agent обнаружен placeholder-контакт (``example.com`` и т.п.),
    Nominatim отвечает ``403 Access denied``. Такой User-Agent автоматически
    заменяется запасным, а в лог пишется WARNING: правка ``config.py`` вне
    зоны ответственности модуля, но пайплайн не должен терять геокодирование.
    """

    #: Как часто автоматически сохранять кэш после новых записей.
    _AUTOSAVE_EVERY: int = 20

    def __init__(
        self,
        region: RegionConfig,
        *,
        user_agent: str | None = None,
        rate_limit_s: float | None = None,
        cache_file: Path | str | None = None,
        max_requests: int | None = None,
        enabled: bool | None = None,
        timeout_s: int | None = None,
    ) -> None:
        self.region = region
        resolved_user_agent = user_agent or NOMINATIM_USER_AGENT
        if _PLACEHOLDER_USER_AGENT_PATTERN.search(resolved_user_agent):
            # config.NOMINATIM_USER_AGENT содержит контакт-заглушку example.com,
            # на который Nominatim отвечает 403 Access denied. Правка config.py
            # вне зоны ответственности модуля, поэтому подменяем UA здесь.
            LOGGER.warning(
                "Nominatim отклоняет User-Agent с placeholder-контактом: %r — "
                "используется запасной %r. Задайте NOMINATIM_USER_AGENT с "
                "реальным контактом, иначе запросы будут заблокированы.",
                resolved_user_agent,
                _FALLBACK_USER_AGENT,
            )
            resolved_user_agent = _FALLBACK_USER_AGENT
        self.user_agent = resolved_user_agent
        self.rate_limit_s = float(
            NOMINATIM_RATE_LIMIT_S if rate_limit_s is None else rate_limit_s
        )
        self.cache_file = Path(
            NOMINATIM_CACHE_FILE if cache_file is None else cache_file
        )
        self.max_requests = int(
            NOMINATIM_MAX_REQUESTS_PER_RUN if max_requests is None else max_requests
        )
        self.enabled = bool(GEOCODING_ENABLED if enabled is None else enabled)
        self.timeout_s = int(
            NOMINATIM_TIMEOUT_S if timeout_s is None else timeout_s
        )

        self._base_url = NOMINATIM_BASE_URL.rstrip("/")
        self._session: Any = None
        self._cache: dict[str, Any] = {}
        self._cache_loaded = False
        self._cache_dirty = False
        self._new_entries = 0
        self._requests_made = 0
        self._last_request_ts = 0.0
        self._limit_warned = False

    # -- публичные свойства -------------------------------------------------
    @property
    def requests_made(self) -> int:
        """Количество фактически выполненных сетевых запросов."""
        return self._requests_made

    @property
    def cache_size(self) -> int:
        """Количество записей в кэше (для диагностики)."""
        return len(self._ensure_cache())

    # -- кэш ----------------------------------------------------------------
    def _ensure_cache(self) -> dict[str, Any]:
        """Лениво прочитать JSON-кэш с диска."""
        if self._cache_loaded:
            return self._cache
        self._cache_loaded = True
        if not self.cache_file.is_file():
            return self._cache
        try:
            with self.cache_file.open("r", encoding="utf-8") as handle:
                loaded = json.load(handle)
        except (OSError, ValueError) as exc:
            LOGGER.warning(
                "Не удалось прочитать кэш Nominatim %s: %s", self.cache_file, exc
            )
            return self._cache
        if isinstance(loaded, dict):
            self._cache = {str(key): value for key, value in loaded.items()}
        else:
            LOGGER.warning(
                "Кэш Nominatim %s имеет неожиданный формат — он будет перезаписан",
                self.cache_file,
            )
        return self._cache

    def save_cache(self) -> None:
        """Сохранить кэш на диск (атомарность не критична, ошибки логируются)."""
        cache = self._ensure_cache()
        try:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_file.open("w", encoding="utf-8") as handle:
                json.dump(cache, handle, ensure_ascii=False, indent=2, sort_keys=True)
        except OSError as exc:
            LOGGER.warning(
                "Не удалось сохранить кэш Nominatim %s: %s", self.cache_file, exc
            )
        self._cache_dirty = False
        self._new_entries = 0

    def _store_cache(self, key: str, value: Any) -> None:
        """Положить значение в кэш и, при необходимости, автосохранить его."""
        cache = self._ensure_cache()
        cache[key] = value
        self._cache_dirty = True
        self._new_entries += 1
        if self._new_entries >= self._AUTOSAVE_EVERY:
            self.save_cache()

    # -- сетевой слой -------------------------------------------------------
    def _get_session(self) -> Any:
        """Лениво создать ``requests.Session`` с нужными заголовками."""
        if requests is None:  # pragma: no cover - защита от отсутствия зависимости
            return None
        if self._session is None:
            self._session = requests.Session()
            self._session.headers.update(
                {
                    "User-Agent": self.user_agent,
                    "Accept": "application/json",
                }
            )
        return self._session

    def _reserve_request(self) -> bool:
        """Занять одну единицу лимита запросов; ``False`` — лимит исчерпан."""
        if self.max_requests <= self._requests_made:
            if not self._limit_warned:
                self._limit_warned = True
                LOGGER.warning(
                    "Достигнут лимит запросов Nominatim за прогон (%d) — "
                    "геокодирование остановлено, недостающие адреса останутся "
                    "без координат",
                    self.max_requests,
                )
            return False
        self._requests_made += 1
        return True

    def _throttle(self) -> None:
        """Выдержать паузу, чтобы не нарушить политику Nominatim (≤ 1 req/s)."""
        now = time.monotonic()
        if self._last_request_ts and self.rate_limit_s > 0:
            wait = self.rate_limit_s - (now - self._last_request_ts)
            if wait > 0:
                time.sleep(wait)
        self._last_request_ts = time.monotonic()

    def _request(self, path: str, params: Mapping[str, Any]) -> Any:
        """Выполнить GET-запрос к Nominatim с повторами; ошибки → ``None``."""
        if not self.enabled:
            return None
        session = self._get_session()
        if session is None:  # pragma: no cover - requests установлен в проекте
            LOGGER.warning("Библиотека requests недоступна — геокодирование отключено")
            return None

        url = f"{self._base_url}/{path.lstrip('/')}"
        attempts = max(1, int(NOMINATIM_MAX_RETRIES) + 1)
        for attempt in range(attempts):
            if not self._reserve_request():
                return None
            self._throttle()
            try:
                response = session.get(url, params=dict(params), timeout=self.timeout_s)
                response.raise_for_status()
                return response.json()
            except requests.HTTPError as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                LOGGER.warning(
                    "Nominatim %s: попытка %d/%d не удалась (%s)",
                    path,
                    attempt + 1,
                    attempts,
                    exc,
                )
                if status is not None and 400 <= status < 500 and status != 429:
                    # Постоянный отказ (неверный запрос/блокировка) — повторы
                    # бесполезны и лишь расходуют лимит запросов.
                    return None
                if attempt + 1 < attempts:
                    time.sleep(min(1.0 * (attempt + 1), 5.0))
            except (requests.RequestException, ValueError) as exc:
                LOGGER.warning(
                    "Nominatim %s: попытка %d/%d не удалась (%s)",
                    path,
                    attempt + 1,
                    attempts,
                    exc,
                )
                if attempt + 1 < attempts:
                    time.sleep(min(1.0 * (attempt + 1), 5.0))
        return None

    # -- прямое/обратное геокодирование -------------------------------------
    @staticmethod
    def _coerce_point(value: Any) -> tuple[float, float] | None:
        """Привести значение из кэша/ответа к кортежу ``(lat, lon)``."""
        if value is None or _is_missing(value):
            return None
        try:
            lat, lon = float(value[0]), float(value[1])
        except (TypeError, ValueError, IndexError, KeyError):
            return None
        if not (math.isfinite(lat) and math.isfinite(lon)):
            return None
        return lat, lon

    def geocode(self, address: str | None) -> tuple[float, float] | None:
        """Прямое геокодирование адреса в ``(широта, долгота)``.

        Возвращает ``None``, если адрес пуст, геокодирование отключено,
        исчерпан лимит запросов или сервис не нашёл точку.
        """
        if not self.enabled:
            return None
        normalized = normalize_address(address)
        if not normalized:
            return None
        cache = self._ensure_cache()
        key = f"q:{normalized}"
        if key in cache:
            return self._coerce_point(cache[key])

        query = _clean_text_value(address) or normalized
        data = self._request(
            "search",
            {
                "q": query,
                "format": "jsonv2",
                "limit": 1,
                "accept-language": "ru",
            },
        )
        point: tuple[float, float] | None = None
        if isinstance(data, Sequence) and data and isinstance(data[0], Mapping):
            first = data[0]
            try:
                candidate = (float(first["lat"]), float(first["lon"]))
            except (KeyError, TypeError, ValueError):
                candidate = None
            if candidate is not None and all(math.isfinite(v) for v in candidate):
                point = candidate
        self._store_cache(key, None if point is None else [point[0], point[1]])
        return point

    def reverse_geocode(self, lat: float, lon: float) -> str | None:
        """Обратное геокодирование ``(lat, lon)`` в адрес (``display_name``)."""
        if not self.enabled:
            return None
        try:
            lat_value, lon_value = float(lat), float(lon)
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(lat_value) and math.isfinite(lon_value)):
            return None
        key = f"r:{lat_value:.5f},{lon_value:.5f}"
        cache = self._ensure_cache()
        if key in cache:
            return _clean_text_value(cache[key])

        data = self._request(
            "reverse",
            {
                "lat": f"{lat_value:.6f}",
                "lon": f"{lon_value:.6f}",
                "format": "jsonv2",
                "accept-language": "ru",
            },
        )
        display_name: str | None = None
        if isinstance(data, Mapping):
            display_name = _clean_text_value(data.get("display_name"))
        self._store_cache(key, display_name)
        return display_name

    # -- извлечение города --------------------------------------------------
    def extract_city(self, address: str | None) -> str | None:
        """Извлечь канонический город из адреса по ``region.city_aliases``."""
        return extract_city_from_address(address, self.region)


# ---------------------------------------------------------------------------
# Верификация банков по справочнику ЦБ РФ
# ---------------------------------------------------------------------------
#: Организационно-правовые формы и служебные слова, удаляемые при сравнении.
_BANK_LEGAL_FORMS: frozenset[str] = frozenset(
    {
        "пао",
        "ао",
        "оао",
        "зао",
        "ооо",
        "одо",
        "кб",
        "нко",
        "ано",
        "нао",
        "ип",
        "фгуп",
        "гуп",
        "муп",
        "некоммерческий",
        "открытое",
        "акционерное",
        "общество",
        "публичное",
        "закрытое",
        "непубличное",
        "коммерческий",
        "коммерческая",
        "небанковская",
        "кредитная",
        "организация",
        "филиал",
        "отделение",
        "представительство",
        "дополнительный",
        "офис",
        "оф",
        "ркц",
    }
)

#: Страновые маркеры, которые не различают банки.
_COUNTRY_MARKERS: frozenset[str] = frozenset({"россии", "россия", "рф"})

#: Слова «банк»/«банкомат» — их удаляют только по краям названия.
_GENERIC_BANK_TOKENS: frozenset[str] = frozenset(
    {"банк", "банка", "банке", "банку", "банкомат", "банкоматы", "bank", "atm"}
)

#: Названия, состоящие только из родовых слов: хвалёного вхождения мало.
_GENERIC_BANK_NAMES: frozenset[str] = frozenset(
    {"банк", "банкомат", "bank", "atm", "россии", "рф"}
)

# Явные варианты одного бренда; общего слова «банк» недостаточно.
_BANK_ALIASES = {
    "сбер": "сбербанк", "сбербанкроссии": "сбербанк",
    "банквтб": "втб", "втб24": "втб",
    "гпб": "газпромбанк", "банкгпб": "газпромбанк",
    "уральскийбанкреконструкциииразвития": "убрир",
    "тинькофф": "тбанк", "тинькоффбанк": "тбанк",
    "райффайзен": "райффайзенбанк",
    "тбанк": "тбанк",
}


class _BankName(NamedTuple):
    """Подготовленное к сравнению название банка."""

    official: str
    normalized: str
    compact: str
    tokens: frozenset[str]


def _trim_generic_bank_tokens(tokens: Sequence[str]) -> list[str]:
    """Убрать родовые слова «банк»/«банкомат» по краям названия."""
    result = list(tokens)
    while result and result[0] in _GENERIC_BANK_TOKENS:
        result.pop(0)
    while result and result[-1] in _GENERIC_BANK_TOKENS:
        result.pop()
    return result


def _prepare_bank_name(value: Any) -> _BankName:
    """Нормализовать название банка для нечёткого сравнения.

    Удаляются кавычки, пунктуация, ОПФ («ПАО», «АО», «ООО», «КБ», «НКО» и т.п.),
    страновые маркеры («России»), а родовое «банк» — только по краям названия.
    Если после очистки ничего не осталось, используется исходный набор токенов:
    так «Банк» и «ТБанк» не превращаются в пустую строку.
    """
    official = _clean_text_value(value) or ""
    text = normalize_text(official)
    text = re.sub(r"[^0-9a-zа-я]+", " ", text)
    tokens = [token for token in text.split() if token]
    core = [
        token
        for token in tokens
        if token not in _BANK_LEGAL_FORMS and token not in _COUNTRY_MARKERS
    ]
    trimmed = _trim_generic_bank_tokens(core)
    normalized = " ".join(trimmed).strip()
    compact = normalized.replace(" ", "")
    compact = _BANK_ALIASES.get("".join(core), _BANK_ALIASES.get(compact, compact))
    significant = frozenset(
        token for token in trimmed
        if len(token) >= BANK_VERIFY_MIN_TOKEN_LEN and token not in _GENERIC_BANK_TOKENS
    )
    if len(compact) < BANK_VERIFY_MIN_TOKEN_LEN or normalized in _GENERIC_BANK_NAMES:
        compact = ""
    return _BankName(official=official, normalized=normalized, compact=compact, tokens=significant)


def _extract_cbr_names(cbr: Any) -> list[str]:
    """Достать официальные названия банков из разных форм справочника ЦБ.

    Поддерживаются ``DataFrame`` (колонки ``name`` / ``short_name`` /
    ``ShortName`` либо первая колонка), ``Series``, список строк и одиночная
    строка. Пустые значения и дубликаты отбрасываются.
    """
    if cbr is None:
        return []
    names: list[Any] = []
    if isinstance(cbr, pd.DataFrame):
        column = next(
            (
                candidate
                for candidate in ("name", "short_name", "ShortName", "shortname", "Наименование")
                if candidate in cbr.columns
            ),
            None,
        )
        if column is not None:
            names = cbr[column].tolist()
        elif len(cbr.columns):
            names = cbr.iloc[:, 0].tolist()
    elif isinstance(cbr, pd.Series):
        names = cbr.tolist()
    elif isinstance(cbr, str):
        names = [cbr]
    elif isinstance(cbr, Iterable):
        names = list(cbr)
    else:
        return []

    result: list[str] = []
    seen: set[str] = set()
    for value in names:
        cleaned = _clean_text_value(value)
        if not cleaned:
            continue
        key = normalize_text(cleaned)
        if key in seen:
            continue
        seen.add(key)
        result.append(cleaned)
    return result


class BankAnalyzer(BaseAnalyzer):
    """Нечёткая верификация банков OSM по справочнику кредитных организаций ЦБ.

    Сопоставление двухуровневое (по методике ВКР): взаимное вхождение
    нормализованных названий, доля общих значимых токенов и ``difflib``
    ``SequenceMatcher``. Итоговый балл — максимум из этих сигналов, признак
    ``verified`` — балл не ниже ``threshold``.
    """

    #: Минимальный балл, при котором имя ЦБ попадает в колонку ``cbr_name``.
    _MIN_REPORTED_SCORE: float = 0.35
    #: Сколько кандидатов проверять через ``difflib``.
    _MAX_DIFFLIB_CANDIDATES: int = 8

    def __init__(
        self,
        cbr: pd.DataFrame | Sequence[str] | None = None,
        *,
        threshold: float = BANK_VERIFY_MIN_SCORE,
        cbr_frame: pd.DataFrame | None = None,
    ) -> None:
        self.threshold = float(threshold)
        source = cbr_frame if cbr is None and cbr_frame is not None else cbr
        official_names = _extract_cbr_names(source)
        self._official_names: list[str] = official_names
        self._names: list[_BankName] = [
            _prepare_bank_name(name) for name in official_names
        ]
        self._names = [name for name in self._names if name.compact]
        if not self._names:
            LOGGER.warning(
                "BankAnalyzer: справочник ЦБ РФ пуст или не содержит названий — "
                "все банки будут помечены как неподтверждённые"
            )

    # -- публичный API ------------------------------------------------------
    def analyze(self, banks: pd.DataFrame) -> pd.DataFrame:
        """Проставить банкам признаки ``verified`` / ``cbr_name`` / ``match_score``.

        Возвращает копию входной таблицы, прошедшую :meth:`BankSchema.validate`.
        Пустой вход → пустая таблица ``BankSchema`` с дополнительными колонками.
        """
        if banks is None:
            return self._empty_result()
        if not isinstance(banks, pd.DataFrame):
            try:
                banks = pd.DataFrame(banks)
            except (TypeError, ValueError):
                return self._empty_result()
        if banks.empty:
            if not self._names:
                LOGGER.warning(
                    "BankAnalyzer: пустой справочник ЦБ РФ, верификация невозможна"
                )
            return self._empty_result()
        if not self._names:
            LOGGER.warning(
                "BankAnalyzer: пустой справочник ЦБ РФ — все %d объектов "
                "останутся неподтверждёнными",
                len(banks),
            )

        frame = banks.copy()
        names = (
            frame["name"].tolist()
            if "name" in frame.columns
            else [None] * len(frame)
        )
        lookup: dict[str, tuple[bool, str | None, float]] = {}
        verified_flags: list[bool] = []
        cbr_names: list[str | None] = []
        scores: list[float] = []
        for value in names:
            key = "" if _is_missing(value) else str(value)
            cached = lookup.get(key)
            if cached is None:
                cached = self._verify(value)
                lookup[key] = cached
            verified_flags.append(cached[0])
            cbr_names.append(cached[1])
            scores.append(cached[2])

        frame["verified"] = pd.Series(verified_flags, index=frame.index, dtype="bool")
        frame["cbr_name"] = pd.Series(cbr_names, index=frame.index, dtype="object")
        frame["match_score"] = pd.Series(scores, index=frame.index, dtype="float64")
        frame["verification_status"] = np.select(
            [frame["verified"], frame["match_score"].ge(self.threshold)],
            ["name_matched", "ambiguous"], default="unmatched" if self._names else "missing_reference",
        )
        frame = self._ensure_bank_columns(frame)
        return BankSchema.validate(frame)

    # -- внутренняя логика --------------------------------------------------
    def _empty_result(self) -> pd.DataFrame:
        """Пустая таблица, совместимая с ``BankSchema`` и расширенными полями."""
        frame = BankSchema.empty()
        frame["cbr_name"] = pd.Series(dtype="object")
        frame["match_score"] = pd.Series(dtype="float64")
        return frame

    @staticmethod
    def _ensure_bank_columns(frame: pd.DataFrame) -> pd.DataFrame:
        """Достроить обязательные для ``BankSchema`` колонки, если их нет."""
        result = frame.copy()
        if "address" not in result.columns:
            result["address"] = None
        if "object_type" in result.columns:
            result["object_type"] = result["object_type"].where(
                result["object_type"].isin(OBJECT_TYPES), "bank"
            )
        elif "amenity" in result.columns:
            result["object_type"] = result["amenity"].map(
                lambda value: value if value in OBJECT_TYPES else "bank"
            )
        else:
            result["object_type"] = "bank"
        if "amenity" in result.columns:
            result["amenity"] = result["amenity"].where(
                result["amenity"].isin(("bank", "atm")), "bank"
            )
        else:
            result["amenity"] = result["object_type"].map(
                lambda value: "atm" if value == "atm" else "bank"
            )
        return result

    def _verify(self, name: Any) -> tuple[bool, str | None, float]:
        """Вернуть ``(verified, cbr_name, match_score)`` для одного названия."""
        if not self._names or _is_missing(name):
            return False, None, 0.0
        prepared = _prepare_bank_name(name)
        if not prepared.compact:
            return False, None, 0.0

        ranked = sorted(
            [(self._score(prepared, candidate), candidate) for candidate in self._names],
            key=lambda item: (-item[0], item[1].official),
        )
        if not ranked or ranked[0][0] <= 0:
            return False, None, 0.0
        best_score, best_name = ranked[0]
        ambiguous = len(ranked) > 1 and ranked[1][0] >= self.threshold and best_score - ranked[1][0] < 0.03
        verified = best_score >= self.threshold and not ambiguous
        cbr_name = (
            best_name.official if best_score >= self._MIN_REPORTED_SCORE else None
        )
        return verified, cbr_name, round(float(best_score), 4)

    def _prefilter(self, prepared: _BankName) -> list[_BankName]:
        """Быстрый отбор кандидатов из нескольких сотен названий ЦБ.

        Дешёвые проверки (вхождение подстроки, пересечение токенов) отсекают
        заведомо чужие банки; ``difflib`` запускается только для нескольких
        лучших кандидатов.
        """
        scored: list[tuple[float, _BankName]] = []
        for official in self._names:
            score = 0.0
            if prepared.normalized not in _GENERIC_BANK_NAMES:
                if len(prepared.compact) <= len(official.compact):
                    shorter, longer = prepared.compact, official.compact
                else:
                    shorter, longer = official.compact, prepared.compact
                if (
                    len(shorter) >= BANK_VERIFY_MIN_TOKEN_LEN
                    and shorter
                    and shorter in longer
                ):
                    score = 1.0 if len(shorter) >= 5 else 0.8
            if prepared.tokens and official.tokens:
                intersection = len(prepared.tokens & official.tokens)
                if intersection:
                    overlap = intersection / min(
                        len(prepared.tokens), len(official.tokens)
                    )
                    if overlap >= MATCH_NAME_MIN_OVERLAP:
                        score = max(score, min(0.95, overlap))
            if score:
                scored.append((score, official))
        if scored:
            scored.sort(key=lambda item: item[0], reverse=True)
            return [item[1] for item in scored[: self._MAX_DIFFLIB_CANDIDATES]]
        # Ни вхождений, ни общих токенов: возможна опечатка — сравниваем
        # «однофамильцев» по первым двум символам.
        prefix = prepared.compact[:2]
        if not prefix:
            return []
        return [name for name in self._names if name.compact[:2] == prefix][
            : self._MAX_DIFFLIB_CANDIDATES * 2
        ]

    @staticmethod
    def _score(osm: _BankName, cbr: _BankName) -> float:
        """Балл схожести названия OSM с официальным названием ЦБ (0..1)."""
        if not osm.compact or not cbr.compact:
            return 0.0
        if osm.compact == cbr.compact:
            return 1.0
        containment = 0.0
        if osm.normalized not in _GENERIC_BANK_NAMES:
            if len(osm.compact) <= len(cbr.compact):
                shorter, longer = osm.compact, cbr.compact
            else:
                shorter, longer = cbr.compact, osm.compact
            if len(shorter) >= 4 and shorter in longer and len(shorter) / len(longer) >= 0.75:
                containment = 0.9
        ratio = SequenceMatcher(None, osm.compact, cbr.compact).ratio()
        overlap_score = 0.0
        if osm.tokens and cbr.tokens:
            intersection = len(osm.tokens & cbr.tokens)
            overlap = intersection / max(len(osm.tokens), len(cbr.tokens))
            if overlap >= MATCH_NAME_MIN_OVERLAP:
                overlap_score = min(0.95, overlap)
        if not containment and not overlap_score and osm.compact[:2] != cbr.compact[:2]:
            return 0.0
        return max(containment, ratio, overlap_score)


# ---------------------------------------------------------------------------
# Пространственное связывание вакансий с инфраструктурой
# ---------------------------------------------------------------------------
#: Соответствие ключей payload типам объектов (формат ВКР).
_INFRA_TYPE_BY_KEY: dict[str, str] = {
    "banks": "bank",
    "atms": "atm",
    "industries": "industry",
    "beauty": "beauty",
    "retail": "retail",
}

#: Служебные слова, не значимые при сравнении названий вакансий и объектов.
_NAME_LEGAL_FORMS: frozenset[str] = frozenset(
    {
        "банк", "банкомат", "магазин", "салон", "студия", "красоты", "услуги",
        "супермаркет", "завод", "производство", "предприятие", "компания",
        "государственное", "бюджетное", "учреждение", "автономное", "области",
        "уральский", "уральская", "городской", "городская", "городские",
        "свердловский", "свердловская", "районный", "районная", "центральная", "центральный",
        "ооо",
        "оао",
        "зао",
        "ао",
        "пао",
        "ип",
        "кб",
        "нко",
        "ано",
        "нао",
        "фгуп",
        "гуп",
        "муп",
        "банк",
        "банкомат",
        "магазин",
        "гипермаркет",
        "супермаркет",
        "тц",
        "трц",
        "торговый",
        "центр",
        "сеть",
        "филиал",
        "отделение",
        "офис",
        "оф",
        "г",
        "город",
        "ул",
        "улица",
        "пр",
        "проспект",
        "д",
        "дом",
    }
)
_NAME_TOKEN_PATTERN = re.compile(r"[^0-9a-zа-я]+")


def _tokenize_name(value: Any) -> frozenset[str]:
    """Разбить название на значимые токены для сравнения."""
    text = normalize_text(value)
    if not text:
        return frozenset()
    text = _NAME_TOKEN_PATTERN.sub(" ", text)
    tokens = [
        token
        for token in text.split()
        if len(token) >= 2 and token not in _NAME_LEGAL_FORMS
    ]
    return frozenset(tokens)


def _tokens_match(left: frozenset[str], right: frozenset[str]) -> bool:
    """Совпадают ли названия: доля общих токенов или взаимное вхождение.

    Для однословных названий допускается вхождение («Уралмаш» ↔
    «Уралмашзавод»), для многословных — доля общих значимых токенов не ниже
    :data:`config.MATCH_NAME_MIN_OVERLAP`.
    """
    if not left or not right:
        return False
    intersection = left & right
    if intersection:
        denominator = min(len(left), len(right))
        if denominator and len(intersection) / denominator >= MATCH_NAME_MIN_OVERLAP:
            return True
    if len(left) == 1 and len(right) == 1:
        left_token = next(iter(left))
        right_token = next(iter(right))
        if (
            len(left_token) >= 5
            and len(right_token) >= 5
            and min(len(left_token), len(right_token)) / max(len(left_token), len(right_token)) >= 0.75
            and (left_token in right_token or right_token in left_token)
        ):
            return True
    return False


class MatchingAnalyzer(BaseAnalyzer):
    """Пространственные кандидаты и вероятные связи с работодателем.

    В ``candidates`` сохраняются все близкие объекты. В результат попадают
    только совпадения работодателя с объектом при детализированном адресе.
    Лимит объектов применяется ко всей вакансии. Связи остаются эвристикой.
    """

    #: Сколько вакансий обрабатывать за один векторизованный блок.
    _CHUNK_SIZE: int = 512

    def __init__(
        self,
        region: RegionConfig | None = None,
        max_distance: Mapping[str, float] | None = None,
        name_bonus: float = MATCH_NAME_BONUS,
        max_objects_per_vacancy: int = MATCH_MAX_VACANCY_OBJECTS,
    ) -> None:
        self.region = region if region is not None else _default_region()
        self.max_distance: dict[str, float] = dict(MATCH_MAX_DISTANCE_KM)
        if max_distance:
            self.max_distance.update(
                {str(key): float(value) for key, value in max_distance.items()}
            )
        self.name_bonus = float(name_bonus)
        self.max_objects_per_vacancy = max(1, int(max_objects_per_vacancy))
        #: Диагностика последнего запуска (для логов и отчёта).
        self.last_stats: dict[str, int] = {}
        self.candidates = MatchedVacancySchema.empty()

    # -- публичный API ------------------------------------------------------
    def analyze(self, payload: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        """Связать вакансии с объектами и вернуть таблицу ``MatchedVacancySchema``.

        ``payload`` — либо ``{"vacancies", "banks", "industries", "beauty",
        "retail"}`` (формат ВКР), либо ``{"vacancies", "infrastructure"}``
        (единая таблица с колонкой ``object_type``). Пустой вход → пустая
        таблица схемы.
        """
        self.candidates = MatchedVacancySchema.empty()
        if not isinstance(payload, Mapping):
            LOGGER.error(
                "MatchingAnalyzer ожидает отображение с данными, получено %s",
                type(payload).__name__,
            )
            return MatchedVacancySchema.empty()

        vacancies, dropped = self._prepare_vacancies(payload.get("vacancies"))
        infrastructure = self._collect_infrastructure(payload)
        self.last_stats = {
            "vacancies_input": len(vacancies) + dropped,
            "vacancies_without_coordinates": dropped,
            "vacancies_with_coordinates": len(vacancies),
            "objects_total": len(infrastructure),
            "matched_links": 0,
            "matched_vacancies": 0,
        }
        if vacancies.empty or infrastructure.empty:
            LOGGER.info(
                "MatchingAnalyzer: связывать нечего (вакансий с координатами — "
                "%d, объектов — %d)",
                len(vacancies),
                len(infrastructure),
            )
            return MatchedVacancySchema.empty()

        records = self._match_all(vacancies, infrastructure)
        if not records:
            LOGGER.info("MatchingAnalyzer: ни одна вакансия не попала в радиус объектов")
            return MatchedVacancySchema.empty()
        frame = pd.DataFrame(records)
        frame["distance_km"] = pd.to_numeric(
            frame["distance_km"], errors="coerce"
        ).astype("float64")
        frame = MatchedVacancySchema.validate(frame)
        frame = frame.sort_values(
            ["vacancy_id", "employer_name_match", "address_match", "distance_km", "object_id"],
            ascending=[True, False, False, True, True], kind="stable",
        )
        self.candidates = frame.reset_index(drop=True)
        supported = frame[frame["employer_name_match"] & frame["detailed_address"]]
        result = supported.groupby("vacancy_id", sort=False).head(self.max_objects_per_vacancy).reset_index(drop=True)
        self.last_stats["candidate_links"] = len(frame)
        self.last_stats["candidate_vacancies"] = int(frame.vacancy_id.nunique())
        self.last_stats["matched_links"] = int(len(result))
        self.last_stats["matched_vacancies"] = int(
            result["vacancy_id"].nunique(dropna=True)
        )
        LOGGER.info(
            "MatchingAnalyzer: связок — %d, уникальных вакансий — %d из %d объектов — %d",
            self.last_stats["matched_links"],
            self.last_stats["matched_vacancies"],
            self.last_stats["vacancies_with_coordinates"],
            self.last_stats["objects_total"],
        )
        return result

    # -- подготовка данных --------------------------------------------------
    def _prepare_vacancies(self, vacancies: Any) -> tuple[pd.DataFrame, int]:
        """Нормализовать вакансии и отбросить записи без координат."""
        if vacancies is None:
            return self._empty_vacancies(), 0
        if not isinstance(vacancies, pd.DataFrame):
            try:
                vacancies = pd.DataFrame(vacancies)
            except (TypeError, ValueError):
                return self._empty_vacancies(), 0
        frame = vacancies.copy()
        if frame.empty:
            return self._empty_vacancies(), 0

        for column in ("id", "job_name", "employer_name", "city", "category"):
            if column not in frame.columns:
                frame[column] = None
        for column in ("lat", "lon"):
            if column not in frame.columns:
                frame[column] = np.nan
        frame["lat"] = pd.to_numeric(frame["lat"], errors="coerce")
        frame["lon"] = pd.to_numeric(frame["lon"], errors="coerce")
        frame["salary_calc"] = _salary_series(frame)

        valid = (
            frame["lat"].notna()
            & frame["lon"].notna()
            & frame["lat"].between(-90.0, 90.0)
            & frame["lon"].between(-180.0, 180.0)
        )
        south, west, north, east = self.region.bbox
        valid &= frame["lat"].between(south, north) & frame["lon"].between(west, east)
        dropped = int((~valid).sum())
        if dropped:
            LOGGER.warning(
                "MatchingAnalyzer: пропущено %d вакансий без корректных координат",
                dropped,
            )
        frame = frame.loc[valid].copy()
        missing_ids = frame["id"].isna()
        if bool(missing_ids.any()):
            frame.loc[missing_ids, "id"] = [
                f"auto-{position}" for position in range(int(missing_ids.sum()))
            ]
            LOGGER.warning(
                "MatchingAnalyzer: у %d вакансий отсутствовал id — присвоены "
                "технические идентификаторы",
                int(missing_ids.sum()),
            )
        return frame.reset_index(drop=True), dropped

    @staticmethod
    def _empty_vacancies() -> pd.DataFrame:
        """Пустая заготовка таблицы вакансий с нужными колонками."""
        return _empty_frame(
            {
                "id": "object",
                "job_name": "object",
                "employer_name": "object",
                "salary_min": "float64",
                "salary_max": "float64",
                "salary_calc": "float64",
                "city": "object",
                "category": "object",
                "lat": "float64",
                "lon": "float64",
            }
        )

    def _collect_infrastructure(self, payload: Mapping[str, Any]) -> pd.DataFrame:
        """Собрать единую таблицу объектов из payload.

        Приоритет отдан формату ВКР (отдельные таблицы по типам); единая
        таблица ``infrastructure`` используется, если потиповых таблиц нет.
        """
        frames: list[pd.DataFrame] = []
        for key, default_type in _INFRA_TYPE_BY_KEY.items():
            candidate = payload.get(key)
            if not isinstance(candidate, pd.DataFrame) or candidate.empty:
                continue
            prepared = self._prepare_infrastructure(candidate, default_type)
            if not prepared.empty:
                frames.append(prepared)
        if not frames:
            infrastructure = payload.get("infrastructure")
            if isinstance(infrastructure, pd.DataFrame) and not infrastructure.empty:
                prepared = self._prepare_infrastructure(infrastructure)
                if not prepared.empty:
                    frames.append(prepared)
        if not frames:
            return self._empty_infrastructure()
        result = pd.concat(frames, ignore_index=True)
        LOGGER.debug(
            "MatchingAnalyzer: объектов инфраструктуры — %d (%s)",
            len(result),
            ", ".join(f"{key}={value}" for key, value in result["object_type"].value_counts().items()),
        )
        return result

    @staticmethod
    def _empty_infrastructure() -> pd.DataFrame:
        """Пустая таблица объектов в стандартных колонках."""
        return _empty_frame(
            {
                "name": "object",
                "address": "object",
                "object_type": "object",
                "lat": "float64",
                "lon": "float64",
            }
        )

    @classmethod
    def _prepare_infrastructure(
        cls, frame: pd.DataFrame, default_type: str | None = None
    ) -> pd.DataFrame:
        """Привести таблицу объектов к стандартным колонкам и отфильтровать мусор."""
        result = frame.copy()
        if "name" not in result.columns:
            if "object_name" in result.columns:
                result["name"] = result["object_name"]
            else:
                LOGGER.warning(
                    "MatchingAnalyzer: в таблице инфраструктуры нет колонки name — "
                    "она будет пропущена"
                )
                return cls._empty_infrastructure()
        if "object_type" in result.columns:
            types = result["object_type"]
            if default_type is not None:
                types = types.fillna(default_type)
            result["object_type"] = types
        else:
            result["object_type"] = default_type or "bank"
        result["object_type"] = (
            result["object_type"].map(_clean_text_value).fillna("bank").astype(str).str.lower().str.strip()
        )
        if "address" not in result.columns:
            result["address"] = None

        result["lat"] = pd.to_numeric(result.get("lat"), errors="coerce") if "lat" in result.columns else np.nan
        result["lon"] = pd.to_numeric(result.get("lon"), errors="coerce") if "lon" in result.columns else np.nan
        valid = (
            result["lat"].notna()
            & result["lon"].notna()
            & result["lat"].between(-90.0, 90.0)
            & result["lon"].between(-180.0, 180.0)
        )
        dropped = int((~valid).sum())
        if dropped:
            LOGGER.warning(
                "MatchingAnalyzer: пропущено %d объектов инфраструктуры без "
                "корректных координат",
                dropped,
            )
        allowed = result["object_type"].isin(OBJECT_TYPES)
        if not bool(allowed.all()):
            unknown = result.loc[~allowed, "object_type"].nunique()
            LOGGER.warning(
                "MatchingAnalyzer: отброшены объекты %d неизвестных типов "
                "(допустимы: %s)",
                int(unknown),
                ", ".join(OBJECT_TYPES),
            )
        result = result.loc[valid & allowed].copy()
        result["name"] = result["name"].map(
            lambda value: _clean_text_value(value) or "Не указано"
        )
        result = with_object_ids(result)
        return result.reset_index(drop=True)

    # -- связывание ---------------------------------------------------------
    def _match_all(
        self, vacancies: pd.DataFrame, infrastructure: pd.DataFrame
    ) -> list[dict[str, Any]]:
        """Векторизованно связать все вакансии со всеми типами объектов."""
        vac_lat = vacancies["lat"].to_numpy(dtype=float)
        vac_lon = vacancies["lon"].to_numpy(dtype=float)
        vac_ids = vacancies["id"].tolist()
        vac_jobs = vacancies["job_name"].tolist()
        vac_employers = vacancies["employer_name"].tolist()
        vac_salaries = vacancies["salary_calc"].to_numpy(dtype=float)
        vac_cities = vacancies["city"].tolist()
        vac_categories = vacancies["category"].tolist()
        employer_tokens = [_tokenize_name(value) for value in vac_employers]
        addresses = vacancies.get("address", pd.Series(None, index=vacancies.index, dtype=object)).tolist()

        records: list[dict[str, Any]] = []
        for object_type, objects in infrastructure.groupby("object_type", sort=False):
            type_name = str(object_type)
            threshold = float(
                self.max_distance.get(type_name, MATCH_DISTANCE_KM)
            )
            obj_lat = objects["lat"].to_numpy(dtype=float)
            obj_lon = objects["lon"].to_numpy(dtype=float)
            obj_names = objects["name"].tolist()
            obj_ids = objects["object_id"].tolist()
            obj_addresses = objects["address"].tolist()
            obj_cities = objects.get("city", pd.Series(None, index=objects.index, dtype=object)).tolist()
            obj_tokens = [_tokenize_name(value) for value in obj_names]

            for start in range(0, len(vacancies), self._CHUNK_SIZE):
                stop = min(start + self._CHUNK_SIZE, len(vacancies))
                matrix = _haversine_matrix(
                    vac_lat[start:stop], vac_lon[start:stop], obj_lat, obj_lon
                )
                for offset in range(stop - start):
                    global_index = start + offset
                    distances = matrix[offset]
                    candidate_positions = np.flatnonzero(distances <= threshold)
                    if candidate_positions.size == 0:
                        continue
                    employer_tokens_current = employer_tokens[global_index]
                    for position in candidate_positions:
                        object_position = int(position)
                        distance = float(distances[object_position])
                        name_matched = _tokens_match(
                            employer_tokens_current, obj_tokens[object_position]
                        )
                        if re.search(r"\b(?:node|way|relation)/\d+", str(obj_names[object_position])):
                            name_matched = False
                        detailed = address_has_number(addresses[global_index])
                        same_address = detailed and normalize_address(addresses[global_index]) == normalize_address(obj_addresses[object_position])
                        records.append(
                            {
                                "vacancy_id": vac_ids[global_index],
                                "vacancy_job": _clean_text_value(
                                    vac_jobs[global_index]
                                ),
                                "vacancy_employer": _clean_text_value(
                                    vac_employers[global_index]
                                ),
                                "vacancy_salary": vac_salaries[global_index],
                                "vacancy_city": _clean_text_value(
                                    vac_cities[global_index]
                                ),
                                "vacancy_category": _clean_text_value(
                                    vac_categories[global_index]
                                ),
                                "object_name": _clean_text_value(
                                    obj_names[object_position]
                                )
                                or "Не указано",
                                "object_type": type_name,
                                "object_lat": float(obj_lat[object_position]),
                                "object_lon": float(obj_lon[object_position]),
                                "distance_km": round(distance, 6),
                                "object_id": obj_ids[object_position],
                                "object_address": obj_addresses[object_position],
                                "object_city": obj_cities[object_position],
                                "employer_name_match": name_matched,
                                "detailed_address": detailed,
                                "address_match": same_address,
                                "match_basis": "employer_and_address" if name_matched and same_address else "employer_and_proximity" if name_matched and detailed else "employer_and_locality" if name_matched else "proximity_only",
                                "match_confidence": "high" if name_matched and same_address else "medium" if name_matched and detailed else "low",
                                "requires_review": True,
                            }
                        )
        return records


# ---------------------------------------------------------------------------
# Статистика рынка труда
# ---------------------------------------------------------------------------
class StatisticsAnalyzer(BaseAnalyzer):
    """Агрегированные показатели рынка труда региона.

    :meth:`analyze` принимает ``{"vacancies": df, "matched": df | None,
    "infrastructure": df | None}`` и возвращает словарь с ``summary``,
    статистическими таблицами и таблицей объектов. Результат устойчив к пустым
    данным: все таблицы сохраняют контрактные колонки, ``summary`` заполняется
    нулями/``NaN``.
    """

    def __init__(self, region: RegionConfig | None = None) -> None:
        self.region = region if region is not None else _default_region()

    # -- публичный API ------------------------------------------------------
    def analyze(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Посчитать все агрегаты и вернуть словарь с фиксированными ключами."""
        if not isinstance(payload, Mapping):
            LOGGER.error(
                "StatisticsAnalyzer ожидает отображение с данными, получено %s",
                type(payload).__name__,
            )
            payload = {}
        vacancies = self._prepare_vacancies(payload.get("vacancies"))
        matched = self._prepare_matched(payload.get("matched"))
        infrastructure = self._prepare_infrastructure(payload.get("infrastructure"))

        total_vacancies = int(len(vacancies))
        salaries = (
            vacancies["salary_calc"]
            if "salary_calc" in vacancies.columns
            else pd.Series(dtype="float64")
        )
        salary_stats = self._salary_stats(salaries)

        by_category = self._group_aggregate(
            vacancies, "category", total=total_vacancies, with_median=True
        )
        by_category = by_category[
            ["category", "count", "share_pct", "avg_salary", "median_salary"]
        ]
        top_professions = self._group_aggregate(vacancies, "job_name", limit=15)
        top_professions = top_professions[["job_name", "count", "avg_salary"]]
        top_employers = self._group_aggregate(
            vacancies, "employer_name", limit=15, output_column="employer_name"
        )
        top_employers = top_employers[["employer_name", "count", "avg_salary"]]
        by_city = self._group_aggregate(vacancies, "city", total=total_vacancies)
        by_city = by_city[["city", "count", "avg_salary", "share_pct"]]
        by_experience = self._experience_aggregate(vacancies)
        by_education = self._group_aggregate(vacancies, "education")

        infrastructure_counts = self._infrastructure_counts(infrastructure)
        objects = self._build_objects(infrastructure, matched)
        object_professions = self._object_professions(matched)
        matched_by_type = self._matched_by_type(matched)

        matched_vacancy_count = (
            int(matched["vacancy_id"].nunique(dropna=True)) if not matched.empty else 0
        )
        total_matched = int(len(matched))
        avg_matched_salary = float("nan")
        if total_matched:
            matched_salaries = pd.to_numeric(
                matched.drop_duplicates("vacancy_id")["vacancy_salary"], errors="coerce"
            ).dropna()
            if len(matched_salaries):
                avg_matched_salary = round(float(matched_salaries.mean()), 2)
        coverage_pct = (
            round(matched_vacancy_count / total_vacancies * 100.0, 2)
            if total_vacancies
            else 0.0
        )
        iqr = float("nan")
        if salary_stats["count"]:
            iqr = round(salary_stats["p75"] - salary_stats["p25"], 2)

        summary: dict[str, Any] = {
            "total_vacancies": total_vacancies,
            "unique_professions": int(
                vacancies["job_name"].nunique(dropna=True)
            )
            if total_vacancies
            else 0,
            "unique_employers": int(
                vacancies["employer_name"].nunique(dropna=True)
            )
            if total_vacancies
            else 0,
            "avg_salary_total": salary_stats["mean"],
            "median_salary_total": salary_stats["median"],
            "total_infrastructure": int(len(infrastructure)),
            "total_matched": total_matched,
            "avg_matched_salary": avg_matched_salary,
            "coverage_pct": coverage_pct,
            "salary_median_iqr": iqr,
            "salary_p25": salary_stats["p25"],
            "salary_p75": salary_stats["p75"],
            "salary_count": salary_stats["count"],
            "salary_missing": salary_stats["missing"],
            "matched_vacancy_count": matched_vacancy_count,
        }
        # Первые пять ключей обязаны проходить StatisticsSchema.validate_summary.
        StatisticsSchema.validate_summary(summary)

        return {
            "summary": summary,
            "by_category": by_category,
            "top_professions": top_professions,
            "top_employers": top_employers,
            "by_city": by_city,
            "by_experience": by_experience,
            "by_education": by_education,
            "salary_stats": salary_stats,
            "infrastructure_counts": infrastructure_counts,
            "objects": objects,
            "object_professions": object_professions,
            "matched_by_type": matched_by_type,
        }

    # -- подготовка данных --------------------------------------------------
    @staticmethod
    def _prepare_vacancies(vacancies: Any) -> pd.DataFrame:
        """Нормализовать вакансии: текстовые поля, опыт, средняя зарплата."""
        if vacancies is None:
            vacancies = pd.DataFrame()
        elif not isinstance(vacancies, pd.DataFrame):
            try:
                vacancies = pd.DataFrame(vacancies)
            except (TypeError, ValueError):
                vacancies = pd.DataFrame()
        frame = vacancies.copy()
        for column, default in _TEXT_DEFAULTS.items():
            if column in frame.columns:
                frame[column] = frame[column].map(
                    lambda value, fallback=default: _clean_text_value(value)
                    or fallback
                )
            else:
                frame[column] = default
        if "experience" in frame.columns:
            frame["experience"] = pd.to_numeric(
                frame["experience"], errors="coerce"
            )
        else:
            frame["experience"] = np.nan
        frame["experience_label"] = frame["experience"].map(_experience_label)
        frame["salary_calc"] = _salary_series(frame)
        return frame

    @staticmethod
    def _prepare_matched(matched: Any) -> pd.DataFrame:
        """Нормализовать таблицу связок; пустой вход → пустая схема."""
        if matched is None:
            return MatchedVacancySchema.empty()
        if not isinstance(matched, pd.DataFrame):
            try:
                matched = pd.DataFrame(matched)
            except (TypeError, ValueError):
                return MatchedVacancySchema.empty()
        if matched.empty:
            return MatchedVacancySchema.empty()
        result = matched.copy()
        for spec in MatchedVacancySchema.fields:
            if spec.name not in result.columns:
                result[spec.name] = np.nan
        result["vacancy_salary"] = pd.to_numeric(
            result["vacancy_salary"], errors="coerce"
        )
        for column in ("object_lat", "object_lon"):
            result[column] = pd.to_numeric(result[column], errors="coerce")
        for column, default in (
            ("vacancy_id", None),
            ("vacancy_job", "Не указано"),
            ("vacancy_employer", "Не указано"),
            ("vacancy_city", "Не указан город"),
            ("vacancy_category", "Не указано"),
            ("object_name", "Не указано"),
        ):
            if default is None:
                continue
            result[column] = result[column].map(
                lambda value, fallback=default: _clean_text_value(value)
                or fallback
            )
        result["object_type"] = (
            result["object_type"]
            .map(lambda value: _clean_text_value(value) or "bank")
            .astype(str)
            .str.lower()
            .str.strip()
        )
        return with_object_ids(result, matched=True).reset_index(drop=True)

    def _prepare_infrastructure(self, infrastructure: Any) -> pd.DataFrame:
        """Нормализовать инфраструктуру; город извлекается из адреса при нужде."""
        if infrastructure is None:
            return pd.DataFrame()
        if not isinstance(infrastructure, pd.DataFrame):
            try:
                infrastructure = pd.DataFrame(infrastructure)
            except (TypeError, ValueError):
                return pd.DataFrame()
        if infrastructure.empty:
            return pd.DataFrame()
        frame = infrastructure.copy()
        name_column = next(
            (column for column in ("name", "object_name") if column in frame.columns),
            None,
        )
        if name_column is None:
            LOGGER.warning(
                "StatisticsAnalyzer: в инфраструктуре нет колонки name — "
                "таблица объектов будет пустой"
            )
            return pd.DataFrame()

        result = pd.DataFrame(index=frame.index)
        result["object_name"] = frame[name_column].map(
            lambda value: _clean_text_value(value) or "Не указано"
        )
        if "object_id" in frame:
            result["object_id"] = frame["object_id"]
        elif "osm_id" in frame:
            result["object_id"] = frame["osm_id"]
        result["object_type"] = (
            frame["object_type"].map(lambda value: _clean_text_value(value) or "unknown")
            if "object_type" in frame.columns
            else "unknown"
        )
        result["object_type"] = (
            result["object_type"].astype(str).str.lower().str.strip()
        )
        result["lat"] = (
            pd.to_numeric(frame["lat"], errors="coerce")
            if "lat" in frame.columns
            else np.nan
        )
        result["lon"] = (
            pd.to_numeric(frame["lon"], errors="coerce")
            if "lon" in frame.columns
            else np.nan
        )
        address = (
            frame["address"].map(_clean_text_value)
            if "address" in frame.columns
            else pd.Series(None, index=frame.index, dtype="object")
        )
        result["address"] = address
        if "city" in frame.columns:
            result["city"] = frame["city"].map(_clean_text_value)
            missing_city = result["city"].isna()
            if bool(missing_city.any()):
                result.loc[missing_city, "city"] = address[missing_city].map(
                    lambda value: extract_city_from_address(value, self.region)
                )
        else:
            result["city"] = address.map(
                lambda value: extract_city_from_address(value, self.region)
            )
        return with_object_ids(result).reset_index(drop=True)

    # -- агрегаты -----------------------------------------------------------
    def _group_aggregate(
        self,
        frame: pd.DataFrame,
        group_column: str,
        *,
        total: int | None = None,
        with_median: bool = False,
        limit: int | None = None,
        output_column: str | None = None,
    ) -> pd.DataFrame:
        """Сгруппировать вакансии по колонке и посчитать count/avg/median/share."""
        output = output_column or group_column
        columns: dict[str, str] = {output: "object", "count": "int64", "avg_salary": "float64"}
        if with_median:
            columns["median_salary"] = "float64"
        if total is not None:
            columns["share_pct"] = "float64"
        if frame.empty or group_column not in frame.columns:
            return _empty_frame(columns)
        grouped = frame.groupby(group_column, dropna=False, observed=True)
        result = grouped.agg(count=(group_column, "size"), avg_salary=("salary_calc", "mean"))
        if with_median:
            result = result.join(
                grouped["salary_calc"].median().rename("median_salary")
            )
        result = result.reset_index()
        if output != group_column:
            result = result.rename(columns={group_column: output})
        result["avg_salary"] = pd.to_numeric(
            result["avg_salary"], errors="coerce"
        ).round(2)
        if with_median:
            result["median_salary"] = pd.to_numeric(
                result["median_salary"], errors="coerce"
            ).round(2)
        if total is not None:
            denominator = total if total else len(frame)
            result["share_pct"] = (
                (result["count"] / denominator * 100.0).round(2)
                if denominator
                else 0.0
            )
        result["count"] = result["count"].astype("int64")
        result = result.sort_values(
            ["count", output], ascending=[False, True], kind="stable"
        ).reset_index(drop=True)
        if limit:
            result = result.head(limit).reset_index(drop=True)
        return result

    def _experience_aggregate(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Распределение по опыту работы с фиксированным порядком меток."""
        columns: dict[str, str] = {
            "experience_label": "object",
            "count": "int64",
            "avg_salary": "float64",
        }
        if frame.empty:
            return _empty_frame(columns)
        grouped = frame.groupby(
            "experience_label", dropna=False, observed=True
        ).agg(count=("experience_label", "size"), avg_salary=("salary_calc", "mean"))
        result = grouped.reset_index()
        result["avg_salary"] = pd.to_numeric(
            result["avg_salary"], errors="coerce"
        ).round(2)
        result["count"] = result["count"].astype("int64")
        order = {label: index for index, label in enumerate(_EXPERIENCE_ORDER)}
        result["__order"] = result["experience_label"].map(order).fillna(
            len(_EXPERIENCE_ORDER)
        )
        result = result.sort_values("__order", kind="stable").drop(
            columns="__order"
        )
        return result.reset_index(drop=True)

    def _salary_stats(self, salaries: pd.Series) -> dict[str, Any]:
        """Описательные статистики зарплат (``NaN`` при отсутствии данных)."""
        total = int(len(salaries))
        cleaned = pd.to_numeric(salaries, errors="coerce").dropna()
        count = int(len(cleaned))
        stats: dict[str, Any] = {
            "count": count,
            "mean": float("nan"),
            "median": float("nan"),
            "p25": float("nan"),
            "p75": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "missing": total - count,
        }
        if count:
            stats["mean"] = round(float(cleaned.mean()), 2)
            stats["median"] = round(float(cleaned.median()), 2)
            stats["p25"] = round(float(cleaned.quantile(0.25)), 2)
            stats["p75"] = round(float(cleaned.quantile(0.75)), 2)
            stats["min"] = round(float(cleaned.min()), 2)
            stats["max"] = round(float(cleaned.max()), 2)
        return stats

    def _infrastructure_counts(self, infrastructure: pd.DataFrame) -> pd.DataFrame:
        """Количество объектов по типам в порядке ``bank, atm, industry, ...``."""
        columns: dict[str, str] = {"object_type": "object", "count": "int64"}
        if infrastructure is None or infrastructure.empty:
            return _empty_frame(columns)
        counts = infrastructure["object_type"].value_counts()
        ordered = [kind for kind in _OBJECT_TYPE_ORDER if kind in counts.index]
        result = pd.DataFrame(
            {
                "object_type": ordered,
                "count": [int(counts[kind]) for kind in ordered],
            }
        )
        result["count"] = result["count"].astype("int64")
        return result

    # -- объекты инфраструктуры --------------------------------------------
    @staticmethod
    def _with_object_keys(frame: pd.DataFrame) -> pd.DataFrame:
        """Добавить округлённые ключи координат (устойчивость к float-дрейфу)."""
        result = with_object_ids(frame, matched=True)
        result["__lat_key"] = pd.to_numeric(
            result["object_lat"], errors="coerce"
        ).round(5)
        result["__lon_key"] = pd.to_numeric(
            result["object_lon"], errors="coerce"
        ).round(5)
        return result

    def _object_aggregates(self, matched: pd.DataFrame) -> pd.DataFrame:
        """Агрегаты по объектам: число вакансий, зарплаты, топ-3 профессии."""
        columns: dict[str, str] = {
            "object_id": "object",
            "object_name": "object",
            "object_type": "object",
            "__lat_key": "float64",
            "__lon_key": "float64",
            "vacancy_count": "int64",
            "avg_salary": "float64",
            "median_salary": "float64",
            "professions": "object",
        }
        if matched.empty:
            return _empty_frame(columns)
        keys = list(_OBJECT_KEY_COLUMNS)
        prepared = self._with_object_keys(matched)
        grouped = prepared.groupby(keys, dropna=False, observed=True).agg(
            vacancy_count=("vacancy_id", "nunique"),
            avg_salary=("vacancy_salary", "mean"),
            median_salary=("vacancy_salary", "median"),
        )
        result = grouped.reset_index()
        profession_counts = (
            prepared.groupby(keys + ["vacancy_job"], dropna=False, observed=True)
            .size()
            .rename("profession_count")
            .reset_index()
        )
        profession_counts = profession_counts.sort_values(
            keys + ["profession_count", "vacancy_job"],
            ascending=[True] * len(keys) + [False, True],
            kind="stable",
        )
        top_professions = profession_counts.groupby(
            keys, dropna=False, observed=True
        ).head(3)
        professions = (
            top_professions.groupby(keys, dropna=False, observed=True)
            .agg(
                professions=(
                    "vacancy_job",
                    lambda values: ", ".join(
                        _clean_text_value(value) or "Не указано" for value in values
                    ),
                )
            )
            .reset_index()
        )
        result = result.merge(professions, on=keys, how="left")
        result["vacancy_count"] = (
            pd.to_numeric(result["vacancy_count"], errors="coerce")
            .fillna(0)
            .astype("int64")
        )
        result["avg_salary"] = pd.to_numeric(
            result["avg_salary"], errors="coerce"
        ).round(2)
        result["median_salary"] = pd.to_numeric(
            result["median_salary"], errors="coerce"
        ).round(2)
        result["professions"] = result["professions"].fillna("").astype("object")
        return result

    def _build_objects(
        self, infrastructure: pd.DataFrame, matched: pd.DataFrame
    ) -> pd.DataFrame:
        """Таблица объектов: все объекты инфраструктуры либо только связанные."""
        keys = list(_OBJECT_KEY_COLUMNS)
        aggregates = self._object_aggregates(matched)
        if infrastructure is not None and not infrastructure.empty:
            objects = infrastructure.copy()
            objects["__lat_key"] = pd.to_numeric(
                objects["lat"], errors="coerce"
            ).round(5)
            objects["__lon_key"] = pd.to_numeric(
                objects["lon"], errors="coerce"
            ).round(5)
            objects = objects.drop_duplicates(
                subset=keys,
                keep="first",
            )
            result = objects.merge(aggregates, on=keys, how="left")
        else:
            if matched.empty:
                return _empty_frame(_OBJECTS_COLUMNS)
            prepared = self._with_object_keys(matched)
            base = (
                prepared.groupby(keys, dropna=False, observed=True)
                .agg(city=("vacancy_city", "first"), lat=("object_lat", "first"), lon=("object_lon", "first"))
                .reset_index()
            )
            result = base.merge(aggregates, on=keys, how="left")

        result["vacancy_count"] = (
            pd.to_numeric(result["vacancy_count"], errors="coerce")
            .fillna(0)
            .astype("int64")
        )
        result["avg_salary"] = pd.to_numeric(
            result["avg_salary"], errors="coerce"
        ).round(2)
        result["median_salary"] = pd.to_numeric(
            result["median_salary"], errors="coerce"
        ).round(2)
        result["professions"] = result["professions"].fillna("").astype("object")
        result = result[
            [
                "object_name",
                "object_type",
                "city",
                "lat",
                "lon",
                "vacancy_count",
                "avg_salary",
                "median_salary",
                "professions",
                "object_id",
            ]
        ]
        type_order = {kind: index for index, kind in enumerate(_OBJECT_TYPE_ORDER)}
        result["__type_order"] = (
            result["object_type"].map(type_order).fillna(len(_OBJECT_TYPE_ORDER))
        )
        result = (
            result.sort_values(
                ["vacancy_count", "__type_order", "object_name"],
                ascending=[False, True, True],
                kind="stable",
            )
            .drop(columns="__type_order")
            .reset_index(drop=True)
        )
        return result

    def _object_professions(self, matched: pd.DataFrame) -> pd.DataFrame:
        """Распределение профессий по типам объектов."""
        columns: dict[str, str] = {
            "object_type": "object",
            "category": "object",
            "count": "int64",
            "avg_salary": "float64",
        }
        if matched.empty:
            return _empty_frame(columns)
        grouped = (
            matched.groupby(
                ["object_type", "vacancy_category"], dropna=False, observed=True
            )
            .agg(
                count=("vacancy_id", "size"),
                avg_salary=("vacancy_salary", "mean"),
            )
            .reset_index()
            .rename(columns={"vacancy_category": "category"})
        )
        grouped["count"] = grouped["count"].astype("int64")
        grouped["avg_salary"] = pd.to_numeric(
            grouped["avg_salary"], errors="coerce"
        ).round(2)
        type_order = {kind: index for index, kind in enumerate(_OBJECT_TYPE_ORDER)}
        grouped["__type_order"] = (
            grouped["object_type"].map(type_order).fillna(len(_OBJECT_TYPE_ORDER))
        )
        grouped = (
            grouped.sort_values(
                ["__type_order", "count"], ascending=[True, False], kind="stable"
            )
            .drop(columns="__type_order")
            .reset_index(drop=True)
        )
        return grouped[["object_type", "category", "count", "avg_salary"]]

    def _matched_by_type(self, matched: pd.DataFrame) -> pd.DataFrame:
        """Количество связок и средняя зарплата по типам объектов."""
        columns: dict[str, str] = {
            "object_type": "object",
            "count": "int64",
            "avg_salary": "float64",
        }
        if matched.empty:
            return _empty_frame(columns)
        grouped = (
            matched.groupby("object_type", dropna=False, observed=True)
            .agg(count=("vacancy_id", "size"), avg_salary=("vacancy_salary", "mean"))
            .reset_index()
        )
        grouped["count"] = grouped["count"].astype("int64")
        grouped["avg_salary"] = pd.to_numeric(
            grouped["avg_salary"], errors="coerce"
        ).round(2)
        type_order = {kind: index for index, kind in enumerate(_OBJECT_TYPE_ORDER)}
        grouped["__type_order"] = (
            grouped["object_type"].map(type_order).fillna(len(_OBJECT_TYPE_ORDER))
        )
        grouped = (
            grouped.sort_values("__type_order", kind="stable")
            .drop(columns="__type_order")
            .reset_index(drop=True)
        )
        return grouped[["object_type", "count", "avg_salary"]]
