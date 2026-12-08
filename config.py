"""Центральная конфигурация ETL-пайплайна «Экономическая активность региона».

Модуль содержит только параметры, пути и региональные профили — никакой
исполняемой логики, кроме создания рабочих директорий и настройки логирования.
Все остальные слои (Extract / Analyze / Visualize) импортируют настройки
отсюда, поэтому:

* добавление нового региона сводится к расширению словаря :data:`REGIONS`
  (принцип Open/Closed из SOLID);
* никакие секреты не хранятся в коде — только переменные окружения;
* параметры тайм-аутов, лимитов и порогов собраны в одном месте и могут быть
  переопределены через переменные окружения для воспроизводимых прогонов.

Регион по умолчанию — Свердловская область (профиль ``sverdlovsk``).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Mapping

__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "RAW_DIR",
    "PROCESSED_DIR",
    "CACHE_DIR",
    "OUTPUT_DIR",
    "MAPS_DIR",
    "CHARTS_DIR",
    "REPORTS_DIR",
    "LOGS_DIR",
    "RegionConfig",
    "REGIONS",
    "DEFAULT_REGION",
    "SVERDLOVSK",
    "BELGOROD",
    "OSM_CATEGORY_TAGS",
    "OSM_CATEGORY_TITLES",
    "OVERPASS_ENDPOINTS",
    "TRUDVSEM_BASE_URL",
    "HH_BASE_URL",
    "CBR_BIC_URL",
    "MATCH_DISTANCE_KM",
    "setup_logging",
]

# ---------------------------------------------------------------------------
# Пути проекта
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent


def _load_dotenv(path: Path) -> None:
    """Загрузить переменные из ``.env`` без внешних зависимостей.

    Формат: ``KEY=VALUE``, допускаются комментарии ``#``, префикс ``export``
    и кавычки вокруг значения. Уже заданные переменные окружения имеют
    приоритет — файл не перезаписывает их.
    """
    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:  # pragma: no cover - файл недоступен
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not key or key in os.environ:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        os.environ[key] = value


_load_dotenv(PROJECT_ROOT / ".env")


DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"

OUTPUT_DIR = PROJECT_ROOT / "output"
MAPS_DIR = OUTPUT_DIR / "maps"
CHARTS_DIR = OUTPUT_DIR / "charts"
REPORTS_DIR = OUTPUT_DIR / "reports"

LOGS_DIR = PROJECT_ROOT / "logs"

# Создаём дерево директорий при импорте: пайплайн должен запускаться «из коробки».
for _directory in (
    DATA_DIR,
    RAW_DIR,
    PROCESSED_DIR,
    CACHE_DIR,
    OUTPUT_DIR,
    MAPS_DIR,
    CHARTS_DIR,
    REPORTS_DIR,
    LOGS_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Региональные профили
# ---------------------------------------------------------------------------
#: Полуразмер рамки вокруг центра города для резервного OSM API (градусы).
OSM_API_BBOX_DELTA: float = 0.045


@dataclass(frozen=True)
class RegionConfig:
    """Неизменяемый профиль региона.

    Все коды и координаты, которые зависят от субъекта РФ, вынесены сюда.
    Профиль передаётся конструкторами парсеров и визуализаторов, поэтому
    никакой модуль не обращается к глобальному состоянию напрямую.
    """

    key: str
    """Короткий ключ региона для CLI (``--region sverdlovsk``)."""

    name: str
    """Официальное название субъекта РФ."""

    osm_place: str
    """Строка для поиска административной границы в OSM/Nominatim."""

    code_trudvsem: str
    """Код региона в классификаторе портала «Работа в России» (13 цифр)."""

    code_hh: int
    """Идентификатор региона (area id) в API HeadHunter."""

    center_lat: float
    center_lon: float
    zoom_start: int

    bbox: tuple[float, float, float, float]
    """Грубая рамка региона: ``(south, west, north, east)`` в градусах."""

    key_cities: tuple[str, ...] = ()
    """Города, по которым проверяется полнота выборки."""

    city_coords: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    """Координаты центров ключевых городов (широта, долгота)."""

    city_aliases: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    """Канонический город → варианты написания в адресах (для extract_city)."""

    timezone: str = "Europe/Moscow"

    # -- вспомогательные методы -------------------------------------------------
    def city_bbox(
        self, city: str, delta_deg: float = OSM_API_BBOX_DELTA
    ) -> tuple[float, float, float, float]:
        """Вернуть рамку вокруг центра города: ``(south, west, north, east)``.

        Используется резервным парсером OSM API, который не умеет искать по
        названию региона и принимает только bbox.
        """
        try:
            lat, lon = self.city_coords[city]
        except KeyError as exc:  # pragma: no cover - защита от опечаток в конфиге
            raise KeyError(
                f"Для города {city!r} не заданы координаты в профиле {self.key!r}"
            ) from exc
        return (lat - delta_deg, lon - delta_deg, lat + delta_deg, lon + delta_deg)

    def is_inside(self, lat: float, lon: float, margin: float = 0.25) -> bool:
        """Проверить, что точка попадает в регион (с запасом ``margin``)."""
        south, west, north, east = self.bbox
        return (
            south - margin <= lat <= north + margin
            and west - margin <= lon <= east + margin
        )


SVERDLOVSK = RegionConfig(
    key="sverdlovsk",
    name="Свердловская область",
    osm_place="Свердловская область, Россия",
    # Код региона в ФИАС/КЛАДР-совместимом справочнике trudvsem.
    code_trudvsem="6600000000000",
    # Область целиком; 1261 ограничивал бы выдачу только Екатеринбургом.
    code_hh=1260,
    center_lat=56.8389,
    center_lon=60.6057,
    zoom_start=9,
    # (юг, запад, север, восток)
    bbox=(56.05, 57.15, 61.95, 66.30),
    key_cities=(
        "Екатеринбург",
        "Нижний Тагил",
        "Каменск-Уральский",
        "Первоуральск",
        "Серов",
        "Новоуральск",
        "Асбест",
    ),
    city_coords={
        "Екатеринбург": (56.8389, 60.6057),
        "Нижний Тагил": (57.9101, 59.9813),
        "Каменск-Уральский": (56.4149, 61.9187),
        "Первоуральск": (56.9081, 59.9423),
        "Серов": (59.6031, 60.5787),
        "Новоуральск": (57.2439, 60.0839),
        "Асбест": (57.0053, 61.4585),
        "Верхняя Пышма": (56.9767, 60.5794),
        "Берёзовский": (56.9094, 60.8186),
        "Ревда": (56.8010, 60.0936),
        "Полевской": (56.4425, 60.1878),
        "Краснотурьинск": (59.7662, 60.2003),
        "Ирбит": (57.6709, 63.0597),
        "Качканар": (58.7019, 59.4811),
        "Реж": (57.3999, 61.3649),
        "Алапаевск": (57.8458, 61.6964),
        "Верхняя Салда": (58.0453, 60.5523),
        "Кушва": (58.3027, 59.7572),
        "Заречный": (56.8109, 61.3258),
        "Среднеуральск": (56.9893, 60.4702),
        "Кировград": (57.4297, 60.0591),
        "Невьянск": (57.4898, 60.2111),
        "Верхотурье": (58.8623, 60.8081),
        "Туринск": (58.0454, 63.6939),
        "Тавда": (58.0445, 65.2636),
        "Североуральск": (60.1533, 59.9522),
        "Карпинск": (59.7667, 59.9900),
        "Красноуральск": (58.3503, 60.0406),
        "Красноуфимск": (56.6171, 57.7661),
        "Сысерть": (56.5000, 60.8167),
        "Камышлов": (56.8447, 62.7117),
        "Богданович": (56.7803, 62.0472),
        "Сухой Лог": (56.9000, 62.0500),
        "Артёмовский": (57.3367, 61.8833),
        "Нижняя Тура": (58.6333, 59.8000),
        "Ивдель": (60.6917, 60.4167),
        "Новая Ляля": (59.0500, 60.6000),
        "Верхняя Тура": (58.3667, 59.7500),
        "Арти": (56.4167, 58.5333),
        "Михайловск": (56.4333, 59.1167),
        "Нижние Серги": (56.6667, 59.3000),
        "Арамиль": (56.7000, 60.8333),
        "Белоярский": (56.7667, 61.3833),
        "Бисерть": (56.8667, 59.0333),
        "Волчанск": (59.9333, 60.0500),
        "Пелым": (61.0167, 61.9500),
        "Сосьва": (59.1833, 61.8500),
        "Гари": (59.4333, 62.3500),
    },
    city_aliases={
        "Екатеринбург": ("екатеринбург", "екб", "ekaterinburg", "екатеринбурге"),
        "Нижний Тагил": (
            "нижний тагил",
            "нижнем тагиле",
            "нижнего тагила",
            "н. тагил",
            "тагил",
        ),
        "Каменск-Уральский": (
            "каменск-уральский",
            "каменск уральский",
            "каменске-уральском",
            "каменск",
        ),
        "Первоуральск": ("первоуральск", "первоуральске"),
        "Серов": ("серов", "серове", "серова"),
        "Новоуральск": ("новоуральск", "новоуральске"),
        "Асбест": ("асбест", "асбесте"),
        "Верхняя Пышма": ("верхняя пышма", "верхней пышме"),
        "Берёзовский": ("берёзовский", "березовский", "берёзовском"),
        "Ревда": ("ревда", "ревде"),
        "Полевской": ("полевской", "полевском"),
        "Краснотурьинск": ("краснотурьинск", "краснотурьинске"),
        "Ирбит": ("ирбит", "ирбите"),
        "Качканар": ("качканар", "качканаре"),
        "Реж": ("реж", "реже"),
        "Алапаевск": ("алапаевск", "алапаевске"),
        "Верхняя Салда": ("верхняя салда", "верхней салде"),
        "Кушва": ("кушва", "кушве"),
        "Заречный": ("заречный", "заречном"),
        "Среднеуральск": ("среднеуральск", "среднеуральске"),
        "Кировград": ("кировград", "кировграде"),
        "Невьянск": ("невьянск", "невьянске"),
        "Верхотурье": ("верхотурье", "верхотурье"),
        "Туринск": ("туринск", "туринске"),
        "Тавда": ("тавда", "тавде"),
        "Североуральск": ("североуральск", "североуральске"),
        "Карпинск": ("карпинск", "карпинске"),
        "Красноуральск": ("красноуральск", "красноуральске"),
        "Красноуфимск": ("красноуфимск", "красноуфимске"),
        "Сысерть": ("сысерть", "сысерти"),
        "Камышлов": ("камышлов", "камышлове"),
        "Богданович": ("богданович", "богдановиче"),
        "Сухой Лог": ("сухой лог", "сухом логу"),
        "Артёмовский": ("артёмовский", "артемовский", "артёмовском"),
        "Нижняя Тура": ("нижняя тура", "нижней туре"),
        "Ивдель": ("ивдель", "ивделе"),
        "Новая Ляля": ("новая ляля", "новой ляле"),
        "Верхняя Тура": ("верхняя тура", "верхней туре"),
        "Арти": ("арти", "артях"),
        "Михайловск": ("михайловск", "михайловске"),
        "Нижние Серги": ("нижние серги", "нижних сергах"),
        "Арамиль": ("арамиль", "арамили"),
        "Белоярский": ("белоярский", "белоярском"),
        "Бисерть": ("бисерть", "бисерти"),
        "Волчанск": ("волчанск", "волчанске"),
        "Пелым": ("пелым", "пелыме"),
        "Сосьва": ("сосьва", "сосьве"),
        "Гари": ("гари", "гарях"),
    },
    timezone="Asia/Yekaterinburg",
)

BELGOROD = RegionConfig(
    key="belgorod",
    name="Белгородская область",
    osm_place="Белгородская область, Россия",
    code_trudvsem="3100000000000",
    code_hh=1817,
    center_lat=50.597,
    center_lon=36.587,
    zoom_start=10,
    bbox=(49.95, 35.20, 51.20, 39.30),
    key_cities=("Белгород", "Старый Оскол", "Губкин", "Шебекино", "Алексеевка"),
    city_coords={
        "Белгород": (50.597, 36.587),
        "Старый Оскол": (51.2967, 37.8353),
        "Губкин": (51.2833, 37.5500),
        "Шебекино": (50.4167, 36.9000),
        "Алексеевка": (50.6333, 38.6833),
        "Валуйки": (50.2167, 38.1000),
    },
    city_aliases={
        "Белгород": ("белгород", "белгороде", "белгорода"),
        "Старый Оскол": ("старый оскол", "старом осколе", "старый оскол"),
        "Губкин": ("губкин", "губкине"),
        "Шебекино": ("шебекино", "шебекине"),
        "Алексеевка": ("алексеевка", "алексеевке"),
        "Валуйки": ("валуйки", "валуйках"),
    },
    timezone="Europe/Moscow",
)

REGIONS: dict[str, RegionConfig] = {
    "sverdlovsk": SVERDLOVSK,
    "belgorod": BELGOROD,
}

DEFAULT_REGION: str = os.getenv("ETL_REGION", "sverdlovsk")


# ---------------------------------------------------------------------------
# OpenStreetMap: теги по категориям объектов
# ---------------------------------------------------------------------------
# Категория -> {ключ тега: [допустимые значения]}. Расширение словаря добавляет
# новый тип объектов без изменения кода парсера (Open/Closed).
OSM_CATEGORY_TAGS: dict[str, dict[str, list[str]]] = {
    "bank": {"amenity": ["bank"]},
    "atm": {"amenity": ["atm"]},
    "industry": {
        "industrial": [
            "factory",
            "manufacturing",
            "metal_processing",
            "machine_shop",
            "brewery",
            "concrete_plant",
            "saw_mill",
            "mill",
            "mine",
            "quarry",
            "warehouse",
            "port",
        ]
    },
    "beauty": {
        "shop": ["beauty", "hairdresser", "massage"],
        "leisure": ["tanning_salon"],
    },
    "retail": {"shop": ["supermarket", "convenience", "general"]},
}

OSM_CATEGORY_TITLES: dict[str, str] = {
    "bank": "Банки",
    "atm": "Банкоматы",
    "industry": "Производства",
    "beauty": "Салоны красоты и услуги",
    "retail": "Розничная торговля",
}

# Порядок слоёв на карте и цветовая схема маркеров.
OSM_LAYER_ORDER: tuple[str, ...] = ("bank", "atm", "industry", "beauty", "retail")
OSM_CATEGORY_COLORS: dict[str, str] = {
    "bank": "blue",
    "atm": "cadetblue",
    "industry": "darkgreen",
    "beauty": "pink",
    "retail": "orange",
}

OVERPASS_ENDPOINTS: tuple[str, ...] = tuple(
    endpoint.strip()
    for endpoint in os.getenv(
        "ETL_OVERPASS_ENDPOINTS",
        ",".join(
            [
                "https://overpass-api.de/api/interpreter",
                "https://overpass.kumi.systems/api/interpreter",
                "https://overpass.private.coffee/api/interpreter",
                "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
                "https://overpass.osm.ch/api/interpreter",
            ]
        ),
    ).split(",")
    if endpoint.strip()
)
OVERPASS_TIMEOUT_S: int = int(os.getenv("ETL_OVERPASS_TIMEOUT", "180"))
OVERPASS_SWITCH_DELAY_S: float = 3.0
OVERPASS_MAX_RETRIES: int = 2

# Резервный источник инфраструктуры: официальный OSM API (bbox, только малые
# площади). Используется, когда все Overpass-серверы недоступны.
OSM_API_URL: str = "https://api.openstreetmap.org/api/0.6/map"
OSM_API_DELAY_S: float = 1.0
OSM_API_TIMEOUT_S: int = 90
OSM_API_MAX_BBOXES: int = int(os.getenv("ETL_OSM_API_MAX_BBOXES", "8"))

OSM_MODE: str = os.getenv("ETL_OSM_MODE", "auto")  # auto | overpass | osm_api | pbf | demo

# --- Локальный PBF-дамп Geofabrik (режим --osm-mode pbf) -------------------
# Региональный дамп Уральского федерального округа: все объекты области без
# ограничений Overpass/OSM API. Скачивается один раз и разбирается локально.
OSM_PBF_URL: str = os.getenv(
    "ETL_OSM_PBF_URL",
    "https://download.geofabrik.de/russia/ural-fed-district-latest.osm.pbf",
)
OSM_PBF_PATH: Path = CACHE_DIR / "ural-fed-district-latest.osm.pbf"
OSM_PBF_BOUNDARY_FILE: Path = CACHE_DIR / "sverdlovsk_boundary.geojson"
OSM_PBF_USE_BOUNDARY: bool = os.getenv("ETL_OSM_PBF_BOUNDARY", "1") not in {
    "0",
    "false",
    "False",
}
OSM_PBF_AUTO_DOWNLOAD: bool = os.getenv("ETL_OSM_PBF_AUTODOWNLOAD", "1") not in {
    "0",
    "false",
    "False",
}


# ---------------------------------------------------------------------------
# Nominatim (геокодирование)
# ---------------------------------------------------------------------------
NOMINATIM_BASE_URL: str = "https://nominatim.openstreetmap.org"
# Политика Nominatim требует осмысленный User-Agent с контактом.
# ВАЖНО: замените контакт на реальный (переменная NOMINATIM_USER_AGENT) —
# на «example.com» и анонимные строки сервис может отвечать 403.
NOMINATIM_USER_AGENT: str = os.getenv(
    "NOMINATIM_USER_AGENT",
    "Sverdlovsk-EconomicActivity-ETL/1.0 (SPbGU economic activity research project)",
)
NOMINATIM_RATE_LIMIT_S: float = 1.1  # чуть больше 1 секунды для запаса
NOMINATIM_TIMEOUT_S: int = 25
NOMINATIM_MAX_RETRIES: int = 2
NOMINATIM_CACHE_FILE: Path = CACHE_DIR / "nominatim_cache.json"
# Жёсткий лимит запросов за один прогон: защита от блокировки и от «бесконечного»
# геокодирования тысяч адресов.
NOMINATIM_MAX_REQUESTS_PER_RUN: int = int(
    os.getenv("ETL_NOMINATIM_MAX_REQUESTS", "500")
)
GEOCODING_ENABLED: bool = os.getenv("ETL_GEOCODING", "1") not in {"0", "false", "False"}
# Если координат нет, но адрес есть — пробуем прямое геокодирование не более чем
# для такой доли вакансий (остальные отбрасываются или остаются без координат).
GEOCODE_MAX_SHARE: float = 0.35


# ---------------------------------------------------------------------------
# Портал «Работа в России» (trudvsem)
# ---------------------------------------------------------------------------
TRUDVSEM_BASE_URL: str = os.getenv(
    "ETL_TRUDVSEM_BASE_URL", "https://opendata.trudvsem.ru/api/v1"
)
TRUDVSEM_PAGE_SIZE: int = 100  # максимум, поддерживаемый API
TRUDVSEM_MAX_PAGES: int = int(os.getenv("ETL_TRUDVSEM_MAX_PAGES", "400"))
TRUDVSEM_TIMEOUT_S: int = 40
TRUDVSEM_MAX_RETRIES: int = 3
TRUDVSEM_RETRY_DELAY_S: float = 2.0
TRUDVSEM_PAUSE_S: float = 0.2

# --- Полная выгрузка вакансий: партиционирование по text -------------------
# Токены-профессии для разбиения выдачи на непересекающиеся по смыслу срезы:
# каждый запрос — это AND-пересечение корневого токена региона и термина.
TRUDVSEM_PARTITION_TERMS: tuple[str, ...] = (
    "инженер", "водитель", "продавец", "врач", "учитель", "медсестра", "фельдшер",
    "слесарь", "электрик", "сварщик", "токарь", "фрезеровщик", "механик", "технолог",
    "бухгалтер", "юрист", "менеджер", "администратор", "кассир", "повар", "официант",
    "грузчик", "уборщик", "охранник", "машинист", "оператор", "диспетчер", "мастер",
    "начальник", "специалист", "помощник", "секретарь", "логист", "кладовщик",
    "комплектовщик", "мерчендайзер", "фармацевт", "воспитатель", "преподаватель",
    "тренер", "парикмахер", "косметолог", "массажист", "строитель", "каменщик",
    "монтажник", "сантехник", "плотник", "маляр", "штукатур", "крановщик",
    "экскаваторщик", "тракторист", "агроном", "зоотехник", "ветеринар", "лаборант",
    "аналитик", "программист", "разработчик", "тестировщик", "дизайнер", "маркетолог",
    "экономист", "финансист", "кредитный", "страховой", "риелтор", "юрисконсульт",
    "делопроизводитель", "переводчик", "редактор", "журналист", "библиотекарь",
    "психолог", "логопед", "методист", "заведующий", "директор", "заместитель",
    "руководитель", "главный", "старший", "рабочий", "разнорабочий", "стажер",
    "консультант", "товаровед", "техник", "электромонтер", "наладчик", "аппаратчик",
    "станочник", "литейщик", "плавильщик", "сталевар", "вальцовщик", "горновой",
    "шахтер", "бурильщик", "геолог", "маркшейдер", "металлург", "прокатчик",
    "термист", "дворник", "кондуктор", "контролер", "фасовщик", "упаковщик",
    "пекарь", "кондитер", "мойщик", "прачка", "горничная", "сиделка", "няня",
    "санитар", "регистратор", "статистик", "архивист", "нотариус", "адвокат",
    "инспектор", "ревизор", "аудитор", "сметчик", "прораб", "энергетик", "эколог",
    "химик", "физик", "математик", "биолог", "микробиолог", "фармаколог", "стоматолог",
    "хирург", "терапевт", "педиатр", "гинеколог", "анестезиолог", "рентгенолог",
    "оптометрист", "дефектолог", "соцработник", "курьер", "кладовщик-комплектовщик",
)
# Сколько терминов максимум использовать (защита от тысяч запросов).
TRUDVSEM_PARTITION_MAX_TERMS: int = int(
    os.getenv("ETL_TRUDVSEM_PARTITION_MAX_TERMS", "140")
)
# Жёсткий бюджет запросов на один прогон партиционирования (по умолчанию
# умеренный: ~60 запросов ≈ 7–8 минут и ~16 % покрытия; полный массив даёт
# официальный дамп в режиме --full).
TRUDVSEM_PARTITION_MAX_REQUESTS: int = int(
    os.getenv("ETL_TRUDVSEM_PARTITION_MAX_REQUESTS", "60")
)
# Партиция с total больше этого значения дробится добавлением термина.
TRUDVSEM_PARTITION_MAX_TOTAL: int = 9000
# Минимальный размер страницы при глубокой пагинации внутри партиции.
TRUDVSEM_PARTITION_MIN_PAGE: int = 10
TRUDVSEM_PARTITION_PAGE_SIZE: int = 100
TRUDVSEM_PARTITION_PAUSE_S: float = float(
    os.getenv("ETL_TRUDVSEM_PARTITION_PAUSE", "0.25")
)
# Автодополнение словаря: минимальная длина слова и сколько новых слов за итерацию.
TRUDVSEM_PARTITION_HARVEST_MIN_LEN: int = 4
TRUDVSEM_PARTITION_HARVEST_LIMIT: int = 80
# Целевое покрытие для режима --full; ниже — подключается официальный дамп.
TRUDVSEM_FULL_TARGET_COVERAGE: float = 0.995
# Официальный дамп: вакансии Уральского федерального округа.
TRUDVSEM_DUMP_DATASET_ID: str = "7710538364-vacancy_8"
TRUDVSEM_FULL_RAW_DIR: Path = RAW_DIR / "trudvsem"


# ---------------------------------------------------------------------------
# HeadHunter
# ---------------------------------------------------------------------------
HH_BASE_URL: str = "https://api.hh.ru"
HH_OAUTH_URL: str = "https://hh.ru/oauth/token"
HH_CLIENT_ID: str = os.getenv("HH_CLIENT_ID", "")
HH_CLIENT_SECRET: str = os.getenv("HH_CLIENT_SECRET", "")
HH_TOKEN_FILE: Path = PROJECT_ROOT / ".hh_token.json"
HH_PER_PAGE: int = 100
HH_MAX_VACANCIES: int = 2000  # ограничение API на глубину выдачи
HH_TIMEOUT_S: int = 30
HH_MAX_RETRIES: int = 3
HH_RETRY_DELAY_S: float = 2.0
HH_USER_AGENT: str = os.getenv(
    "HH_USER_AGENT", "ETL-EconomicActivity/1.0 (student@example.com)"
)


# ---------------------------------------------------------------------------
# Справочник кредитных организаций ЦБ РФ
# ---------------------------------------------------------------------------
CBR_BIC_URL: str = "http://www.cbr.ru/scripts/XML_bic.asp"
CBR_ENCODING: str = "windows-1251"
CBR_TIMEOUT_S: int = 40
CBR_MAX_RETRIES: int = 3
CBR_CACHE_FILE: Path = CACHE_DIR / "cbr_bic.xml"
CBR_CACHE_TTL_HOURS: int = 24


# ---------------------------------------------------------------------------
# Связывание вакансий с объектами инфраструктуры
# ---------------------------------------------------------------------------
# Порог по умолчанию (ритейл, банки, услуги) и повышенный — для производств.
MATCH_DISTANCE_KM: float = 0.1
MATCH_MAX_DISTANCE_KM: dict[str, float] = {
    "bank": 0.1,
    "atm": 0.1,
    "industry": 0.5,
    "beauty": 0.1,
    "retail": 0.1,
}
# Вес совпадения наименований при выборе объекта-кандидата.
MATCH_NAME_BONUS: float = 0.5
# Минимальная доля общих значимых токенов для «совпадения названий».
MATCH_NAME_MIN_OVERLAP: float = 0.5
MATCH_MAX_VACANCY_OBJECTS: int = 3


# ---------------------------------------------------------------------------
# Верификация банков по справочнику ЦБ РФ
# ---------------------------------------------------------------------------
BANK_VERIFY_MIN_SCORE: float = 0.9
BANK_VERIFY_MIN_TOKEN_LEN: int = 3


# ---------------------------------------------------------------------------
# Визуализация
# ---------------------------------------------------------------------------
MAP_TILES: str = "OpenStreetMap"
MAP_TILE_ATTRIBUTION: str = (
    '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
)
CHART_DPI: int = 150
CHART_STYLE: str = "seaborn-v0_8-whitegrid"
CHART_MAX_CATEGORIES: int = 15
HEATMAP_RADIUS: int = 18
HEATMAP_BLUR: int = 20


# ---------------------------------------------------------------------------
# Логирование
# ---------------------------------------------------------------------------
LOG_LEVEL: str = os.getenv("ETL_LOG_LEVEL", "INFO")
LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)-28s | %(message)s"
LOG_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"
LOG_FILE: Path = LOGS_DIR / "pipeline.log"


def setup_logging(
    level: str | int | None = None,
    log_file: Path | str | None = None,
) -> None:
    """Настроить корневой логгер пайплайна (консоль + вращающийся файл).

    Функция идемпотентна: повторный вызов не добавляет дублирующиеся обработчики.
    """
    resolved_level = level if level is not None else LOG_LEVEL
    if isinstance(resolved_level, str):
        resolved_level = getattr(logging, resolved_level.upper(), logging.INFO)

    root = logging.getLogger()
    if getattr(root, "_etl_configured", False):
        root.setLevel(resolved_level)  # type: ignore[arg-type]
        return

    root.setLevel(resolved_level)  # type: ignore[arg-type]
    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    target = Path(log_file) if log_file is not None else LOG_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        target, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    # Приглушаем слишком подробные сторонние логгеры.
    for noisy in ("urllib3", "requests", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    root._etl_configured = True  # type: ignore[attr-defined]


__all__ += ["OSM_MODE", "GEOCODING_ENABLED", "MATCH_MAX_DISTANCE_KM"]
