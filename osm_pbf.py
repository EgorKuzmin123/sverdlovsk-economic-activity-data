"""Парсинг регионального дампа OpenStreetMap (PBF) в ``InfrastructureSchema``.

Зачем это нужно: Overpass API из ряда сетей недоступен, а официального OSM API
хватает только на небольшие площади. Региональный дамп Geofabrik
(``*.osm.pbf``) содержит все объекты области и обрабатывается локально за
минуты без единого сетевого запроса.

Скрипт отбирает объекты категорий из :data:`config.OSM_CATEGORY_TAGS`:

* ``bank`` / ``atm`` — ``amenity=bank`` / ``amenity=atm``;
* ``industry`` — ``industrial=*``;
* ``beauty`` — ``shop=beauty|hairdresser|massage``, ``leisure=tanning_salon``;
* ``retail`` — ``shop=supermarket|convenience|general``.

и сохраняет их в CSV/Parquet ровно в формате ``InfrastructureSchema``.

Фильтрация области:

1. ``--no-boundary`` — только bbox региона из ``config`` (быстро, но с
   приграничными объектами соседей);
2. по умолчанию — полигон Свердловской области из Nominatim
   (``polygon_geojson=1``, кэшируется) плюс проверка попадания точки.

Примеры::

    # скачать дамп УрФО и разобрать по границе Свердловской области
    python osm_pbf.py --download

    # уже скачанный файл, только bbox
    python osm_pbf.py --pbf data/cache/ural-fed-district-latest.osm.pbf --no-boundary

    # только банки/банкоматы, Parquet + CSV
    python osm_pbf.py --categories bank atm --format both

Из пайплайна: ``python main.py --parser trudvsem --osm-mode pbf``.

Техническая особенность (Windows/Python 3.13)
---------------------------------------------
``pyosmium`` 4.0.2 зависает при завершении интерпретатора сразу после импорта
(проверено: процесс не выходит даже без обработки файла). Поэтому тяжёлая
работа с PBF изолирована: модуль не импортирует ``osmium`` на уровне модуля,
а ``parse()`` запускает одноразовый дочерний процесс, который делает разбор,
сохраняет Parquet и завершается через ``os._exit``. Родительский процесс
(CLI, пайплайн, pytest) не импортирует ``osmium`` и завершается нормально.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

import config
from config import (
    OSM_CATEGORY_TAGS,
    OSM_CATEGORY_TITLES,
    RegionConfig,
    SVERDLOVSK,
    setup_logging,
)
from schemas import InfrastructureSchema

__all__ = [
    "DEFAULT_PBF_URL",
    "DEFAULT_PBF_PATH",
    "BOUNDARY_CACHE_FILE",
    "classify_tags",
    "download_pbf",
    "load_boundary_geojson",
    "OsmPbfParser",
    "build_arg_parser",
    "main",
]

LOGGER = logging.getLogger("osm_pbf")

#: Официальный дамп Уральского федерального округа (Geofabrik).
DEFAULT_PBF_URL: str = os.getenv(
    "ETL_OSM_PBF_URL",
    "https://download.geofabrik.de/russia/ural-fed-district-latest.osm.pbf",
)
DEFAULT_PBF_PATH: Path = config.CACHE_DIR / "ural-fed-district-latest.osm.pbf"
BOUNDARY_CACHE_FILE: Path = config.CACHE_DIR / "sverdlovsk_boundary.geojson"
DEFAULT_OUTPUT: Path = config.PROCESSED_DIR / "infrastructure_pbf.parquet"

#: Переменная окружения, помечающая дочерний процесс-разборщик.
_CHILD_ENV = "ETL_OSM_PBF_CHILD"

#: Значения тегов по категориям — для быстрого отбора (frozenset для O(1)).
_CATEGORY_TAG_VALUES: dict[str, dict[str, frozenset[str]]] = {
    category: {key: frozenset(values) for key, values in tags.items()}
    for category, tags in OSM_CATEGORY_TAGS.items()
}

_CATEGORY_ORDER: tuple[str, ...] = ("bank", "atm", "industry", "beauty", "retail")


# ---------------------------------------------------------------------------
# Чистые функции (тестируются без pyosmium)
# ---------------------------------------------------------------------------
def classify_tags(tags: Mapping[str, str]) -> str | None:
    """Определить ``object_type`` по тегам OSM.

    Возвращает ``bank``, ``atm``, ``industry``, ``beauty`` или ``retail``;
    ``None`` — объект не относится к целевым категориям.
    """
    for category in _CATEGORY_ORDER:
        for key, values in _CATEGORY_TAG_VALUES[category].items():
            if tags.get(key) in values:
                return category
    return None


def _address_from_tags(tags: Mapping[str, str]) -> str:
    """Собрать читаемый адрес из ``addr:*`` (пустая строка, если нет данных)."""
    parts = [
        tags.get("addr:city") or "",
        tags.get("addr:street") or "",
        tags.get("addr:housenumber") or "",
    ]
    return ", ".join(part for part in parts if part.strip())


def _name_from_tags(tags: Mapping[str, str], object_type: str, osm_id: str) -> str:
    """Название объекта: ``name``/``name:ru`` либо осмысленный fallback."""
    name = (tags.get("name") or tags.get("name:ru") or "").strip()
    if name:
        return name
    fallback = OSM_CATEGORY_TITLES.get(object_type, object_type).rstrip("а")
    return f"{fallback} {osm_id}"


def _point_in_geometry(lon: float, lat: float, geometry: Any) -> bool:
    """Проверить попадание точки в (мульти)полигон.

    Используется ``matplotlib.path`` (уже в зависимостях), shapely нужен только
    для построения представительной точки полигона.
    """
    from matplotlib.path import Path as MplPath

    if geometry is None:
        return True
    geom_type = getattr(geometry, "geom_type", "")
    if geom_type == "Polygon":
        polygons = [geometry]
    elif geom_type == "MultiPolygon":
        polygons = list(geometry.geoms)
    else:  # pragma: no cover - защита от неожиданной геометрии
        return True
    for polygon in polygons:
        exterior = np.asarray(polygon.exterior.coords)
        if not MplPath(exterior).contains_point((lon, lat)):
            continue
        if any(
            MplPath(np.asarray(ring.coords)).contains_point((lon, lat))
            for ring in polygon.interiors
        ):
            continue
        return True
    return False


def load_boundary_geojson(
    region: RegionConfig = SVERDLOVSK,
    *,
    cache_file: Path | str | None = None,
    force: bool = False,
) -> Any | None:
    """Загрузить полигон области из Nominatim (``polygon_geojson=1``) с кэшем.

    Возвращает ``shapely``-геометрию либо ``None``, если получить границу не
    удалось (тогда парсер откатывается к bbox).
    """
    from shapely.geometry import shape

    path = Path(cache_file) if cache_file is not None else BOUNDARY_CACHE_FILE
    if path.exists() and not force:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("region") and payload["region"] != region.key:
                raise ValueError("Кэш границы относится к другому региону")
            geometry = shape(payload["geometry"] if "geometry" in payload else payload)
            LOGGER.info("Граница региона загружена из кэша: %s", path)
            return geometry
        except Exception as exc:  # noqa: BLE001 - повреждённый кэш не критичен
            LOGGER.warning("Не удалось прочитать кэш границы: %s", exc)

    try:
        import requests

        response = requests.get(
            f"{config.NOMINATIM_BASE_URL}/search",
            params={
                "q": region.osm_place,
                "format": "geojson",
                "polygon_geojson": 1,
                "limit": 1,
            },
            headers={"User-Agent": config.NOMINATIM_USER_AGENT},
            timeout=max(30, config.NOMINATIM_TIMEOUT_S * 3),
        )
        response.raise_for_status()
        features = response.json().get("features") or []
        if not features:
            LOGGER.warning("Nominatim не вернул границу для %r", region.osm_place)
            return None
        geometry = shape(features[0]["geometry"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {"region": region.key, "geometry": features[0]["geometry"]},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        LOGGER.info(
            "Граница региона получена из Nominatim (%s, %.0f град²)",
            geometry.geom_type,
            getattr(geometry, "area", 0.0),
        )
        return geometry
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Не удалось получить границу региона: %s", exc)
        return None


def download_pbf(
    url: str = DEFAULT_PBF_URL,
    dest: Path | str = DEFAULT_PBF_PATH,
    *,
    force: bool = False,
    chunk_size: int = 1 << 20,
    timeout: float = 180.0,
) -> Path:
    """Потоково скачать PBF с докачкой и атомарной записью ``.part`` → ``.pbf``."""
    import requests

    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not force and target.stat().st_size > 10_000_000:
        LOGGER.info("Файл PBF уже скачан: %s (%d МБ)", target, target.stat().st_size >> 20)
        return target

    part = target.with_suffix(target.suffix + ".part")
    resume_from = part.stat().st_size if part.exists() and not force else 0
    headers = {"User-Agent": "ETL-EconomicActivity/1.0 (SPbGU research project)"}
    if resume_from:
        headers["Range"] = f"bytes={resume_from}-"
    started = time.perf_counter()
    with requests.get(url, headers=headers, stream=True, timeout=(30.0, timeout)) as response:
        response.raise_for_status()
        if response.status_code == 206:
            mode = "ab"
        else:
            mode = "wb"
            resume_from = 0
        total = int(response.headers.get("Content-Length") or 0) + resume_from
        written = resume_from
        next_mark = 50 << 20
        with part.open(mode) as handle:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                handle.write(chunk)
                written += len(chunk)
                if written >= next_mark:
                    LOGGER.info(
                        "PBF: скачано %.0f МБ из %.0f МБ",
                        written / (1 << 20),
                        total / (1 << 20) if total else 0,
                    )
                    next_mark += 50 << 20
        if total and written < total:
            raise IOError(
                f"Загрузка PBF неполная: {written} из {total} байт; повторите запуск"
            )
    part.replace(target)
    LOGGER.info(
        "PBF скачан: %s (%.1f МБ) за %.1f с",
        target,
        target.stat().st_size / (1 << 20),
        time.perf_counter() - started,
    )
    return target


# ---------------------------------------------------------------------------
# Обработчики pyosmium: создаются только в дочернем процессе
# ---------------------------------------------------------------------------
def _build_handlers() -> tuple[type, type, type]:
    """Создать классы обработчиков pyosmium (импорт osmium — только здесь).

    Импорт выполняется внутри функции, чтобы родительский процесс (CLI,
    пайплайн, тесты) не загружал pyosmium и не зависал при выходе.
    """
    import osmium

    class _RelationRefCollector(osmium.SimpleHandler):
        """Первый проход: линии (ways), входящие в целевые отношения."""

        def __init__(self, categories: Sequence[str]) -> None:
            super().__init__()
            self.categories = tuple(categories)
            self.way_refs: set[int] = set()
            self.relations: int = 0
            self.relation_tags: dict[int, dict[str, str]] = {}
            self.relation_members: dict[int, list[tuple[str, int]]] = {}

        def relation(self, relation: Any) -> None:
            object_type = classify_tags(relation.tags)
            if object_type is None or object_type not in self.categories:
                return
            self.relations += 1
            members: list[tuple[str, int]] = []
            for member in relation.members:
                kind = str(member.type)
                members.append((kind, member.ref))
                if kind in ("w", "way"):
                    self.way_refs.add(member.ref)
            self.relation_tags[relation.id] = dict(relation.tags)
            self.relation_members[relation.id] = members

    class _WayCoordsCollector(osmium.SimpleHandler):
        """Третий проход: координаты линий, входящих в целевые отношения."""

        def __init__(self, way_refs: set[int]) -> None:
            super().__init__()
            self.way_refs = way_refs
            self.coords: dict[int, list[tuple[float, float]]] = {}

        def way(self, way: Any) -> None:
            if way.id not in self.way_refs:
                return
            points = [
                (node.lat, node.lon) for node in way.nodes if node.location.valid()
            ]
            if points:
                self.coords[way.id] = points

    class _ObjectCollector(osmium.SimpleHandler):
        """Второй проход: узлы и линии → строки будущего DataFrame."""

        def __init__(
            self,
            parser: OsmPbfParser,
            rows: list[dict[str, Any]],
            seen: set[str],
        ) -> None:
            super().__init__()
            self.parser = parser
            self.rows = rows
            self.seen = seen
            self._last_log = 0

        def _log_progress(self) -> None:
            scanned = self.parser.stats["scanned"]
            if scanned - self._last_log >= 1_000_000:
                self._last_log = scanned
                self.parser.logger.info(
                    "PBF: просканировано %d объектов, отобрано %d",
                    scanned,
                    len(self.rows),
                )

        def _emit(
            self,
            tags: Mapping[str, str],
            object_type: str,
            lat: float,
            lon: float,
            osm_type: str,
            osm_id: int,
        ) -> None:
            identifier = f"{osm_type}/{osm_id}"
            if identifier in self.seen:
                return
            if self.parser.limit is not None and len(self.rows) >= self.parser.limit:
                return
            if not self.parser._inside(lat, lon):
                return
            self.seen.add(identifier)
            self.rows.append(
                self.parser._row(tags, object_type, lat, lon, osm_type, osm_id)
            )
            self.parser.stats["emitted"] += 1

        def node(self, node: Any) -> None:
            parser = self.parser
            parser.stats["scanned"] += 1
            self._log_progress()
            tags = node.tags
            object_type = classify_tags(tags)
            if object_type is None or object_type not in parser.categories:
                return
            parser.stats["matched_tags"] += 1
            if not node.location.valid():
                parser.stats["skipped_no_location"] += 1
                return
            self._emit(
                tags, object_type, node.location.lat, node.location.lon, "node", node.id
            )

        def way(self, way: Any) -> None:
            parser = self.parser
            parser.stats["scanned"] += 1
            self._log_progress()
            object_type = classify_tags(way.tags)
            if object_type is None or object_type not in parser.categories:
                return
            parser.stats["matched_tags"] += 1
            coords = [
                (node.lat, node.lon) for node in way.nodes if node.location.valid()
            ]
            center = parser._centroid(coords)
            if center is None:
                parser.stats["skipped_no_location"] += 1
                return
            self._emit(way.tags, object_type, center[0], center[1], "way", way.id)

    return _RelationRefCollector, _WayCoordsCollector, _ObjectCollector


# ---------------------------------------------------------------------------
# Парсер
# ---------------------------------------------------------------------------
class OsmPbfParser:
    """Парсер регионального PBF-дампа в ``InfrastructureSchema``.

    Публичный интерфейс: ``parse() -> DataFrame``, ``save(frame, output, fmt)``.
    Тяжёлая работа с pyosmium выполняется в дочернем процессе (см. docstring
    модуля), поэтому парсер безопасно вызывать из пайплайна и тестов.
    """

    def __init__(
        self,
        region: RegionConfig = SVERDLOVSK,
        *,
        pbf_path: Path | str | None = None,
        categories: Sequence[str] | None = None,
        bbox: Sequence[float] | None = None,
        use_boundary: bool = True,
        boundary_geojson: Path | str | None = None,
        logger: logging.Logger | None = None,
        limit: int | None = None,
        download: bool = False,
        url: str = DEFAULT_PBF_URL,
        subprocess_timeout: float = 7200.0,
    ) -> None:
        self.region = region
        self.logger = logger or LOGGER
        requested = tuple(categories) if categories else tuple(OSM_CATEGORY_TAGS)
        unknown = [item for item in requested if item not in OSM_CATEGORY_TAGS]
        if unknown:
            self.logger.warning("Неизвестные категории пропущены: %s", unknown)
        self.categories: tuple[str, ...] = tuple(
            item for item in requested if item in OSM_CATEGORY_TAGS
        )
        self.pbf_path = Path(pbf_path) if pbf_path is not None else DEFAULT_PBF_PATH
        self.bbox = tuple(float(value) for value in (bbox or region.bbox))
        if len(self.bbox) != 4:
            raise ValueError("bbox должен содержать 4 числа: south,west,north,east")
        self.use_boundary = bool(use_boundary)
        self.boundary_geojson = (
            Path(boundary_geojson) if boundary_geojson is not None else None
        )
        self.limit = int(limit) if limit is not None else None
        self.download = bool(download)
        self.url = url
        self.subprocess_timeout = float(subprocess_timeout)
        self.geometry: Any | None = None
        self._boundary_path: Path | None = None
        # Центры городов области — для привязки объекта к городу по координатам.
        self._city_names: list[str] = list(region.city_coords)
        self._city_coords: np.ndarray = np.asarray(
            [region.city_coords[name] for name in self._city_names], dtype="float64"
        ) if self._city_names else np.empty((0, 2), dtype="float64")
        self._city_radius_km: float = 60.0
        self.stats: dict[str, int] = {
            "scanned": 0,
            "matched_tags": 0,
            "rejected_bbox": 0,
            "rejected_boundary": 0,
            "emitted": 0,
            "skipped_no_location": 0,
        }

    # -- подготовка ----------------------------------------------------------
    def _ensure_source(self) -> None:
        if self.download and not self.pbf_path.exists():
            download_pbf(self.url, self.pbf_path)
        if not self.pbf_path.exists():
            raise FileNotFoundError(
                f"PBF не найден: {self.pbf_path}. Скачайте его: "
                f"`python osm_pbf.py --download` или укажите --pbf"
            )

    def _ensure_geometry(self) -> None:
        if not self.use_boundary:
            return
        path = self.boundary_geojson or BOUNDARY_CACHE_FILE
        self._boundary_path = Path(path)
        self.geometry = load_boundary_geojson(self.region, cache_file=path)
        if self.geometry is None:
            self.logger.warning("Граница недоступна — фильтрую только по bbox")

    def _inside(self, lat: float, lon: float) -> bool:
        """Проверить попадание объекта в область (сначала bbox, затем полигон)."""
        south, west, north, east = self.bbox
        if not (south <= lat <= north and west <= lon <= east):
            self.stats["rejected_bbox"] += 1
            return False
        if self.geometry is None:
            return True
        if _point_in_geometry(lon, lat, self.geometry):
            return True
        self.stats["rejected_boundary"] += 1
        return False

    # -- геометрия -----------------------------------------------------------
    @staticmethod
    def _centroid(coords: Sequence[tuple[float, float]]) -> tuple[float, float] | None:
        """Представительная точка: центроид полигона либо среднее вершин.

        ``coords`` — пары ``(lat, lon)``; shapely ожидает ``(x, y) = (lon, lat)``.
        """
        if not coords:
            return None
        if len(coords) >= 4 and coords[0] == coords[-1]:
            try:
                from shapely.geometry import Polygon

                polygon = Polygon([(lon, lat) for lat, lon in coords])
                if polygon.is_valid and polygon.area > 0:
                    point = polygon.representative_point()
                    return float(point.y), float(point.x)
            except Exception:  # noqa: BLE001 - геометрия не должна ронять прогон
                pass
        latitudes = np.asarray([point[0] for point in coords], dtype="float64")
        longitudes = np.asarray([point[1] for point in coords], dtype="float64")
        return float(latitudes.mean()), float(longitudes.mean())

    def _city_for(self, tags: Mapping[str, str], lat: float, lon: float) -> str | None:
        return self._city_info(tags, lat, lon)[0]

    def _city_info(self, tags: Mapping[str, str], lat: float, lon: float) -> tuple[str | None, str, float | None]:
        """Город объекта: ``addr:city`` → разбор адреса → ближайший центр.

        В PBF у большинства объектов ``addr:city`` отсутствует, поэтому
        координатная привязка к ближайшему известному городу области заметно
        повышает заполненность поля ``city`` (нужно для карты и статистики).
        """
        city = tags.get("addr:city")
        if city:
            return city, "osm_addr_city", None
        address = _address_from_tags(tags)
        if address:
            from parsers import extract_city_from_address

            parsed = extract_city_from_address(address, self.region)
            if parsed:
                return parsed, "address", None
        if self._city_names:
            deltas = self._city_coords - np.array([lat, lon])
            distances = np.hypot(
                deltas[:, 0] * 111.0,
                deltas[:, 1] * 111.0 * np.cos(np.radians(lat)),
            )
            nearest = int(np.argmin(distances))
            if distances[nearest] <= self._city_radius_km:
                return self._city_names[nearest], "nearest_city", round(float(distances[nearest]), 3)
        return None, "missing", None

    def _row(
        self,
        tags: Mapping[str, str],
        object_type: str,
        lat: float,
        lon: float,
        osm_type: str,
        osm_id: int,
    ) -> dict[str, Any]:
        identifier = f"{osm_type}/{osm_id}"
        city, city_method, city_distance = self._city_info(tags, lat, lon)
        return {
            "name": _name_from_tags(tags, object_type, identifier),
            "lat": lat,
            "lon": lon,
            "address": _address_from_tags(tags),
            "object_type": object_type,
            "osm_id": identifier,
            "city": city,
            "city_method": city_method,
            "nearest_city_distance_km": city_distance,
            "name_original": tags.get("name") or tags.get("name:ru"),
            "brand": tags.get("brand"),
            "operator": tags.get("operator"),
            "amenity": tags.get("amenity"),
            "shop": tags.get("shop"),
            "industrial": tags.get("industrial"),
            "leisure": tags.get("leisure"),
            "source": "geofabrik_pbf",
        }

    # -- публичный запуск ----------------------------------------------------
    def parse(self) -> pd.DataFrame:
        """Разобрать PBF и вернуть валидный ``InfrastructureSchema`` DataFrame."""
        if os.environ.get(_CHILD_ENV) == "1":
            return self._parse_inprocess()
        return self._parse_via_subprocess()

    def _parse_inprocess(self) -> pd.DataFrame:
        """Разбор в текущем процессе (вызывается только из дочернего)."""
        import osmium

        self._ensure_source()
        self._ensure_geometry()
        self.logger.info(
            "PBF-парсинг: %s, категории=%s, фильтр=%s",
            self.pbf_path,
            ",".join(self.categories),
            "boundary" if self.geometry is not None else "bbox",
        )
        started = time.perf_counter()
        # Ключи тегов, по которым идёт отбор: C++-фильтр pyosmium избавляет от
        # вызовов Python на миллионах неразмеченных объектов.
        keys = sorted(
            {key for category in self.categories for key in OSM_CATEGORY_TAGS[category]}
        )
        relation_filter = [osmium.filter.KeyFilter("r", *keys)]
        object_filter = [osmium.filter.KeyFilter("nw", *keys)]

        RelationCollector, WayCoordsCollector, ObjectCollector = _build_handlers()
        relations = RelationCollector(self.categories)
        relations.apply_file(str(self.pbf_path), filters=relation_filter)
        self.logger.info(
            "PBF: целевых отношений %d (линий для них %d)",
            relations.relations,
            len(relations.way_refs),
        )
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        collector = ObjectCollector(self, rows, seen)
        collector.apply_file(str(self.pbf_path), locations=True, filters=object_filter)
        # Отношения-мультиполигоны: координаты их линий собираются отдельным
        # проходом по ID (объектов единицы, фильтр дешёвый).
        if relations.way_refs:
            ways = WayCoordsCollector(relations.way_refs)
            try:
                ways.apply_file(
                    str(self.pbf_path),
                    locations=True,
                    filters=[osmium.filter.IdFilter(sorted(relations.way_refs))],
                )
            except Exception as exc:  # noqa: BLE001 - редкие отношения не критичны
                self.logger.warning("Не удалось собрать геометрию отношений: %s", exc)
            for relation_id, tags in relations.relation_tags.items():
                coords: list[tuple[float, float]] = []
                for kind, ref in relations.relation_members.get(relation_id, []):
                    if kind in ("w", "way"):
                        coords.extend(ways.coords.get(ref, ()))
                center = self._centroid(coords)
                if center is None:
                    self.stats["skipped_no_location"] += 1
                    continue
                object_type = classify_tags(tags)
                if object_type is None:
                    continue
                self.stats["matched_tags"] += 1
                if not self._inside(center[0], center[1]):
                    continue
                identifier = f"relation/{relation_id}"
                if identifier in seen:
                    continue
                seen.add(identifier)
                rows.append(
                    self._row(
                        tags, object_type, center[0], center[1], "relation", relation_id
                    )
                )
                self.stats["emitted"] += 1
        frame = pd.DataFrame(rows)
        if frame.empty:
            frame = InfrastructureSchema.empty()
        else:
            frame = frame.drop_duplicates(subset=["osm_id"], keep="first")
            frame = InfrastructureSchema.validate(frame, allow_empty=True)
        from datetime import datetime, timezone

        metadata = {
            "region": self.region.key, "source_url": self.url,
            "pbf_bytes": self.pbf_path.stat().st_size,
            "local_file_modified_at": datetime.fromtimestamp(self.pbf_path.stat().st_mtime, timezone.utc).isoformat(),
            "filter": "boundary" if self.geometry is not None else "bbox",
            "categories": list(self.categories), "rows": len(frame),
        }
        with osmium.io.Reader(str(self.pbf_path)) as reader:
            metadata["replication_timestamp"] = reader.header().get("osmosis_replication_timestamp") or None
        frame.attrs["source_metadata"] = metadata
        self.logger.info(
            "PBF-парсинг завершён за %.1f с: объектов %d (просканировано %d, "
            "по тегам %d, вне bbox %d, вне границы %d, без координат %d)",
            time.perf_counter() - started,
            len(frame),
            self.stats["scanned"],
            self.stats["matched_tags"],
            self.stats["rejected_bbox"],
            self.stats["rejected_boundary"],
            self.stats["skipped_no_location"],
        )
        return frame

    def _parse_via_subprocess(self) -> pd.DataFrame:
        """Запустить дочерний процесс-разборщик и прочитать результат.

        pyosmium на Windows/Python 3.13 не даёт процессу завершиться: зависает
        даже ``os._exit`` (дедлок в ``ExitProcess``). Поэтому родитель не ждёт
        штатного выхода: он ждёт появления файлов результата, затем убивает
        дочерний процесс и читает Parquet.
        """
        self._ensure_source()
        self._ensure_geometry()
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="osm_pbf_", dir=config.CACHE_DIR) as tmp_dir:
            tmp = Path(tmp_dir)
            parquet_path = tmp / "infrastructure.parquet"
            stats_path = tmp / "stats.json"
            done_marker = tmp / "done.marker"
            command = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--pbf",
                str(self.pbf_path),
                "--output",
                str(parquet_path),
                "--format",
                "parquet",
                "--categories",
                *self.categories,
                "--bbox",
                ",".join(str(value) for value in self.bbox),
                "--stats-out",
                str(stats_path),
                "--done-marker",
                str(done_marker),
            ]
            if self.geometry is not None and self._boundary_path is not None:
                command.extend(["--boundary-geojson", str(self._boundary_path)])
            else:
                command.append("--no-boundary")
            if self.limit is not None:
                command.extend(["--limit", str(self.limit)])
            env = os.environ.copy()
            env[_CHILD_ENV] = "1"
            self.logger.info(
                "PBF: запускаю изолированный разбор в дочернем процессе "
                "(pyosmium небезопасен при завершении процесса)"
            )
            process = subprocess.Popen(command, env=env, stdout=None, stderr=None)
            deadline = time.time() + self.subprocess_timeout
            try:
                while time.time() < deadline:
                    if done_marker.exists():
                        break
                    if process.poll() is not None:
                        break
                    time.sleep(0.5)
            finally:
                if process.poll() is None:
                    # Штатно процесс не завершится (дедлок pyosmium) — снимаем.
                    try:
                        process.kill()
                    except OSError:
                        pass
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:  # pragma: no cover
                        pass
            if not done_marker.exists() or not parquet_path.exists():
                raise RuntimeError(
                    "PBF-разбор в дочернем процессе не создал результат "
                    f"(код {process.returncode}); см. лог выше"
                )
            frame = pd.read_parquet(parquet_path)
            if stats_path.exists():
                try:
                    self.stats.update(
                        json.loads(stats_path.read_text(encoding="utf-8"))
                    )
                except Exception:  # noqa: BLE001 - статистика не критична
                    pass
        if frame.empty:
            frame = InfrastructureSchema.empty()
        else:
            frame = InfrastructureSchema.validate(frame, allow_empty=True)
        self.logger.info(
            "PBF-парсинг завершён за %.1f с: объектов %d (просканировано %d, "
            "по тегам %d, вне bbox %d, вне границы %d, без координат %d)",
            time.perf_counter() - started,
            len(frame),
            self.stats["scanned"],
            self.stats["matched_tags"],
            self.stats["rejected_bbox"],
            self.stats["rejected_boundary"],
            self.stats["skipped_no_location"],
        )
        return frame

    # -- сохранение ----------------------------------------------------------
    @staticmethod
    def save(
        frame: pd.DataFrame,
        output: Path | str = DEFAULT_OUTPUT,
        *,
        fmt: str = "both",
    ) -> list[Path]:
        """Сохранить результат в Parquet и/или CSV (utf-8-sig — для Excel)."""
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        formats = ["parquet", "csv"] if fmt == "both" else [fmt]
        paths: list[Path] = []
        for kind in formats:
            if kind == "parquet":
                path = target.with_suffix(".parquet")
                frame.to_parquet(path, index=False)
            elif kind == "csv":
                path = target.with_suffix(".csv")
                frame.to_csv(path, index=False, encoding="utf-8-sig")
            else:
                raise ValueError(f"Неизвестный формат: {kind}")
            paths.append(path)
        LOGGER.info("Сохранено: %s", ", ".join(str(path) for path in paths))
        if frame.attrs.get("source_metadata"):
            target.with_suffix(".meta.json").write_text(
                json.dumps(frame.attrs["source_metadata"], ensure_ascii=False, indent=2), encoding="utf-8",
            )
        return paths


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="osm_pbf.py",
        description=(
            "Локальный парсинг дампа OSM (*.osm.pbf) в InfrastructureSchema: "
            "банки/банкоматы, производства, салоны красоты и ритейл."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--region", default=config.DEFAULT_REGION, choices=sorted(config.REGIONS)
    )
    parser.add_argument("--pbf", default=None, help="Путь к .osm.pbf (по умолчанию кэш дампа УрФО)")
    parser.add_argument("--download", action="store_true", help="Скачать PBF с Geofabrik, если его нет")
    parser.add_argument("--refresh", action="store_true", help="Заново скачать PBF перед разбором")
    parser.add_argument("--url", default=DEFAULT_PBF_URL, help="URL PBF-дампа")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        choices=list(OSM_CATEGORY_TAGS),
        help="Категории объектов (по умолчанию все 5)",
    )
    parser.add_argument(
        "--bbox",
        default=None,
        help="Рамка фильтра: south,west,north,east (по умолчанию из config)",
    )
    parser.add_argument(
        "--no-boundary",
        action="store_true",
        help="Фильтровать только по bbox (без полигона области)",
    )
    parser.add_argument("--boundary-geojson", default=None, help="Свой GeoJSON границы области")
    parser.add_argument("--limit", type=int, default=None, help="Ограничить число объектов")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Куда сохранить результат")
    parser.add_argument("--format", default="both", choices=["parquet", "csv", "both"])
    parser.add_argument(
        "--log-level", default=None, choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    parser.add_argument("--stats-out", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--done-marker", default=None, help=argparse.SUPPRESS)
    return parser


def _parse_bbox(value: str | None) -> tuple[float, float, float, float] | None:
    if not value:
        return None
    parts = [float(part) for part in value.replace(";", ",").split(",") if part.strip()]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("bbox: ожидалось 4 числа south,west,north,east")
    return tuple(parts)  # type: ignore[return-value]


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    setup_logging(args.log_level)
    region = config.REGIONS[args.region]
    parser = OsmPbfParser(
        region,
        pbf_path=args.pbf,
        categories=args.categories,
        bbox=_parse_bbox(args.bbox),
        use_boundary=(
            False if args.no_boundary else bool(config.OSM_PBF_USE_BOUNDARY)
        ),
        boundary_geojson=args.boundary_geojson,
        limit=args.limit,
        download=args.download or args.pbf is None,
        url=args.url,
    )
    try:
        if args.refresh:
            download_pbf(args.url, parser.pbf_path, force=True)
        frame = parser.parse()
    except Exception:
        LOGGER.exception("Парсинг PBF завершился ошибкой")
        return 1
    if args.stats_out:
        Path(args.stats_out).write_text(
            json.dumps(parser.stats, ensure_ascii=False), encoding="utf-8"
        )
    if frame.empty:
        LOGGER.error("Не найдено ни одного объекта — проверьте bbox/дамп")
        return 2
    parser.save(frame, args.output, fmt=args.format)
    if args.done_marker:
        # Маркер завершения: родитель ждёт его и затем снимает процесс.
        Path(args.done_marker).write_text("ok", encoding="utf-8")
    LOGGER.info("Готово: %d объектов", len(frame))
    if os.environ.get(_CHILD_ENV) == "1":
        # pyosmium не даёт процессу завершиться; родитель снимет его сам.
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            os._exit(0)
        except BaseException:  # pragma: no cover - на случай дедлока ExitProcess
            while True:  # pragma: no cover - ждём kill от родителя
                time.sleep(60)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    sys.exit(main())
