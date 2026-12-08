"""Общие правила нормализации и диагностики, без обращения к сети."""

from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np
import pandas as pd

PROCESSING_VERSION = 2


def salary_values(frame: pd.DataFrame) -> pd.Series:
    """Положительные границы; ноль означает отсутствие границы.

    Перевёрнутую вилку не исправляем предположением: она исключается из
    зарплатной статистики. Исходные значения остаются в raw и *_raw.
    """
    bounds = pd.DataFrame(index=frame.index)
    for name in ("salary_min", "salary_max"):
        values = pd.to_numeric(frame.get(name, pd.Series(index=frame.index, dtype=float)), errors="coerce")
        bounds[name] = values.where(np.isfinite(values) & values.gt(0))
    invalid = bounds.salary_min.notna() & bounds.salary_max.notna() & bounds.salary_min.gt(bounds.salary_max)
    return bounds.mean(axis=1).mask(invalid).astype(float)


def address_has_number(value: Any) -> bool:
    """Есть ли номер после удаления индекса; это не гарантия точности точки."""
    if value is None or pd.isna(value):
        return False
    return bool(re.search(r"\d", re.sub(r"\b\d{6}\b", "", str(value))))


def object_id(name: Any, kind: Any, lat: Any, lon: Any) -> str:
    """Резервный ключ для источников без OSM ID и старых таблиц."""
    payload = f"{kind}|{str(name).strip().casefold()}|{float(lat):.5f}|{float(lon):.5f}"
    return "local/" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def with_object_ids(frame: pd.DataFrame, *, matched: bool = False) -> pd.DataFrame:
    """Сохранять OSM ID; резервный ключ нужен только старым/сторонним данным."""
    result = frame.copy()
    identifiers = []
    for record in result.to_dict("records"):
        existing = record.get("object_id", record.get("osm_id"))
        if existing is not None and pd.notna(existing) and str(existing).strip():
            identifiers.append(str(existing))
        else:
            identifiers.append(object_id(
                record.get("object_name", record.get("name")), record.get("object_type"),
                record.get("object_lat" if matched else "lat"),
                record.get("object_lon" if matched else "lon"),
            ))
    result["object_id"] = pd.Series(identifiers, index=result.index, dtype=object)
    return result


def normalize_vacancies(frame: pd.DataFrame, region: Any) -> pd.DataFrame:
    """Сохранить сырьё, нормализовать зарплаты и явно пометить ограничения."""
    result = frame.copy()
    for name in ("salary_min", "salary_max"):
        raw_name = f"{name}_raw"
        if raw_name not in result:
            result[raw_name] = result.get(name, np.nan)
        values = pd.to_numeric(result[raw_name], errors="coerce")
        result[name] = values.where(np.isfinite(values) & values.gt(0))
    low, high = result.salary_min, result.salary_max
    result["salary_status"] = np.select(
        [low.notna() & high.notna() & low.gt(high), low.notna() & high.notna(), low.notna(), high.notna()],
        ["invalid_range", "range", "lower_bound", "upper_bound"],
        default="missing",
    )
    result["salary_value"] = salary_values(result)
    lat = pd.to_numeric(result.get("lat"), errors="coerce")
    lon = pd.to_numeric(result.get("lon"), errors="coerce")
    south, west, north, east = region.bbox
    missing = lat.isna() | lon.isna()
    inside = lat.between(south, north) & lon.between(west, east)
    result["coordinate_status"] = np.select([missing, ~inside], ["missing", "outside_region_bbox"], default="available")
    result["address_detail"] = result["address"].map(address_has_number).map({True: "address_with_number", False: "locality_or_incomplete"})
    if "work_places" in result:
        count = pd.to_numeric(result.work_places, errors="coerce")
        result["work_places"] = count.where(count.gt(0) & np.isfinite(count) & count.eq(count.round())).astype("Int64")
    return result


def vacancy_quality(frame: pd.DataFrame) -> dict[str, Any]:
    valid_salaries = salary_values(frame)
    return {
        "rows": len(frame),
        "unique_ids": int(frame.id.nunique()),
        "salary_available": int(valid_salaries.notna().sum()),
        "salary_missing": int(valid_salaries.isna().sum()),
        "salary_status": frame.salary_status.value_counts().to_dict() if "salary_status" in frame else {},
        "coordinate_status": frame.coordinate_status.value_counts().to_dict() if "coordinate_status" in frame else {},
        "address_detail": frame.address_detail.value_counts().to_dict() if "address_detail" in frame else {},
        "city_missing": int(frame.city.isna().sum()),
        "work_places_available": int(frame.work_places.notna().sum()) if "work_places" in frame else 0,
        "declared_work_places": int(frame.work_places.sum()) if "work_places" in frame else None,
    }
