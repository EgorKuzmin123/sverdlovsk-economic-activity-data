"""Офлайн-тесты слоя Analyze (``analyzers.py``).

Тесты не обращаются к сети: геокодер работает в режиме ``enabled=False`` либо
читает заранее подготовленный JSON-кэш при нулевом лимите запросов.
Проверяются Haversine, извлечение города, верификация банков по ЦБ,
пространственное связывание и статистика (включая пустые данные).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analyzers as A  # noqa: E402  (импорт после настройки sys.path)
from config import BANK_VERIFY_MIN_SCORE, MATCH_MAX_DISTANCE_KM, SVERDLOVSK  # noqa: E402
from schemas import (  # noqa: E402
    BankSchema,
    MatchedVacancySchema,
    OBJECT_TYPES,
    StatisticsSchema,
)

#: Опорная точка — центр Екатеринбурга.
EKB_LAT, EKB_LON = 56.8389, 60.6057
#: 1 градус широты ≈ 111.32 км, поэтому 50 м ≈ 0.000449 градуса.
_METERS_PER_DEGREE = 111_320.0


def _offset_lat(lat: float, meters: float) -> float:
    """Сдвинуть широту на ``meters`` метров (для синтетических объектов)."""
    return lat + meters / _METERS_PER_DEGREE


def _vacancies_frame() -> pd.DataFrame:
    """50 синтетических вакансий для статистики (5 профессий, 3 города)."""
    cities = ["Екатеринбург", "Нижний Тагил", "Каменск-Уральский"]
    categories = [
        "Торговля и продажи",
        "Промышленность и производство",
        "Здравоохранение и социальное обеспечение",
    ]
    jobs = ["Продавец", "Слесарь", "Врач", "Кассир", "Инженер"]
    employers = ["ООО Ромашка", "ООО Лютик", "ПАО Завод"]
    count = 50
    return pd.DataFrame(
        {
            "id": [f"v{index}" for index in range(count)],
            "job_name": [jobs[index % 5] for index in range(count)],
            "employer_name": [employers[index % 3] for index in range(count)],
            "salary_min": [30_000 + index * 1_000 for index in range(count)],
            "salary_max": [40_000 + index * 1_000 for index in range(count)],
            "city": [cities[index % 3] for index in range(count)],
            "category": [categories[index % 3] for index in range(count)],
            "education": ["Высшее" if index % 2 else "Среднее" for index in range(count)],
            "experience": [[0, 1, 3, 6, 10][index % 5] for index in range(count)],
            "lat": [EKB_LAT + index * 0.001 for index in range(count)],
            "lon": [EKB_LON] * count,
        }
    )


def _infrastructure_frame() -> pd.DataFrame:
    """5 объектов всех типов; первый объект — рядом с частью вакансий."""
    return pd.DataFrame(
        {
            "name": [f"Объект {index}" for index in range(5)],
            "lat": [EKB_LAT] + [EKB_LAT + 0.05 * index for index in range(1, 5)],
            "lon": [EKB_LON] * 5,
            "address": [
                "Екатеринбург, ул. Ленина, 1",
                "Нижний Тагил, ул. Мира, 2",
                "Каменск-Уральский, ул. Кирова, 3",
                "Екатеринбург, ул. Гагарина, 4",
                "Нижний Тагил, ул. Строителей, 5",
            ],
            "object_type": ["retail", "bank", "industry", "beauty", "atm"],
        }
    )


def _matched_frame(vacancies: pd.DataFrame) -> pd.DataFrame:
    """10 первых вакансий, привязанных к объекту «Объект 0» (retail)."""
    subset = vacancies.head(10)
    return pd.DataFrame(
        {
            "vacancy_id": subset["id"].tolist(),
            "vacancy_job": subset["job_name"].tolist(),
            "vacancy_employer": subset["employer_name"].tolist(),
            "vacancy_salary": (
                (subset["salary_min"] + subset["salary_max"]) / 2.0
            ).tolist(),
            "vacancy_city": subset["city"].tolist(),
            "vacancy_category": subset["category"].tolist(),
            "object_name": "Объект 0",
            "object_type": "retail",
            "object_lat": EKB_LAT,
            "object_lon": EKB_LON,
            "distance_km": 0.01,
        }
    )


# ---------------------------------------------------------------------------
# 1. Haversine
# ---------------------------------------------------------------------------
def test_haversine_known_pair() -> None:
    """Екатеринбург — Нижний Тагил: ~125 км (формула Haversine, R = 6371.0088)."""
    distance = A.haversine_km(56.8389, 60.6057, 57.9101, 59.9813)
    assert 118.0 <= distance <= 132.0, distance
    assert distance == pytest.approx(124.85, abs=1.0)
    # Симметрия и нулевое расстояние.
    reverse = A.haversine_km(57.9101, 59.9813, 56.8389, 60.6057)
    assert reverse == pytest.approx(distance, abs=1e-9)
    assert A.haversine_km(EKB_LAT, EKB_LON, EKB_LAT, EKB_LON) == pytest.approx(
        0.0, abs=1e-9
    )
    # ~50 м по широте.
    fifty_meters = A.haversine_km(EKB_LAT, EKB_LON, _offset_lat(EKB_LAT, 50.0), EKB_LON)
    assert fifty_meters == pytest.approx(0.05, abs=0.005)


# ---------------------------------------------------------------------------
# 2. Извлечение города
# ---------------------------------------------------------------------------
def test_extract_city_aliases_and_fallback(tmp_path: Path) -> None:
    """Город извлекается по алиасам региона, есть фолбэк «г. <Слово>»."""
    geocoder = A.GeocoderModule(
        SVERDLOVSK, enabled=False, cache_file=tmp_path / "nominatim_cache.json"
    )
    assert (
        geocoder.extract_city("Свердловская область, г Нижний Тагил, ул. Ленина, 1")
        == "Нижний Тагил"
    )
    assert geocoder.extract_city("г. Екатеринбург, ул. Мира, 1") == "Екатеринбург"
    assert geocoder.extract_city("в Нижнем Тагиле, ул. Ленина") == "Нижний Тагил"
    assert geocoder.extract_city("Каменск-Уральский, ул. Кирова") == "Каменск-Уральский"
    assert geocoder.extract_city("Берёзовский, ул. Мира") == "Берёзовский"
    # Город вне профиля: срабатывает регулярка и сохраняется исходное написание.
    assert geocoder.extract_city("г. Катайск, ул. Мира") == "Катайск"
    # Нет города — None.
    assert geocoder.extract_city("Москва, Тверская, 1") is None
    assert geocoder.extract_city(None) is None
    assert geocoder.extract_city("") is None


# ---------------------------------------------------------------------------
# 3. Геокодер: заглушка и лимит запросов
# ---------------------------------------------------------------------------
def test_geocoder_disabled_and_request_limit(tmp_path: Path) -> None:
    """``enabled=False`` и исчерпанный лимит не делают сетевых запросов."""
    cache_file = tmp_path / "cache.json"
    disabled = A.GeocoderModule(SVERDLOVSK, enabled=False, cache_file=cache_file)
    assert disabled.geocode("Екатеринбург, проспект Ленина, 1") is None
    assert disabled.reverse_geocode(EKB_LAT, EKB_LON) is None
    assert disabled.requests_made == 0

    limited = A.GeocoderModule(
        SVERDLOVSK,
        enabled=True,
        max_requests=0,
        cache_file=tmp_path / "limited_cache.json",
    )
    assert limited.geocode("Екатеринбург, проспект Ленина, 1") is None
    assert limited.requests_made == 0  # лимит исчерпан ещё до запроса

    # Placeholder-контакт в User-Agent заблокирован Nominatim (403) — подменяется.
    sanitized = A.GeocoderModule(
        SVERDLOVSK, enabled=False, user_agent="My-ETL/1.0 (contact: a@example.com)"
    )
    assert "example.com" not in sanitized.user_agent
    # Явный корректный User-Agent сохраняется без изменений.
    explicit = A.GeocoderModule(SVERDLOVSK, enabled=False, user_agent="My-ETL/2.0")
    assert explicit.user_agent == "My-ETL/2.0"


# ---------------------------------------------------------------------------
# 4. Геокодер: попадание в кэш без сети
# ---------------------------------------------------------------------------
def test_geocoder_cache_hit_without_network(tmp_path: Path) -> None:
    """Ранее закэшированный адрес возвращается без сетевого запроса."""
    cache_file = tmp_path / "cache.json"
    cache_file.write_text(
        json.dumps(
            {
                "q:екатеринбург проспект ленина 1": [EKB_LAT, EKB_LON],
                "r:56.83890,60.60570": "Екатеринбург, проспект Ленина, 1",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    geocoder = A.GeocoderModule(
        SVERDLOVSK,
        enabled=True,
        max_requests=0,
        cache_file=cache_file,
    )
    point = geocoder.geocode("Екатеринбург, проспект Ленина, 1")
    assert point == pytest.approx((EKB_LAT, EKB_LON))
    assert (
        geocoder.reverse_geocode(EKB_LAT, EKB_LON)
        == "Екатеринбург, проспект Ленина, 1"
    )
    assert geocoder.requests_made == 0


# ---------------------------------------------------------------------------
# 5. Верификация банков по справочнику ЦБ
# ---------------------------------------------------------------------------
def test_bank_verification_brands(caplog: pytest.LogCaptureFixture) -> None:
    """Брендовые названия OSM сопоставляются с ЦБ, пустой справочник — WARNING."""
    cbr = A.BankAnalyzer(
        [
            "СБЕРБАНК РОССИИ",
            "БАНК ВТБ",
            "АЛЬФА-БАНК",
            "ТРАСТ",
            "РАЙФФАЙЗЕНБАНК",
        ]
    )
    banks = pd.DataFrame(
        {
            "name": ["Сбербанк", "ВТБ", "Альфа-Банк", "Банк Траст", "Сбер", "РКБ"],
            "lat": [56.83, 56.84, 56.85, 56.86, 56.87, 56.88],
            "lon": [60.60, 60.61, 60.62, 60.63, 60.64, 60.65],
            "address": ["a"] * 6,
            "object_type": ["bank"] * 6,
            "amenity": ["bank"] * 6,
        }
    )
    result = cbr.analyze(banks)

    # Контракт схемы банка соблюдён.
    validated = BankSchema.validate(result)
    assert list(validated["verified"]) == [True, True, True, True, True, False]

    expected_names = [
        "СБЕРБАНК РОССИИ",
        "БАНК ВТБ",
        "АЛЬФА-БАНК",
        "ТРАСТ",
        "СБЕРБАНК РОССИИ",
        None,
    ]
    assert result["cbr_name"].tolist() == expected_names
    scores = result["match_score"].to_numpy(dtype=float)
    assert np.all((scores >= 0.0) & (scores <= 1.0))
    assert np.all(scores[:5] >= BANK_VERIFY_MIN_SCORE)
    assert scores[5] == 0.0
    # Исходная таблица не мутирована.
    assert "verified" not in banks.columns

    # Справочник в виде DataFrame с колонкой short_name тоже поддерживается.
    cbr_frame = pd.DataFrame({"short_name": ["СБЕРБАНК РОССИИ", "БАНК ВТБ"]})
    from_frame = A.BankAnalyzer(cbr_frame=cbr_frame).analyze(banks.head(2))
    assert from_frame["verified"].tolist() == [True, True]

    # Без справочника ЦБ все банки остаются неподтверждёнными (WARNING).
    with caplog.at_level("WARNING", logger="analyzers"):
        empty_reference = A.BankAnalyzer([]).analyze(banks.head(2))
    assert list(empty_reference["verified"]) == [False, False]
    assert empty_reference["cbr_name"].isna().all()
    assert empty_reference["match_score"].tolist() == [0.0, 0.0]
    assert "справочник цб" in caplog.text.casefold()
    BankSchema.validate(empty_reference)


# ---------------------------------------------------------------------------
# 6. MatchingAnalyzer: пороги близости и бонус за название
# ---------------------------------------------------------------------------
def test_matching_proximity_thresholds() -> None:
    """50 м — связывается, 1 км — нет; производство на 300 м — связывается."""
    vacancies = pd.DataFrame(
        {
            "id": ["near", "far"],
            "job_name": ["Продавец", "Продавец"],
            "employer_name": ["ООО Ромашка", "ООО Ромашка"],
            "address": ["Екатеринбург, Ленина, 1"] * 2,
            "salary_min": [40_000.0, 50_000.0],
            "salary_max": [50_000.0, 60_000.0],
            "city": ["Екатеринбург", "Екатеринбург"],
            "category": ["Торговля и продажи", "Торговля и продажи"],
            "lat": [EKB_LAT, _offset_lat(EKB_LAT, 1_000.0)],
            "lon": [EKB_LON, EKB_LON],
        }
    )
    infrastructure = pd.DataFrame(
        {
            "name": ["Магазин Ромашка", "Завод Ромашка"],
            "lat": [_offset_lat(EKB_LAT, 50.0), _offset_lat(EKB_LAT, 300.0)],
            "lon": [EKB_LON, EKB_LON],
            "address": ["Екатеринбург, ул. Ленина, 1", "Екатеринбург, ул. Заводская, 2"],
            "object_type": ["retail", "industry"],
        }
    )
    analyzer = A.MatchingAnalyzer()
    result = analyzer.analyze(
        {"vacancies": vacancies, "infrastructure": infrastructure}
    )

    MatchedVacancySchema.validate(result)
    retail_links = result[result["object_type"] == "retail"]
    industry_links = result[result["object_type"] == "industry"]
    # Вакансия в 50 м от магазина связана, в 1 км — нет.
    assert retail_links["vacancy_id"].tolist() == ["near"]
    assert retail_links["distance_km"].iloc[0] == pytest.approx(0.05, abs=0.01)
    # Производство на 300 м связано (порог industry = 0.5 км).
    assert industry_links["vacancy_id"].tolist() == ["near"]
    assert industry_links["distance_km"].iloc[0] == pytest.approx(0.30, abs=0.02)
    assert "far" not in set(result["vacancy_id"])
    # Зарплата — среднее границ.
    assert retail_links["vacancy_salary"].iloc[0] == pytest.approx(45_000.0)
    assert analyzer.last_stats["vacancies_without_coordinates"] == 0

    # Бонус за совпадение названия побеждает при разнице расстояний ~20 м.
    name_vacancies = pd.DataFrame(
        {
            "id": ["v-name"],
            "job_name": ["Продавец"],
            "employer_name": ["ООО Продмаг"],
            "address": ["Екатеринбург, Ленина, 1"],
            "lat": [EKB_LAT],
            "lon": [EKB_LON],
            "city": ["Екатеринбург"],
            "category": ["Торговля и продажи"],
        }
    )
    name_infrastructure = pd.DataFrame(
        {
            "name": ["Продмаг", "Ларёк"],
            "lat": [_offset_lat(EKB_LAT, 100.0), _offset_lat(EKB_LAT, 80.0)],
            "lon": [EKB_LON, EKB_LON],
            "address": ["a", "b"],
            "object_type": ["retail", "retail"],
        }
    )
    single = A.MatchingAnalyzer(max_objects_per_vacancy=1).analyze(
        {"vacancies": name_vacancies, "infrastructure": name_infrastructure}
    )
    # 100 м с совпадением названия (0.1 - 0.025 = 0.075) лучше 80 м без него.
    assert single["object_name"].tolist() == ["Продмаг"]


# ---------------------------------------------------------------------------
# 8. MatchingAnalyzer: формат ВКР и пустой вход
# ---------------------------------------------------------------------------
def test_matching_split_payload_and_empty() -> None:
    """Payload вида {banks, industries, ...} разбирается по типам; пусто → empty."""
    vacations = pd.DataFrame(
        {
            "id": ["v1"],
            "job_name": ["Кассир"],
            "employer_name": ["ПАО Сбербанк"],
            "address": ["Екатеринбург, Ленина, 1"],
            "lat": [EKB_LAT],
            "lon": [EKB_LON],
            "city": ["Екатеринбург"],
            "category": ["Финансы и страхование"],
        }
    )
    banks = pd.DataFrame(
        {
            "name": ["Сбербанк"],
            "lat": [EKB_LAT],
            "lon": [EKB_LON],
            "address": ["a"],
            "object_type": ["bank"],
            "amenity": ["bank"],
        }
    )
    retail = pd.DataFrame(
        {
            "name": ["Пятёрочка"],
            "lat": [EKB_LAT],
            "lon": [EKB_LON],
            "address": ["b"],
        }
    )
    analyzer = A.MatchingAnalyzer()
    result = analyzer.analyze(
        {"vacancies": vacations, "banks": banks, "retail": retail}
    )
    assert set(result["object_type"]) == {"bank"}
    assert set(analyzer.candidates["object_type"]) == {"bank", "retail"}
    assert set(result["vacancy_id"]) == {"v1"}
    MatchedVacancySchema.validate(result)

    empty = analyzer.analyze({})
    assert empty.empty
    assert list(empty.columns) == MatchedVacancySchema.column_names()
    MatchedVacancySchema.validate(empty)
    assert analyzer.last_stats["matched_links"] == 0


# ---------------------------------------------------------------------------
# 9. StatisticsAnalyzer: summary и агрегаты на 50 вакансиях
# ---------------------------------------------------------------------------
def test_statistics_summary_and_aggregates() -> None:
    """Summary и таблицы агрегатов считаются корректно на 50 вакансиях."""
    vacancies = _vacancies_frame()
    matched = _matched_frame(vacancies)
    MatchedVacancySchema.validate(matched)
    statistics = A.StatisticsAnalyzer().analyze(
        {
            "vacancies": vacancies,
            "matched": matched,
            "infrastructure": _infrastructure_frame(),
        }
    )

    assert set(statistics) == {
        "summary",
        "by_category",
        "top_professions",
        "top_employers",
        "by_city",
        "by_experience",
        "by_education",
        "salary_stats",
        "infrastructure_counts",
        "objects",
        "object_professions",
        "matched_by_type",
    }
    summary = statistics["summary"]
    # Первые пять ключей проходят StatisticsSchema.validate_summary.
    StatisticsSchema.validate_summary(summary)
    assert summary["total_vacancies"] == 50
    assert summary["unique_professions"] == 5
    assert summary["unique_employers"] == 3
    assert summary["avg_salary_total"] == pytest.approx(59_500.0)
    assert summary["median_salary_total"] == pytest.approx(59_500.0)
    assert summary["total_infrastructure"] == 5
    assert summary["total_matched"] == 10
    assert summary["avg_matched_salary"] == pytest.approx(39_500.0)
    assert summary["coverage_pct"] == pytest.approx(20.0)
    assert summary["salary_median_iqr"] == pytest.approx(24_500.0)

    by_category = statistics["by_category"]
    assert list(by_category.columns) == [
        "category",
        "count",
        "share_pct",
        "avg_salary",
        "median_salary",
    ]
    assert int(by_category["count"].sum()) == 50
    assert by_category["share_pct"].sum() == pytest.approx(100.0, abs=0.1)
    assert by_category["count"].is_monotonic_decreasing

    by_city = statistics["by_city"]
    assert list(by_city.columns) == ["city", "count", "avg_salary", "share_pct"]
    assert int(by_city["count"].sum()) == 50
    assert set(by_city["city"]) == {
        "Екатеринбург",
        "Нижний Тагил",
        "Каменск-Уральский",
    }

    assert list(statistics["top_professions"].columns) == [
        "job_name",
        "count",
        "avg_salary",
    ]
    assert len(statistics["top_professions"]) == 5  # 5 профессий из 50 вакансий
    assert len(statistics["top_employers"]) == 3
    assert list(statistics["by_education"].columns) == [
        "education",
        "count",
        "avg_salary",
    ]

    salary_stats = statistics["salary_stats"]
    assert salary_stats["count"] == 50
    assert salary_stats["missing"] == 0
    assert salary_stats["mean"] == pytest.approx(59_500.0)
    assert salary_stats["median"] == pytest.approx(59_500.0)
    assert salary_stats["min"] == pytest.approx(35_000.0)
    assert salary_stats["max"] == pytest.approx(84_000.0)
    assert salary_stats["p25"] < salary_stats["median"] < salary_stats["p75"]

    # Метки опыта строго из оговорённого набора; 3 и 6 лет попадают в «3-6 лет».
    by_experience = statistics["by_experience"]
    assert list(by_experience["experience_label"]) == [
        "Без опыта (0)",
        "1-3 года",
        "3-6 лет",
        "Более 6 лет",
    ]
    assert by_experience["count"].tolist() == [10, 20, 10, 10]

    matched_by_type = statistics["matched_by_type"]
    assert list(matched_by_type.columns) == ["object_type", "count", "avg_salary"]
    assert matched_by_type["object_type"].tolist() == ["retail"]
    assert int(matched_by_type["count"].iloc[0]) == 10

    object_professions = statistics["object_professions"]
    assert list(object_professions.columns) == [
        "object_type",
        "category",
        "count",
        "avg_salary",
    ]
    assert int(object_professions["count"].sum()) == 10


# ---------------------------------------------------------------------------
# 10. StatisticsAnalyzer: объекты (вся инфраструктура и только связанные)
# ---------------------------------------------------------------------------
def test_statistics_objects_and_matched_only() -> None:
    """С инфраструктурой возвращаются все объекты, без неё — только связанные."""
    vacancies = _vacancies_frame()
    matched = _matched_frame(vacancies)
    infrastructure = _infrastructure_frame()
    statistics = A.StatisticsAnalyzer().analyze(
        {"vacancies": vacancies, "matched": matched, "infrastructure": infrastructure}
    )

    objects = statistics["objects"]
    assert list(objects.columns) == [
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
    assert len(objects) == len(infrastructure)  # все объекты, а не только связанные
    linked = objects[objects["vacancy_count"] > 0]
    unlinked = objects[objects["vacancy_count"] == 0]
    assert len(linked) == 1 and linked["object_name"].iloc[0] == "Объект 0"
    assert int(linked["vacancy_count"].iloc[0]) == 10
    assert linked["professions"].iloc[0]  # топ-3 профессии непусты
    assert len(linked["professions"].iloc[0].split(",")) == 3
    assert len(unlinked) == 4
    assert unlinked["vacancy_count"].tolist() == [0, 0, 0, 0]
    assert unlinked["avg_salary"].isna().all()
    assert (unlinked["professions"] == "").all()
    # Город объектов восстановлен из адреса.
    assert set(objects["city"].dropna()) == {
        "Екатеринбург",
        "Нижний Тагил",
        "Каменск-Уральский",
    }

    counts = statistics["infrastructure_counts"]
    assert list(counts.columns) == ["object_type", "count"]
    assert counts["object_type"].tolist() == list(OBJECT_TYPES)
    assert counts["count"].tolist() == [1, 1, 1, 1, 1]

    # Без инфраструктуры objects строится только по matched-объектам.
    matched_only = A.StatisticsAnalyzer().analyze(
        {"vacancies": vacancies, "matched": matched}
    )
    assert len(matched_only["objects"]) == 1
    assert matched_only["objects"]["object_name"].iloc[0] == "Объект 0"
    assert matched_only["objects"]["city"].iloc[0] == "Екатеринбург"
    assert matched_only["objects"].iloc[0]["vacancy_count"] == 10


# ---------------------------------------------------------------------------
# 11. StatisticsAnalyzer: пустые данные
# ---------------------------------------------------------------------------
def test_statistics_empty_payload() -> None:
    """Пустой вход даёт корректные пустые таблицы и summary с нулями/NaN."""
    statistics = A.StatisticsAnalyzer().analyze({})
    expected_columns = {
        "by_category": ["category", "count", "share_pct", "avg_salary", "median_salary"],
        "top_professions": ["job_name", "count", "avg_salary"],
        "top_employers": ["employer_name", "count", "avg_salary"],
        "by_city": ["city", "count", "avg_salary", "share_pct"],
        "by_experience": ["experience_label", "count", "avg_salary"],
        "by_education": ["education", "count", "avg_salary"],
        "infrastructure_counts": ["object_type", "count"],
        "objects": [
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
        ],
        "object_professions": ["object_type", "category", "count", "avg_salary"],
        "matched_by_type": ["object_type", "count", "avg_salary"],
    }
    for key, columns in expected_columns.items():
        assert list(statistics[key].columns) == columns, key
        assert statistics[key].empty, key

    summary = statistics["summary"]
    assert summary["total_vacancies"] == 0
    assert summary["unique_professions"] == 0
    assert summary["unique_employers"] == 0
    assert np.isnan(summary["avg_salary_total"])
    assert np.isnan(summary["median_salary_total"])
    assert summary["total_infrastructure"] == 0
    assert summary["total_matched"] == 0
    assert summary["coverage_pct"] == 0.0
    StatisticsSchema.validate_summary(summary)
    assert statistics["salary_stats"]["count"] == 0
    assert statistics["salary_stats"]["missing"] == 0


# ---------------------------------------------------------------------------
# 12. StatisticsAnalyzer: вакансии без зарплат и границы опыта
# ---------------------------------------------------------------------------
def test_statistics_salary_missing_and_experience_edges() -> None:
    """Вакансии без зарплаты не искажают статистику; опыт классифицируется."""
    vacancies = pd.DataFrame(
        {
            "id": ["v1", "v2", "v3", "v4", "v5"],
            "job_name": ["Врач", "Врач", "Слесарь", "Слесарь", "Кассир"],
            "employer_name": ["ООО А", "ООО А", "ООО Б", "ООО Б", "ООО В"],
            "salary_min": [40_000.0, np.nan, 60_000.0, np.nan, np.nan],
            "salary_max": [50_000.0, np.nan, np.nan, 80_000.0, np.nan],
            "city": ["Екатеринбург"] * 5,
            "category": ["Здравоохранение"] * 2 + ["Промышленность"] * 2 + ["Торговля"],
            "experience": [0.0, 0.5, 3.0, 6.0, 10.0],
            "education": ["Высшее", "Высшее", "Среднее", "Среднее", "Среднее"],
        }
    )
    statistics = A.StatisticsAnalyzer().analyze({"vacancies": vacancies})
    salary_stats = statistics["salary_stats"]
    assert salary_stats["count"] == 3  # три вакансии с зарплатой
    assert salary_stats["missing"] == 2
    assert salary_stats["mean"] == pytest.approx((45_000 + 60_000 + 80_000) / 3)
    # Одна граница зарплаты используется как оценка вакансии.
    assert salary_stats["max"] == pytest.approx(80_000.0)
    assert statistics["summary"]["total_vacancies"] == 5
    assert statistics["summary"]["coverage_pct"] == 0.0
    # 0 → «Без опыта», 0.5 и 3 → «1-3 года», 6 → «3-6 лет», 10 → «Более 6».
    by_experience = statistics["by_experience"]
    labels = dict(
        zip(by_experience["experience_label"], by_experience["count"], strict=True)
    )
    assert labels == {
        "Без опыта (0)": 1,
        "1-3 года": 2,
        "3-6 лет": 1,
        "Более 6 лет": 1,
    }
    # Текстовые пропуски заменены заглушками, а не NaN.
    assert not statistics["by_city"]["city"].isna().any()
    assert statistics["top_professions"]["job_name"].tolist()


# ---------------------------------------------------------------------------
# Дополнительно: контракт базового класса и констант порогов
# ---------------------------------------------------------------------------
def test_contracts_and_thresholds() -> None:
    """Публичный контракт: ABC, пороги расстояний, константы конфигурации."""
    import inspect

    assert inspect.isabstract(A.BaseAnalyzer)
    for cls in (A.BankAnalyzer, A.MatchingAnalyzer, A.StatisticsAnalyzer):
        assert issubclass(cls, A.BaseAnalyzer)
        assert callable(cls.analyze)
    assert MATCH_MAX_DISTANCE_KM["industry"] == pytest.approx(0.5)
    assert MATCH_MAX_DISTANCE_KM["retail"] == pytest.approx(0.1)
    analyzer = A.MatchingAnalyzer(max_distance={"retail": 0.25})
    assert analyzer.max_distance["retail"] == pytest.approx(0.25)
    assert analyzer.max_distance["industry"] == pytest.approx(0.5)
    # Публичные имена методов геокодера, которыми пользуются parsers/main.
    for method in ("geocode", "reverse_geocode", "extract_city", "save_cache"):
        assert callable(getattr(A.GeocoderModule, method))
    assert isinstance(A.GeocoderModule.requests_made, property)
