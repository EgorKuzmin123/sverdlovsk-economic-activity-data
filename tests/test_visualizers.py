"""Тесты слоя Visualize (``visualizers.py``).

Проверяется контракт классов, генерация всех 16 PNG-графиков с каноническими
именами, построение интерактивной карты Folium, а также устойчивость к пустым
и «грязным» данным: пайплайн не должен падать, а визуализатор обязан вернуть
пути к файлам-заглушкам.

Запуск из корня проекта::

    python -m pytest tests/test_visualizers.py -q
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt  # noqa: E402

from config import OSM_CATEGORY_TITLES, OSM_LAYER_ORDER, SVERDLOVSK  # noqa: E402
from schemas import (  # noqa: E402
    InfrastructureSchema,
    MatchedVacancySchema,
    VacancySchema,
)
from visualizers import (  # noqa: E402
    CHART_FILENAMES,
    BaseVisualizer,
    ChartVisualizer,
    MapVisualizer,
)

#: Ожидаемый список файлов графиков (фиксируется постановкой и документацией).
EXPECTED_CHART_FILES: tuple[str, ...] = (
    "01_profession_categories_pie.png",
    "02_avg_salary_by_category.png",
    "03_top15_professions.png",
    "04_top15_employers.png",
    "05_banks_vs_atms.png",
    "06_infrastructure_by_type.png",
    "07_salary_distribution_hist.png",
    "08_vacancies_by_city.png",
    "09_avg_salary_by_city.png",
    "10_categories_by_object_type.png",
    "11_top20_objects_by_vacancies.png",
    "12_top20_objects_by_salary.png",
    "13_experience_requirements.png",
    "14_education_requirements.png",
    "15_salary_by_category_boxplot.png",
    "16_matched_by_object_type.png",
)

#: Минимальный размер содержательного рисунка (заглушка может быть меньше).
MIN_CHART_BYTES: int = 5 * 1024
#: Минимальный размер HTML-карты Folium.
MIN_MAP_BYTES: int = 50 * 1024

_CATEGORIES: tuple[str, ...] = (
    "Производство",
    "Торговля",
    "ИТ и связь",
    "Здравоохранение",
    "Образование, наука",
    "Транспорт",
    "Строительство",
    "ЖКХ, эксплуатация",
    "Металлургия",
)
_JOB_NAMES: tuple[str, ...] = (
    "Сталевар",
    "Продавец-кассир",
    "Врач-терапевт",
    "Программист",
    "Сварщик",
    "Бухгалтер",
    "Водитель",
    "Электромонтёр",
    "Учитель",
    "Медсестра",
    "Менеджер по продажам",
    "Инженер-технолог",
    "Токарь",
    "Охранник",
    "Повар",
    "Кладовщик",
    "Слесарь",
    "Кассир",
)
_EDUCATIONS: tuple[str, ...] = (
    "Высшее",
    "Среднее профессиональное",
    "Среднее",
    "Не указано",
)
_EXPERIENCE_ORDER: tuple[str, ...] = (
    "Без опыта (0)",
    "1-3 года",
    "3-6 лет",
    "Более 6 лет",
)
_OBJECTS_COLUMNS: tuple[str, ...] = (
    "object_name",
    "object_type",
    "city",
    "lat",
    "lon",
    "vacancy_count",
    "avg_salary",
    "median_salary",
    "professions",
)

_UNICODE_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")


# ---------------------------------------------------------------------------
# Синтетический контекст
# ---------------------------------------------------------------------------
def _experience_label(value: Any) -> str:
    """Преобразовать числовой опыт в метку, как это делает анализатор."""
    number = float(value)
    if number <= 0.0:
        return "Без опыта (0)"
    if number < 3.0:
        return "1-3 года"
    if number < 6.0:
        return "3-6 лет"
    return "Более 6 лет"


def _build_context(
    seed: int = 42,
    vacancy_count: int = 100,
    matched_count: int = 50,
) -> dict[str, Any]:
    """Построить полностью заполненный синтетический контекст пайплайна.

    100 вакансий, 20 объектов инфраструктуры (по 4 на каждый тип),
    50 связок «вакансия ↔ объект» и все 12 агрегатов статистики.
    """
    region = SVERDLOVSK
    rng = np.random.default_rng(seed)
    cities = list(region.city_coords)[:20]

    vacancy_rows: list[dict[str, Any]] = []
    for index in range(vacancy_count):
        city = cities[index % len(cities)]
        base_lat, base_lon = region.city_coords[city]
        salary_min = float(rng.integers(30, 130) * 1_000)
        salary_max = salary_min + float(rng.integers(0, 50) * 1_000)
        vacancy_rows.append(
            {
                "id": f"v{index:04d}",
                "job_name": _JOB_NAMES[index % len(_JOB_NAMES)],
                "salary_min": salary_min,
                "salary_max": salary_max,
                "experience": float(rng.choice([0.0, 0.5, 1.5, 3.5, 7.0])),
                "education": _EDUCATIONS[index % len(_EDUCATIONS)],
                "employer_name": f"ООО «Работодатель {index % 18 + 1:02d}»",
                "address": f"{city}, ул. Тестовая, д. {index + 1}",
                "category": _CATEGORIES[index % len(_CATEGORIES)],
                "lat": base_lat + float(rng.normal(0.0, 0.01)),
                "lon": base_lon + float(rng.normal(0.0, 0.01)),
                "source_date": "2026-10-01",
                "city": city,
            }
        )
    vacancies = VacancySchema.validate(pd.DataFrame(vacancy_rows))

    infrastructure_rows: list[dict[str, Any]] = []
    object_index = 0
    for object_type in OSM_LAYER_ORDER:
        for _ in range(4):
            city = cities[object_index % len(cities)]
            base_lat, base_lon = region.city_coords[city]
            object_index += 1
            infrastructure_rows.append(
                {
                    "name": f"{OSM_CATEGORY_TITLES[object_type]} №{object_index}",
                    "lat": base_lat + float(rng.normal(0.0, 0.008)),
                    "lon": base_lon + float(rng.normal(0.0, 0.008)),
                    "address": f"{city}, ул. Промышленная, д. {object_index}",
                    "object_type": object_type,
                }
            )
    infrastructure = InfrastructureSchema.validate(pd.DataFrame(infrastructure_rows))

    salary = (vacancies["salary_min"] + vacancies["salary_max"]) / 2.0
    matched_rows: list[dict[str, Any]] = []
    matched_types = [kind for kind in OSM_LAYER_ORDER for _ in range(matched_count // 5)]
    candidates = {
        kind: infrastructure[infrastructure["object_type"] == kind].reset_index(drop=True)
        for kind in OSM_LAYER_ORDER
    }
    for index, object_type in enumerate(matched_types):
        vacancy = vacancies.iloc[index % len(vacancies)]
        objects = candidates[object_type]
        target = objects.iloc[index % len(objects)]
        matched_rows.append(
            {
                "vacancy_id": vacancy["id"],
                "vacancy_job": vacancy["job_name"],
                "vacancy_employer": vacancy["employer_name"],
                "vacancy_salary": float(salary.iloc[index % len(salary)]),
                "vacancy_city": vacancy["city"],
                "vacancy_category": vacancy["category"],
                "object_name": target["name"],
                "object_type": object_type,
                "object_lat": float(target["lat"]),
                "object_lon": float(target["lon"]),
                "distance_km": float(rng.uniform(0.01, 0.5)),
            }
        )
    matched = MatchedVacancySchema.validate(pd.DataFrame(matched_rows))

    return {
        "region": region,
        "vacancies": vacancies,
        "infrastructure": infrastructure,
        "matched": matched,
        "stats": _build_stats(vacancies, infrastructure, matched),
    }


def _build_stats(
    vacancies: pd.DataFrame,
    infrastructure: pd.DataFrame,
    matched: pd.DataFrame,
) -> dict[str, Any]:
    """Рассчитать агрегаты статистики в формате ``StatisticsAnalyzer``."""
    total = len(vacancies)
    prepared = vacancies.copy()
    prepared["salary"] = (
        pd.to_numeric(prepared["salary_min"], errors="coerce")
        + pd.to_numeric(prepared["salary_max"], errors="coerce")
    ) / 2.0
    salaries = prepared["salary"].astype(float)

    by_category = (
        prepared.groupby("category", dropna=False)
        .agg(
            count=("id", "size"),
            avg_salary=("salary", "mean"),
            median_salary=("salary", "median"),
        )
        .reset_index()
    )
    by_category["share_pct"] = by_category["count"] / max(total, 1) * 100.0
    by_category["count"] = by_category["count"].astype("int64")
    by_category = by_category.sort_values("count", ascending=False)[
        ["category", "count", "share_pct", "avg_salary", "median_salary"]
    ].reset_index(drop=True)

    top_professions = (
        prepared.groupby("job_name", dropna=False)
        .agg(count=("id", "size"), avg_salary=("salary", "mean"))
        .reset_index()
        .sort_values(["count", "job_name"], ascending=[False, True])
        .head(15)[["job_name", "count", "avg_salary"]]
        .reset_index(drop=True)
    )
    top_employers = (
        prepared.groupby("employer_name", dropna=False)
        .agg(count=("id", "size"), avg_salary=("salary", "mean"))
        .reset_index()
        .sort_values(["count", "employer_name"], ascending=[False, True])
        .head(15)[["employer_name", "count", "avg_salary"]]
        .reset_index(drop=True)
    )
    by_city = (
        prepared.groupby("city", dropna=False)
        .agg(count=("id", "size"), avg_salary=("salary", "mean"))
        .reset_index()
    )
    by_city["share_pct"] = by_city["count"] / max(total, 1) * 100.0
    by_city["count"] = by_city["count"].astype("int64")
    by_city = by_city.sort_values("count", ascending=False)[
        ["city", "count", "avg_salary", "share_pct"]
    ].reset_index(drop=True)

    experiences = prepared["experience"].map(_experience_label)
    by_experience = (
        prepared.assign(experience_label=experiences)
        .groupby("experience_label", dropna=False)
        .agg(count=("id", "size"), avg_salary=("salary", "mean"))
        .reindex([label for label in _EXPERIENCE_ORDER if label in set(experiences)])
        .reset_index()
    )
    by_experience["count"] = by_experience["count"].astype("int64")

    by_education = (
        prepared.groupby("education", dropna=False)
        .agg(count=("id", "size"), avg_salary=("salary", "mean"))
        .reset_index()
    )
    by_education["count"] = by_education["count"].astype("int64")

    salary_stats = {
        "count": int(salaries.notna().sum()),
        "mean": float(salaries.mean()),
        "median": float(salaries.median()),
        "p25": float(salaries.quantile(0.25)),
        "p75": float(salaries.quantile(0.75)),
        "min": float(salaries.min()),
        "max": float(salaries.max()),
        "missing": int(salaries.isna().sum()),
    }

    type_counts = infrastructure["object_type"].value_counts()
    infrastructure_counts = pd.DataFrame(
        {
            "object_type": [kind for kind in OSM_LAYER_ORDER if kind in type_counts.index],
            "count": [int(type_counts[kind]) for kind in OSM_LAYER_ORDER if kind in type_counts.index],
        }
    )
    infrastructure_counts["count"] = infrastructure_counts["count"].astype("int64")

    object_rows: list[dict[str, Any]] = []
    for record in infrastructure.to_dict("records"):
        related = matched[matched["object_name"] == record["name"]]
        object_rows.append(
            {
                "object_name": record["name"],
                "object_type": record["object_type"],
                "city": str(record["address"]).split(",")[0].strip(),
                "lat": float(record["lat"]),
                "lon": float(record["lon"]),
                "vacancy_count": int(related["vacancy_id"].nunique()) if len(related) else 0,
                "avg_salary": float(related["vacancy_salary"].mean()) if len(related) else np.nan,
                "median_salary": (
                    float(related["vacancy_salary"].median()) if len(related) else np.nan
                ),
                "professions": (
                    ", ".join(related["vacancy_job"].value_counts().head(3).index.tolist())
                    if len(related)
                    else ""
                ),
            }
        )
    objects = pd.DataFrame(object_rows, columns=list(_OBJECTS_COLUMNS))
    objects["vacancy_count"] = objects["vacancy_count"].astype("int64")
    objects = objects.sort_values(
        ["vacancy_count", "object_type", "object_name"],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    object_professions = (
        matched.groupby(["object_type", "vacancy_category"], dropna=False)
        .agg(count=("vacancy_id", "size"), avg_salary=("vacancy_salary", "mean"))
        .reset_index()
        .rename(columns={"vacancy_category": "category"})
    )
    object_professions["count"] = object_professions["count"].astype("int64")
    object_professions = object_professions[
        ["object_type", "category", "count", "avg_salary"]
    ].reset_index(drop=True)

    matched_by_type = (
        matched.groupby("object_type", dropna=False)
        .agg(count=("vacancy_id", "size"), avg_salary=("vacancy_salary", "mean"))
        .reset_index()[["object_type", "count", "avg_salary"]]
    )
    matched_by_type["count"] = matched_by_type["count"].astype("int64")

    summary = {
        "total_vacancies": total,
        "unique_professions": int(prepared["job_name"].nunique()),
        "unique_employers": int(prepared["employer_name"].nunique()),
        "avg_salary_total": float(salaries.mean()),
        "median_salary_total": float(salaries.median()),
        "total_infrastructure": int(len(infrastructure)),
        "total_matched": int(len(matched)),
        "avg_matched_salary": float(matched["vacancy_salary"].mean()),
        "coverage_pct": float(matched["vacancy_id"].nunique() / max(total, 1) * 100.0),
    }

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


def _empty_stats() -> dict[str, Any]:
    """Агрегаты для пустых данных (все ключи присутствуют)."""
    return {
        "summary": {
            "total_vacancies": 0,
            "unique_professions": 0,
            "unique_employers": 0,
            "avg_salary_total": float("nan"),
            "median_salary_total": float("nan"),
            "total_infrastructure": 0,
            "total_matched": 0,
            "avg_matched_salary": float("nan"),
            "coverage_pct": 0.0,
        },
        "by_category": pd.DataFrame(
            columns=["category", "count", "share_pct", "avg_salary", "median_salary"]
        ),
        "top_professions": pd.DataFrame(columns=["job_name", "count", "avg_salary"]),
        "top_employers": pd.DataFrame(
            columns=["employer_name", "count", "avg_salary"]
        ),
        "by_city": pd.DataFrame(columns=["city", "count", "avg_salary", "share_pct"]),
        "by_experience": pd.DataFrame(
            columns=["experience_label", "count", "avg_salary"]
        ),
        "by_education": pd.DataFrame(columns=["education", "count", "avg_salary"]),
        "salary_stats": {
            "count": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "p25": float("nan"),
            "p75": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "missing": 0,
        },
        "infrastructure_counts": pd.DataFrame(columns=["object_type", "count"]),
        "objects": pd.DataFrame(columns=list(_OBJECTS_COLUMNS)),
        "object_professions": pd.DataFrame(
            columns=["object_type", "category", "count", "avg_salary"]
        ),
        "matched_by_type": pd.DataFrame(
            columns=["object_type", "count", "avg_salary"]
        ),
    }


def _build_empty_context() -> dict[str, Any]:
    """Контекст без данных: пайплайн должен получить 16 заглушек и карту."""
    return {
        "region": SVERDLOVSK,
        "vacancies": VacancySchema.empty(),
        "infrastructure": InfrastructureSchema.empty(),
        "matched": MatchedVacancySchema.empty(),
        "stats": _empty_stats(),
    }


def _decode_map_text(path: Path) -> str:
    """Прочитать HTML карты, раскодировав ``\\uXXXX``-последовательности.

    Folium сериализует содержимое popup/tooltip и имена слоёв через JSON,
    поэтому кириллица внутри JavaScript может быть записана escape-кодами.
    Пользовательские HTML-блоки (заголовок, легенда) остаются в UTF-8.
    """
    raw = path.read_text(encoding="utf-8")
    return _UNICODE_ESCAPE.sub(lambda match: chr(int(match.group(1), 16)), raw)


def _stats_as_lists(stats: dict[str, Any]) -> dict[str, Any]:
    """Представить агрегаты списками словарей, как и обещает контракт."""
    converted: dict[str, Any] = {}
    for key, value in stats.items():
        converted[key] = (
            value.to_dict("records") if isinstance(value, pd.DataFrame) else value
        )
    return converted


# ---------------------------------------------------------------------------
# Фикстуры
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def synthetic_context() -> dict[str, Any]:
    """Полностью заполненный синтетический контекст."""
    return _build_context()


@pytest.fixture(scope="module")
def charts_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Отдельный каталог для PNG-графиков."""
    return tmp_path_factory.mktemp("charts")


@pytest.fixture(scope="module")
def chart_paths(charts_dir: Path, synthetic_context: dict[str, Any]) -> list[Path]:
    """Результат генерации 16 графиков (фикстура уровня модуля)."""
    return ChartVisualizer(charts_dir).visualize(synthetic_context)


@pytest.fixture(scope="module")
def map_path(
    tmp_path_factory: pytest.TempPathFactory,
    synthetic_context: dict[str, Any],
) -> Path:
    """Путь к сгенерированной интерактивной карте."""
    maps_dir = tmp_path_factory.mktemp("maps")
    return MapVisualizer(maps_dir).visualize(synthetic_context)


# ---------------------------------------------------------------------------
# Тесты контракта
# ---------------------------------------------------------------------------
def test_charts_contract_and_canonical_names() -> None:
    """CHARTS содержит идентификаторы 01..16, имена файлов — канонические."""
    assert ChartVisualizer.CHARTS == tuple(f"{index:02d}" for index in range(1, 17))
    assert len(CHART_FILENAMES) == 16
    assert tuple(CHART_FILENAMES.values()) == EXPECTED_CHART_FILES
    for chart_id, filename in CHART_FILENAMES.items():
        assert filename.startswith(f"{chart_id}_")
        assert filename.endswith(".png")


def test_visualizer_contract(tmp_path: Path) -> None:
    """Визуализаторы — наследники BaseVisualizer; каталог и логгер учитываются."""
    with pytest.raises(TypeError):
        BaseVisualizer(tmp_path / "abstract")  # type: ignore[abstract]

    logger = logging.getLogger("tests.visualizers")
    output_dir = tmp_path / "charts"
    visualizer = ChartVisualizer(output_dir, logger=logger)
    assert isinstance(visualizer, BaseVisualizer)
    assert visualizer.output_dir == output_dir
    assert output_dir.is_dir()
    assert visualizer.logger is logger

    map_visualizer = MapVisualizer(tmp_path / "maps")
    assert isinstance(map_visualizer, BaseVisualizer)
    assert (tmp_path / "maps").is_dir()


def test_chart_filename_lookup(tmp_path: Path) -> None:
    """chart_filename отдаёт каноническое имя и ругается на неизвестный id."""
    visualizer = ChartVisualizer(tmp_path)
    assert visualizer.chart_filename("01") == "01_profession_categories_pie.png"
    assert visualizer.chart_filename("16") == "16_matched_by_object_type.png"
    with pytest.raises(KeyError):
        visualizer.chart_filename("99")


# ---------------------------------------------------------------------------
# Тесты графиков
# ---------------------------------------------------------------------------
def test_all_16_charts_generated(chart_paths: list[Path], charts_dir: Path) -> None:
    """Все 16 PNG существуют, непустые и имеют канонические имена."""
    assert len(chart_paths) == 16
    expected_dir = Path(charts_dir).resolve()
    for path in chart_paths:
        assert path.parent.resolve() == expected_dir
        assert path.exists(), path
        assert path.suffix == ".png"
        assert path.stat().st_size > MIN_CHART_BYTES, (
            f"{path.name}: слишком маленький файл "
            f"({path.stat().st_size} байт)"
        )


def test_chart_order_matches_table_10(chart_paths: list[Path]) -> None:
    """Порядок возвращаемого списка совпадает с нумерацией 01..16."""
    assert [path.name for path in chart_paths] == list(EXPECTED_CHART_FILES)


def test_chart_paths_are_unique(chart_paths: list[Path]) -> None:
    """Имена файлов графиков уникальны (нет перезаписи)."""
    assert len({path.name for path in chart_paths}) == 16


def test_figures_are_closed(chart_paths: list[Path]) -> None:
    """После генерации не остаётся открытых фигур matplotlib (нет утечки)."""
    assert plt.get_fignums() == []


def test_stats_as_lists_supported(tmp_path: Path, synthetic_context: dict[str, Any]) -> None:
    """Агрегаты статистики могут приходить списками словарей, а не DataFrame."""
    context = dict(synthetic_context)
    context["stats"] = _stats_as_lists(synthetic_context["stats"])
    paths = ChartVisualizer(tmp_path / "charts").visualize(context)
    assert len(paths) == 16
    assert all(path.exists() and path.stat().st_size > MIN_CHART_BYTES for path in paths)


def test_charts_survive_empty_data(tmp_path: Path) -> None:
    """На пустом контексте создаются 16 непустых заглушек, пайплайн не падает."""
    context = _build_empty_context()
    paths = ChartVisualizer(tmp_path / "charts").visualize(context)
    assert len(paths) == 16
    for path in paths:
        assert path.exists()
        assert path.stat().st_size > 1024, f"{path.name} пуст"


def test_charts_survive_missing_stats(tmp_path: Path, synthetic_context: dict[str, Any]) -> None:
    """Контекст без stats тоже не ломает генерацию 16 графиков."""
    context = dict(synthetic_context)
    context.pop("stats", None)
    paths = ChartVisualizer(tmp_path / "charts").visualize(context)
    assert len(paths) == 16
    assert all(path.exists() for path in paths)


# ---------------------------------------------------------------------------
# Тесты карты
# ---------------------------------------------------------------------------
def test_map_generated(map_path: Path) -> None:
    """Карта сохраняется в HTML, содержит Folium, слои, легенду и заголовок."""
    assert map_path.exists()
    assert map_path.name == f"{SVERDLOVSK.key}_map.html"
    size = map_path.stat().st_size
    assert size > MIN_MAP_BYTES, f"карта слишком маленькая: {size} байт"

    raw = map_path.read_text(encoding="utf-8")
    assert "folium" in raw.lower()
    assert "L.control.layers" in raw  # LayerControl (создаётся на клиенте)
    assert "linear-gradient(90deg, #0000ff" in raw  # шкала тепловой карты

    decoded = _decode_map_text(map_path)
    assert SVERDLOVSK.name in decoded
    assert "Легенда" in decoded
    assert "Тепловая карта зарплат" in decoded
    assert "Тепловая карта средних зарплат" in decoded
    for title in OSM_CATEGORY_TITLES.values():
        assert title in decoded
    for object_type in OSM_LAYER_ORDER:
        assert OSM_CATEGORY_TITLES[object_type] in decoded


def test_map_contains_objects_and_popup_data(
    map_path: Path, synthetic_context: dict[str, Any]
) -> None:
    """В popup-описании объектов есть вакансии, зарплата и профсостав."""
    decoded = _decode_map_text(map_path)
    infrastructure = synthetic_context["infrastructure"]
    first_name = str(infrastructure["name"].iloc[0])
    assert first_name in decoded
    assert "Вакансий" in decoded
    assert "Средняя зарплата" in decoded
    assert "Профсостав" in decoded
    assert "Вакансий" in decoded


def test_map_filters_invalid_objects(tmp_path: Path, synthetic_context: dict[str, Any]) -> None:
    """NaN-координаты, точки вне bbox и дубликаты не попадают на карту."""
    context = dict(synthetic_context)
    infrastructure = context["infrastructure"].copy()
    duplicate = infrastructure.iloc[[0]].copy()
    invalid = pd.DataFrame(
        [
            {
                "name": "ВнеРегиона",
                "lat": 40.0,
                "lon": 30.0,
                "address": "",
                "object_type": "bank",
            },
            {
                "name": "БезКоординат",
                "lat": np.nan,
                "lon": np.nan,
                "address": "",
                "object_type": "atm",
            },
        ]
    )
    context["infrastructure"] = pd.concat(
        [infrastructure, duplicate, invalid], ignore_index=True
    ).infer_objects(copy=False)
    # Принудительно используем fallback-ветку: stats["objects"] пуст.
    stats = dict(context["stats"])
    stats["objects"] = pd.DataFrame(columns=list(_OBJECTS_COLUMNS))
    stats["infrastructure_counts"] = pd.DataFrame(columns=["object_type", "count"])
    context["stats"] = stats

    map_file = MapVisualizer(tmp_path / "maps").visualize(context)
    decoded = _decode_map_text(map_file)
    assert map_file.exists()
    assert "ВнеРегиона" not in decoded
    assert "БезКоординат" not in decoded
    # Дубликат отфильтрован: имя встречается только у одного маркера
    # (tooltip + заголовок popup = 2 вхождения).
    assert decoded.count(str(infrastructure["name"].iloc[0])) == 2


def test_map_survives_empty_data(tmp_path: Path) -> None:
    """Карта без данных строится с центром региона и сообщением."""
    map_file = MapVisualizer(tmp_path / "maps").visualize(_build_empty_context())
    assert map_file.exists()
    assert map_file.stat().st_size > 5 * 1024
    raw = map_file.read_text(encoding="utf-8")
    decoded = _decode_map_text(map_file)
    assert "folium" in raw.lower()
    assert "L.control.layers" in raw
    assert "отсутствуют" in decoded
    assert "Свердловская область" in decoded


def test_map_survives_dirty_stats(tmp_path: Path, synthetic_context: dict[str, Any]) -> None:
    """Карта устойчива к NaN/пустым строкам в объектах статистики."""
    context = dict(synthetic_context)
    stats = dict(context["stats"])
    objects = pd.DataFrame(
        [
            {
                "object_name": "",
                "object_type": "bank",
                "city": np.nan,
                "lat": 56.8389,
                "lon": 60.6057,
                "vacancy_count": 0,
                "avg_salary": np.nan,
                "median_salary": np.nan,
                "professions": np.nan,
            },
            {
                "object_name": "Объект с NaN зарплатой",
                "object_type": "retail",
                "city": "Екатеринбург",
                "lat": 56.84,
                "lon": 60.61,
                "vacancy_count": 3,
                "avg_salary": np.nan,
                "median_salary": np.nan,
                "professions": "",
            },
        ]
    )
    stats["objects"] = objects
    context["stats"] = stats
    map_file = MapVisualizer(tmp_path / "maps").visualize(context)
    assert map_file.exists()
    decoded = _decode_map_text(map_file)
    assert "Объект без названия" in decoded
    assert "нет данных" in decoded
