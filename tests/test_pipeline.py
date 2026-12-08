"""Интеграционные тесты пайплайна на демо-данных (без сети).

Проверяется сквозной сценарий Extract → Analyze → Visualize:
сборка артефактов, валидация схем, 16 графиков и HTML-карта.
"""

from __future__ import annotations

import pandas as pd
import pytest

from main import Pipeline, build_parser
from schemas import (
    InfrastructureSchema,
    MatchedVacancySchema,
    VacancySchema,
)


@pytest.fixture(scope="module")
def demo_artifacts(tmp_path_factory):
    output = tmp_path_factory.mktemp("output")
    processed = tmp_path_factory.mktemp("processed")
    pipeline = Pipeline(
        region_key="sverdlovsk",
        parser="demo",
        limit=250,
        force=True,
        output_dir=output,
        processed_dir=processed,
    )
    return pipeline.run(), output, processed


def test_demo_vacancies_follow_contract(demo_artifacts) -> None:
    artifacts, _, _ = demo_artifacts
    assert not artifacts.vacancies.empty
    assert len(artifacts.vacancies) == 250
    assert VacancySchema.is_valid(artifacts.vacancies) == (True, [])
    assert artifacts.vacancies["id"].is_unique
    assert artifacts.vacancies["city"].notna().all()


def test_demo_infrastructure_follows_contract(demo_artifacts) -> None:
    artifacts, _, _ = demo_artifacts
    assert not artifacts.infrastructure.empty
    assert InfrastructureSchema.is_valid(artifacts.infrastructure) == (True, [])
    assert set(artifacts.infrastructure["object_type"]) == {
        "bank",
        "atm",
        "industry",
        "beauty",
        "retail",
    }
    # Верификация банков по демо-справочнику ЦБ должна сработать.
    banks = artifacts.infrastructure[artifacts.infrastructure["object_type"] == "bank"]
    assert "verified" in banks.columns
    assert banks["verified"].fillna(False).any()


def test_demo_matching_produces_links(demo_artifacts) -> None:
    artifacts, _, _ = demo_artifacts
    assert not artifacts.matched.empty
    assert MatchedVacancySchema.is_valid(artifacts.matched) == (True, [])
    assert artifacts.matched["distance_km"].max() <= 0.5
    coverage = artifacts.matched["vacancy_id"].nunique() / len(artifacts.vacancies)
    assert coverage > 0.5


def test_demo_statistics_contract(demo_artifacts) -> None:
    artifacts, _, _ = demo_artifacts
    summary = artifacts.summary
    for key in (
        "total_vacancies",
        "unique_professions",
        "unique_employers",
        "avg_salary_total",
        "median_salary_total",
        "total_infrastructure",
        "total_matched",
        "coverage_pct",
    ):
        assert key in summary, f"в summary нет ключа {key}"
    assert summary["total_vacancies"] == 250
    required_keys = {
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
    assert required_keys <= set(artifacts.statistics)
    assert isinstance(artifacts.statistics["by_category"], pd.DataFrame)


def test_demo_charts_and_map(demo_artifacts) -> None:
    artifacts, output, _ = demo_artifacts
    assert len(artifacts.charts) == 16
    for chart in artifacts.charts:
        assert chart.exists()
        assert chart.stat().st_size > 5000, f"график пуст: {chart}"
    assert artifacts.map_path is not None and artifacts.map_path.exists()
    assert artifacts.map_path.stat().st_size > 50_000
    html = artifacts.map_path.read_text(encoding="utf-8")
    assert "folium" in html.lower()
    assert artifacts.map_path.parent == output / "maps"


def test_demo_artifacts_are_persisted(demo_artifacts) -> None:
    artifacts, _, processed = demo_artifacts
    for name in ("vacancies.csv", "infrastructure.csv", "matched.csv", "statistics.csv"):
        path = processed / name
        assert path.exists(), f"не сохранён {name}"
    assert (processed / "_pipeline_meta.json").exists()


def test_cli_parser_defaults() -> None:
    parser = build_parser()
    args = parser.parse_args([])
    assert args.region == "sverdlovsk"
    assert args.parser == "trudvsem"
    assert args.limit is None
    assert args.skip_osm is False


def test_cli_parser_accepts_required_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "--region",
            "sverdlovsk",
            "--parser",
            "trudvsem",
            "--limit",
            "500",
            "--skip-osm",
            "--skip-charts",
            "--no-geocode",
            "--osm-mode",
            "osm_api",
            "--log-level",
            "DEBUG",
        ]
    )
    assert args.parser == "trudvsem"
    assert args.limit == 500
    assert args.skip_osm is True
    assert args.osm_mode == "osm_api"
    assert args.log_level == "DEBUG"


def test_cli_rejects_unknown_parser() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--parser", "superjob"])


def test_pipeline_rejects_unknown_region() -> None:
    with pytest.raises(KeyError):
        Pipeline(region_key="atlantis")
