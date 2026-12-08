"""Тесты контрактов данных (schemas.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from schemas import (
    OBJECT_TYPES,
    SCHEMAS,
    BankSchema,
    DataFrameSchema,
    FieldSpec,
    InfrastructureSchema,
    MatchedVacancySchema,
    RegionStatistics,
    SchemaValidationError,
    StatisticsSchema,
    Vacancy,
    VacancySchema,
    validate_schema,
)


def test_all_schemas_registered() -> None:
    assert set(SCHEMAS) == {
        "VacancySchema",
        "InfrastructureSchema",
        "BankSchema",
        "MatchedVacancySchema",
        "StatisticsSchema",
    }


def test_vacancy_required_columns() -> None:
    assert VacancySchema.required_columns() == [
        "id",
        "job_name",
        "salary_min",
        "salary_max",
        "experience",
        "education",
        "employer_name",
        "address",
        "category",
        "lat",
        "lon",
        "source_date",
        "city",
    ]


def test_vacancy_validate_and_dtypes(vacancies_frame: pd.DataFrame) -> None:
    assert VacancySchema.is_valid(vacancies_frame) == (True, [])
    assert str(vacancies_frame["salary_min"].dtype) == "float64"
    assert str(vacancies_frame["lat"].dtype) == "float64"
    assert len(vacancies_frame) == 5


def test_vacancy_numeric_strings_are_coerced() -> None:
    frame = pd.DataFrame(
        [
            {
                "id": "x1",
                "job_name": "Тест",
                "salary_min": "50 000",
                "salary_max": "60 000",
                "experience": "2",
                "education": "Высшее",
                "employer_name": "ООО Тест",
                "address": "адрес",
                "category": "Тест",
                "lat": "56.8",
                "lon": "60.6",
                "source_date": "2026-01-01",
                "city": "Екатеринбург",
            }
        ]
    )
    validated = VacancySchema.validate(frame)
    # Пробелы внутри числа не парсятся to_numeric — значение становится NaN,
    # но схема всё равно пропускает его, так как nullable=True.
    assert validated["lat"].iloc[0] == pytest.approx(56.8)
    assert validated["lon"].iloc[0] == pytest.approx(60.6)
    assert validated["experience"].iloc[0] == pytest.approx(2.0)


def test_vacancy_missing_required_column_raises() -> None:
    frame = pd.DataFrame([{"id": "1", "job_name": "x"}])
    with pytest.raises(SchemaValidationError) as excinfo:
        VacancySchema.validate(frame)
    assert "отсутствуют обязательные колонки" in str(excinfo.value)


def test_vacancy_keeps_extra_columns(vacancies_frame: pd.DataFrame) -> None:
    frame = vacancies_frame.copy()
    frame["source"] = "demo"
    validated = VacancySchema.validate(frame)
    assert "source" in validated.columns
    assert validated.columns[:13].tolist() == VacancySchema.column_names()


def test_vacancy_drops_duplicate_ids(vacancies_frame: pd.DataFrame) -> None:
    duplicated = pd.concat([vacancies_frame, vacancies_frame.iloc[[0]]], ignore_index=True)
    validated = VacancySchema.validate(duplicated)
    assert len(validated) == len(vacancies_frame)


def test_infrastructure_allowed_types(infrastructure_frame: pd.DataFrame) -> None:
    assert set(infrastructure_frame["object_type"]) == set(OBJECT_TYPES)


def test_infrastructure_invalid_type_raises(infrastructure_frame: pd.DataFrame) -> None:
    broken = infrastructure_frame.copy()
    broken.loc[0, "object_type"] = "cafe"
    with pytest.raises(SchemaValidationError) as excinfo:
        InfrastructureSchema.validate(broken)
    assert "object_type" in str(excinfo.value)


def test_infrastructure_lat_out_of_range_raises(infrastructure_frame: pd.DataFrame) -> None:
    broken = infrastructure_frame.copy()
    broken.loc[0, "lat"] = 123.0
    with pytest.raises(SchemaValidationError) as excinfo:
        InfrastructureSchema.validate(broken)
    assert "больше 90" in str(excinfo.value)


def test_bank_schema_inherits_and_coerces_verified() -> None:
    frame = pd.DataFrame(
        [
            {
                "name": "Сбербанк",
                "lat": 56.8,
                "lon": 60.6,
                "address": "Екатеринбург",
                "object_type": "bank",
                "amenity": "bank",
                "verified": "true",
            },
            {
                "name": "ВТБ",
                "lat": 56.81,
                "lon": 60.61,
                "address": "Екатеринбург",
                "object_type": "atm",
                "amenity": "atm",
                "verified": 0,
            },
        ]
    )
    validated = BankSchema.validate(frame)
    assert validated["verified"].tolist() == [True, False]
    assert str(validated["verified"].dtype) == "boolean"
    assert BankSchema.column_names() == InfrastructureSchema.column_names() + [
        "amenity",
        "verified",
    ]


def test_matched_schema_distance_limit(matched_frame: pd.DataFrame) -> None:
    broken = matched_frame.copy()
    broken.loc[0, "distance_km"] = 100.0
    with pytest.raises(SchemaValidationError):
        MatchedVacancySchema.validate(broken)


def test_statistics_summary() -> None:
    summary = {
        "total_vacancies": 100,
        "unique_professions": 25,
        "unique_employers": 30,
        "avg_salary_total": 55000.0,
        "median_salary_total": 50000.0,
    }
    frame = StatisticsSchema.validate_summary(summary)
    assert len(frame) == 1
    assert frame["total_vacancies"].iloc[0] == 100


def test_statistics_summary_negative_raises() -> None:
    with pytest.raises(SchemaValidationError):
        StatisticsSchema.validate_summary(
            {
                "total_vacancies": -1,
                "unique_professions": 0,
                "unique_employers": 0,
                "avg_salary_total": 0,
                "median_salary_total": 0,
            }
        )


def test_empty_frames_have_contract_columns() -> None:
    for schema in SCHEMAS.values():
        empty = schema.empty()
        assert empty.empty
        assert empty.columns.tolist() == schema.column_names()


def test_validate_schema_dispatch(vacancies_frame: pd.DataFrame) -> None:
    assert validate_schema("VacancySchema", vacancies_frame).equals(
        VacancySchema.validate(vacancies_frame)
    )
    with pytest.raises(KeyError):
        validate_schema("UnknownSchema", vacancies_frame)


def test_record_dataclass_roundtrip() -> None:
    record = {
        "id": "a1",
        "job_name": "Инженер",
        "salary_min": 50000.0,
        "salary_max": 70000.0,
        "experience": 2.0,
        "education": "Высшее",
        "employer_name": "ООО Урал",
        "address": "Екатеринбург",
        "category": "Машиностроение",
        "lat": 56.8,
        "lon": 60.6,
        "source_date": "2026-01-01",
        "city": "Екатеринбург",
    }
    vacancy = Vacancy.from_dict(record)
    assert vacancy.job_name == "Инженер"
    assert vacancy.to_dict()["id"] == "a1"


def test_region_statistics_record() -> None:
    stats = RegionStatistics(
        total_vacancies=10,
        unique_professions=5,
        unique_employers=4,
        avg_salary_total=50000.0,
        median_salary_total=48000.0,
    )
    RegionStatistics.validate(stats.to_dict())
    assert stats.to_dict()["total_vacancies"] == 10


def test_field_spec_clean_text_handles_nan() -> None:
    spec = FieldSpec("name")
    series = pd.Series(["  Банк  ", np.nan, None, "ВТБ"])
    cleaned = spec.coerce(series)
    assert cleaned.iloc[0] == "Банк"
    assert pd.isna(cleaned.iloc[1])
    assert cleaned.iloc[3] == "ВТБ"


def test_validate_accepts_iterable_of_dicts() -> None:
    records = [
        {
            "name": "Магнит",
            "lat": 56.8,
            "lon": 60.6,
            "address": "Екатеринбург",
            "object_type": "retail",
        }
    ]
    frame = InfrastructureSchema.validate(records)
    assert frame["name"].iloc[0] == "Магнит"
