"""Общие фикстуры и настройка путей для тестов.

Тесты запускаются из корня проекта::

    python -m pytest tests -q
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
(PROJECT_ROOT / ".test_runs").mkdir(exist_ok=True)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from config import SVERDLOVSK  # noqa: E402
from schemas import (  # noqa: E402
    InfrastructureSchema,
    MatchedVacancySchema,
    VacancySchema,
)


@pytest.fixture(scope="session")
def region():
    return SVERDLOVSK


@pytest.fixture()
def vacancies_frame() -> pd.DataFrame:
    """Небольшой валидный набор вакансий (5 строк)."""
    rows = [
        {
            "id": f"v{i}",
            "job_name": job,
            "salary_min": salary,
            "salary_max": salary + 10_000,
            "experience": exp,
            "education": education,
            "employer_name": employer,
            "address": f"Свердловская область, г {city}, ул. Ленина, 1",
            "category": category,
            "lat": lat,
            "lon": lon,
            "source_date": "2026-10-01",
            "city": city,
        }
        for i, (job, salary, exp, education, employer, city, category, lat, lon) in enumerate(
            [
                ("Сталевар", 60_000, 1.5, "Среднее профессиональное", "НТМК", "Нижний Тагил", "Металлургия", 57.91, 59.98),
                ("Продавец-кассир", 35_000, 0.0, "Среднее", "Пятёрочка", "Екатеринбург", "Торговля", 56.84, 60.61),
                ("Врач-терапевт", 75_000, 4.5, "Высшее", "ГБУЗ СО", "Каменск-Уральский", "Здравоохранение", 56.41, 61.92),
                ("Программист", 120_000, 1.5, "Высшее", "ООО ИТ-Урал", "Екатеринбург", "ИТ и связь", 56.83, 60.60),
                ("Сварщик", 55_000, 7.0, "Среднее профессиональное", "ПНТЗ", "Первоуральск", "Машиностроение", 56.91, 59.94),
            ]
        )
    ]
    return VacancySchema.validate(pd.DataFrame(rows))


@pytest.fixture()
def infrastructure_frame() -> pd.DataFrame:
    """Валидный набор объектов инфраструктуры (все 5 типов)."""
    rows = [
        ("Сбербанк", 56.8389, 60.6057, "Екатеринбург, ул. Ленина, 1", "bank"),
        ("ВТБ, банкомат", 56.8400, 60.6070, "Екатеринбург, ул. Ленина, 5", "atm"),
        ("НТМК", 57.9101, 59.9813, "Нижний Тагил, ул. Металлургов, 2", "industry"),
        ("Салон красоты «Уралочка»", 56.8300, 60.6100, "Екатеринбург, ул. Мира, 3", "beauty"),
        ("Пятёрочка", 56.8350, 60.6000, "Екатеринбург, ул. Гагарина, 7", "retail"),
    ]
    frame = pd.DataFrame(rows, columns=["name", "lat", "lon", "address", "object_type"])
    return InfrastructureSchema.validate(frame)


@pytest.fixture()
def matched_frame(vacancies_frame: pd.DataFrame) -> pd.DataFrame:
    """Валидный набор связок вакансий с объектами."""
    vacancy = vacancies_frame.iloc[0]
    row = {
        "vacancy_id": vacancy["id"],
        "vacancy_job": vacancy["job_name"],
        "vacancy_employer": vacancy["employer_name"],
        "vacancy_salary": 65_000.0,
        "vacancy_city": vacancy["city"],
        "vacancy_category": vacancy["category"],
        "object_name": "НТМК",
        "object_type": "industry",
        "object_lat": 57.9101,
        "object_lon": 59.9813,
        "distance_km": 0.42,
    }
    return MatchedVacancySchema.validate(pd.DataFrame([row]))


@pytest.fixture()
def statistics_payload(vacancies_frame, matched_frame, infrastructure_frame):
    return {
        "vacancies": vacancies_frame,
        "matched": matched_frame,
        "infrastructure": infrastructure_frame,
    }


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(7)
