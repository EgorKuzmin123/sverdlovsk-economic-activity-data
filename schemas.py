"""Контракты данных (схемы) ETL-пайплайна.

Модуль реализует принцип Liskov Substitution: каждая реализация базового
парсера обязана вернуть ``pandas.DataFrame``, прошедший валидацию
соответствующей схемой. Благодаря этому анализаторы не зависят от конкретного
источника данных (trudvsem / HeadHunter / демо-генератор).

Схемы двухуровневые:

1. **Табличные** (:class:`VacancySchema`, :class:`InfrastructureSchema`,
   :class:`BankSchema`, :class:`MatchedVacancySchema`,
   :class:`StatisticsSchema`) — классы с ``classmethod validate()`` и
   статическими проверками, работающие с целым DataFrame.
2. **Записные** (:class:`Vacancy`, :class:`InfrastructureObject`,
   :class:`Bank`, :class:`MatchedVacancy`, :class:`RegionStatistics`) —
   dataclasses для одной записи, удобные для тестов и сериализации.

Валидация намеренно «мягкая» по типу (числовые строки приводятся к float) и
«жёсткая» по структуре: отсутствие обязательной колонки или недопустимое
значение категориальной колонки — это ошибка :class:`SchemaValidationError`,
а не молчаливое искажение данных.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "OBJECT_TYPES",
    "SchemaValidationError",
    "FieldSpec",
    "DataFrameSchema",
    "VacancySchema",
    "InfrastructureSchema",
    "BankSchema",
    "MatchedVacancySchema",
    "StatisticsSchema",
    "Vacancy",
    "InfrastructureObject",
    "Bank",
    "MatchedVacancy",
    "RegionStatistics",
    "SCHEMAS",
    "validate_schema",
]

#: Допустимые типы объектов инфраструктуры (порядок = порядок слоёв на карте).
OBJECT_TYPES: tuple[str, ...] = ("bank", "atm", "industry", "beauty", "retail")


class SchemaValidationError(ValueError):
    """Данные не соответствуют контракту схемы."""

    def __init__(self, schema_name: str, problems: Sequence[str]) -> None:
        self.schema_name = schema_name
        self.problems = list(problems)
        detail = "; ".join(self.problems) if self.problems else "неизвестная ошибка"
        super().__init__(f"{schema_name}: {detail}")


def _human_count(value: int) -> str:
    return f"{value} стр." if value else "0 стр."


# ---------------------------------------------------------------------------
# Описание полей и базовый табличный уровень
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FieldSpec:
    """Описание одной колонки табличной схемы."""

    name: str
    dtype: str = "object"
    required: bool = True
    nullable: bool = True
    allowed: tuple[Any, ...] | None = None
    ge: float | None = None
    le: float | None = None
    description: str = ""

    def coerce(self, series: pd.Series) -> pd.Series:
        """Привести колонку к объявленному dtype (мягко, без исключений)."""
        if self.dtype.startswith("float"):
            return pd.to_numeric(series, errors="coerce").astype("float64")
        if self.dtype.startswith("int"):
            numeric = pd.to_numeric(series, errors="coerce")
            return numeric.round().astype("Int64")
        if self.dtype == "bool":
            return series.map(self._to_bool).astype("boolean")
        if self.dtype.startswith("datetime"):
            return pd.to_datetime(series, errors="coerce", utc=False)
        # object / string: не превращаем NaN в строку "nan"
        return series.map(lambda value: _clean_text(value)).astype("object")

    @staticmethod
    def _to_bool(value: Any) -> bool | None:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        text = str(value).strip().lower()
        if text in {"true", "1", "да", "yes", "y", "t"}:
            return True
        if text in {"false", "0", "нет", "no", "n", "f"}:
            return False
        return None

    def check(self, series: pd.Series, schema_name: str) -> list[str]:
        """Проверить колонку и вернуть список найденных проблем."""
        problems: list[str] = []
        if series.dtype == object:
            present = series.notna()
        else:
            present = series.notna()
        if not self.nullable and present.sum() != len(series):
            missing = int(len(series) - present.sum())
            problems.append(
                f"колонка {self.name!r}: {_human_count(missing)} с пустыми "
                f"обязательными значениями"
            )
            return problems

        non_null = series[present]
        if self.allowed is not None and len(non_null):
            allowed = set(self.allowed)
            bad = non_null[~non_null.isin(allowed)]
            if len(bad):
                sample = ", ".join(sorted({str(v) for v in bad.unique()[:5]}))
                problems.append(
                    f"колонка {self.name!r}: недопустимые значения ({sample}); "
                    f"ожидалось одно из {sorted(allowed)}"
                )

        if self.dtype.startswith(("float", "int")) and len(non_null):
            numeric = pd.to_numeric(non_null, errors="coerce")
            failed = int(numeric.isna().sum())
            if failed:
                problems.append(
                    f"колонка {self.name!r}: {_human_count(failed)} нечисловых значений"
                )
            if self.ge is not None:
                low = non_null[pd.to_numeric(non_null, errors="coerce") < self.ge]
                if len(low):
                    problems.append(
                        f"колонка {self.name!r}: {_human_count(len(low))} значений "
                        f"меньше {self.ge}"
                    )
            if self.le is not None:
                high = non_null[pd.to_numeric(non_null, errors="coerce") > self.le]
                if len(high):
                    problems.append(
                        f"колонка {self.name!r}: {_human_count(len(high))} значений "
                        f"больше {self.le}"
                    )
        return problems


def _clean_text(value: Any) -> str | None:
    """Нормализовать строковое значение, не превращая пропуски в текст."""
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    text = str(value).replace("\u00a0", " ").strip()
    return text or None


class DataFrameSchema:
    """Базовый контракт для табличных данных.

    Наследники объявляют ``name`` и ``fields``. Метод :meth:`validate` —
    единая точка проверки на границе слоёв ETL.
    """

    name: str = "DataFrameSchema"
    fields: tuple[FieldSpec, ...] = ()
    allow_extra: bool = True

    # -- метаданные ---------------------------------------------------------
    @classmethod
    def column_names(cls) -> list[str]:
        return [spec.name for spec in cls.fields]

    @classmethod
    def required_columns(cls) -> list[str]:
        return [spec.name for spec in cls.fields if spec.required]

    @classmethod
    def dtypes(cls) -> dict[str, str]:
        return {spec.name: spec.dtype for spec in cls.fields}

    @classmethod
    def empty(cls) -> pd.DataFrame:
        """Пустой DataFrame с правильными колонками и типами."""
        data: dict[str, pd.Series] = {}
        for spec in cls.fields:
            dtype = spec.dtype
            if dtype.startswith("float"):
                data[spec.name] = pd.Series(dtype="float64")
            elif dtype.startswith("int"):
                data[spec.name] = pd.Series(dtype="Int64")
            elif dtype == "bool":
                data[spec.name] = pd.Series(dtype="boolean")
            elif dtype.startswith("datetime"):
                data[spec.name] = pd.Series(dtype="datetime64[ns]")
            else:
                data[spec.name] = pd.Series(dtype="object")
        return pd.DataFrame(data)

    # -- валидация ----------------------------------------------------------
    @classmethod
    def missing_fields(cls, frame: pd.DataFrame) -> list[str]:
        return [column for column in cls.required_columns() if column not in frame.columns]

    @classmethod
    def validate(
        cls,
        frame: pd.DataFrame | Iterable[Mapping[str, Any]],
        *,
        allow_empty: bool = True,
        keep_extra: bool | None = None,
    ) -> pd.DataFrame:
        """Проверить и нормализовать таблицу под контракт схемы.

        Параметры
        ---------
        frame:
            DataFrame или iterable словарей (удобно для тестов и парсеров).
        allow_empty:
            Разрешать ли пустой результат (например, сервис недоступен).
        keep_extra:
            Оставлять ли колонки, не описанные схемой. По умолчанию —
            значение ``cls.allow_extra``.

        Возвращает новый DataFrame с колонками схемы в объявленном порядке
        (и, при необходимости, дополнительными колонками в конце).

        Исключения
        ----------
        SchemaValidationError
            Отсутствует обязательная колонка, либо значения не соответствуют
            ограничениям (nullable / allowed / ge / le).
        """
        if not isinstance(frame, pd.DataFrame):
            frame = pd.DataFrame(list(frame))
        if frame is None:  # pragma: no cover - защитная ветка
            frame = pd.DataFrame()

        if frame.empty:
            if allow_empty:
                return frame.copy()
            raise SchemaValidationError(
                cls.name, ["таблица пуста, но пустой результат запрещён"]
            )

        frame = frame.copy()
        problems: list[str] = []

        missing = cls.missing_fields(frame)
        if missing:
            problems.append(f"отсутствуют обязательные колонки: {missing}")

        if problems:
            raise SchemaValidationError(cls.name, problems)

        keep_extra = cls.allow_extra if keep_extra is None else keep_extra

        # 1. Приведение типов.
        for spec in cls.fields:
            if spec.name not in frame.columns:
                frame[spec.name] = np.nan
            frame[spec.name] = spec.coerce(frame[spec.name])

        # 2. Проверки значений.
        for spec in cls.fields:
            problems.extend(spec.check(frame[spec.name], cls.name))

        # 3. Дубликаты id (если схема объявляет ключ).
        key_column = getattr(cls, "primary_key", None)
        if key_column and key_column in frame.columns:
            duplicated = frame[key_column].duplicated(keep="first")
            if duplicated.any():
                frame = frame.loc[~duplicated].reset_index(drop=True)

        if problems:
            raise SchemaValidationError(cls.name, problems)

        # 4. Порядок колонок: сначала контракт, затем дополнительные.
        contract = cls.column_names()
        if keep_extra:
            extras = [column for column in frame.columns if column not in contract]
            frame = frame[contract + extras]
        else:
            frame = frame[contract]
        return frame.reset_index(drop=True)

    @classmethod
    def is_valid(
        cls, frame: pd.DataFrame | Iterable[Mapping[str, Any]]
    ) -> tuple[bool, list[str]]:
        """Мягкая проверка: ``(успех, список проблем)`` вместо исключения."""
        try:
            cls.validate(frame, allow_empty=True)
        except SchemaValidationError as exc:
            return False, exc.problems
        return True, []


# ---------------------------------------------------------------------------
# VacancySchema
# ---------------------------------------------------------------------------
class VacancySchema(DataFrameSchema):
    """Схема вакансии (контракт ``BaseVacancyParser``)."""

    name = "VacancySchema"
    primary_key = "id"

    fields = (
        FieldSpec("id", "object", required=True, nullable=False, description="Идентификатор вакансии"),
        FieldSpec("job_name", "object", required=True, nullable=False, description="Наименование должности"),
        FieldSpec("salary_min", "float64", required=True, description="Нижняя граница зарплаты, руб."),
        FieldSpec("salary_max", "float64", required=True, description="Верхняя граница зарплаты, руб."),
        FieldSpec("experience", "float64", required=True, ge=0, le=60, description="Требуемый опыт, лет"),
        FieldSpec("education", "object", required=True, description="Требуемое образование"),
        FieldSpec("employer_name", "object", required=True, description="Наименование работодателя"),
        FieldSpec("address", "object", required=True, description="Адрес места работы"),
        FieldSpec("category", "object", required=True, description="Категория профессии"),
        FieldSpec("lat", "float64", required=True, ge=-90, le=90, description="Широта"),
        FieldSpec("lon", "float64", required=True, ge=-180, le=180, description="Долгота"),
        FieldSpec("source_date", "object", required=True, description="Дата публикации (ISO)"),
        FieldSpec("city", "object", required=True, description="Город"),
    )
    allow_extra = True


# ---------------------------------------------------------------------------
# InfrastructureSchema / BankSchema
# ---------------------------------------------------------------------------
class InfrastructureSchema(DataFrameSchema):
    """Схема объекта инфраструктуры (контракт ``BaseInfrastructureParser``)."""

    name = "InfrastructureSchema"

    fields = (
        FieldSpec("name", "object", required=True, nullable=False, description="Название объекта"),
        FieldSpec("lat", "float64", required=True, nullable=False, ge=-90, le=90),
        FieldSpec("lon", "float64", required=True, nullable=False, ge=-180, le=180),
        FieldSpec("address", "object", required=True, description="Почтовый адрес"),
        FieldSpec(
            "object_type",
            "object",
            required=True,
            nullable=False,
            allowed=OBJECT_TYPES,
            description="Тип объекта",
        ),
    )
    allow_extra = True


class BankSchema(InfrastructureSchema):
    """Расширение :class:`InfrastructureSchema` полями банковского сектора."""

    name = "BankSchema"

    fields = InfrastructureSchema.fields + (
        FieldSpec(
            "amenity",
            "object",
            required=True,
            nullable=False,
            allowed=("bank", "atm"),
            description="Тег OSM: bank или atm",
        ),
        FieldSpec(
            "verified",
            "bool",
            required=True,
            nullable=False,
            description="Название подтверждено справочником ЦБ РФ",
        ),
    )
    allow_extra = True


# ---------------------------------------------------------------------------
# MatchedVacancySchema
# ---------------------------------------------------------------------------
class MatchedVacancySchema(DataFrameSchema):
    """Связка «вакансия ↔ объект инфраструктуры» (результат MatchingAnalyzer)."""

    name = "MatchedVacancySchema"

    fields = (
        FieldSpec("vacancy_id", "object", required=True, nullable=False),
        FieldSpec("vacancy_job", "object", required=True),
        FieldSpec("vacancy_employer", "object", required=True),
        FieldSpec("vacancy_salary", "float64", required=True, ge=0),
        FieldSpec("vacancy_city", "object", required=True),
        FieldSpec("vacancy_category", "object", required=True),
        FieldSpec("object_name", "object", required=True, nullable=False),
        FieldSpec(
            "object_type",
            "object",
            required=True,
            nullable=False,
            allowed=OBJECT_TYPES,
        ),
        FieldSpec("object_lat", "float64", required=True, nullable=False, ge=-90, le=90),
        FieldSpec("object_lon", "float64", required=True, nullable=False, ge=-180, le=180),
        FieldSpec("distance_km", "float64", required=True, nullable=False, ge=0, le=50),
    )
    allow_extra = True


# ---------------------------------------------------------------------------
# StatisticsSchema
# ---------------------------------------------------------------------------
class StatisticsSchema(DataFrameSchema):
    """Агрегированные метрики региона.

    Схема описывает ``summary``-таблицу (одна строка), остальные агрегаты
    передаются отдельными DataFrame со своими колонками внутри
    ``StatisticsResult`` (см. ``StatisticsAnalyzer.analyze``).
    """

    name = "StatisticsSchema"

    fields = (
        FieldSpec("total_vacancies", "int64", required=True, nullable=False, ge=0),
        FieldSpec("unique_professions", "int64", required=True, nullable=False, ge=0),
        FieldSpec("unique_employers", "int64", required=True, nullable=False, ge=0),
        FieldSpec("avg_salary_total", "float64", required=True, ge=0),
        FieldSpec("median_salary_total", "float64", required=True, ge=0),
    )
    allow_extra = True

    @classmethod
    def validate_summary(cls, summary: Mapping[str, Any]) -> pd.DataFrame:
        """Проверить словарь агрегатов и вернуть DataFrame из одной строки."""
        return cls.validate(pd.DataFrame([dict(summary)]), allow_empty=False)


# ---------------------------------------------------------------------------
# Записные схемы (dataclasses)
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class Vacancy:
    """Одна вакансия в нормализованном виде."""

    id: Any
    job_name: str
    salary_min: float | None = None
    salary_max: float | None = None
    experience: float | None = None
    education: str | None = None
    employer_name: str | None = None
    address: str | None = None
    category: str | None = None
    lat: float | None = None
    lon: float | None = None
    source_date: str | None = None
    city: str | None = None

    @staticmethod
    def validate(record: Mapping[str, Any]) -> None:
        """Проверить одну запись (статический метод, как в референсной ВКР)."""
        VacancySchema.validate(pd.DataFrame([dict(record)]), allow_empty=False)

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> "Vacancy":
        cls.validate(record)
        normalized = {
            spec.name: record.get(spec.name) for spec in VacancySchema.fields
        }
        return cls(**normalized)  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class InfrastructureObject:
    """Объект инфраструктуры (банк, банкомат, производство, услуги, ритейл)."""

    name: str
    lat: float
    lon: float
    address: str | None = None
    object_type: str = "bank"

    @staticmethod
    def validate(record: Mapping[str, Any]) -> None:
        InfrastructureSchema.validate(pd.DataFrame([dict(record)]), allow_empty=False)

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> "InfrastructureObject":
        cls.validate(record)
        return cls(
            name=str(record["name"]),
            lat=float(record["lat"]),
            lon=float(record["lon"]),
            address=None if pd.isna(record.get("address")) else str(record.get("address")),
            object_type=str(record["object_type"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Bank(InfrastructureObject):
    """Банковский объект с признаком верификации по справочнику ЦБ РФ."""

    amenity: str = "bank"
    verified: bool = False

    @staticmethod
    def validate(record: Mapping[str, Any]) -> None:
        BankSchema.validate(pd.DataFrame([dict(record)]), allow_empty=False)

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> "Bank":
        cls.validate(record)
        return cls(
            name=str(record["name"]),
            lat=float(record["lat"]),
            lon=float(record["lon"]),
            address=None if pd.isna(record.get("address")) else str(record.get("address")),
            object_type=str(record["object_type"]),
            amenity=str(record["amenity"]),
            verified=bool(record["verified"]),
        )


@dataclass(slots=True)
class MatchedVacancy:
    """Результат пространственного связывания вакансии с объектом."""

    vacancy_id: Any
    vacancy_job: str
    vacancy_employer: str | None
    vacancy_salary: float | None
    vacancy_city: str | None
    vacancy_category: str | None
    object_name: str
    object_type: str
    object_lat: float
    object_lon: float
    distance_km: float

    @staticmethod
    def validate(record: Mapping[str, Any]) -> None:
        MatchedVacancySchema.validate(pd.DataFrame([dict(record)]), allow_empty=False)

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> "MatchedVacancy":
        cls.validate(record)
        return cls(**{f.name: record.get(f.name) for f in fields(cls)})  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RegionStatistics:
    """Сводные метрики рынка труда региона (одна запись)."""

    total_vacancies: int
    unique_professions: int
    unique_employers: int
    avg_salary_total: float | None
    median_salary_total: float | None
    extras: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def validate(record: Mapping[str, Any]) -> None:
        StatisticsSchema.validate(
            pd.DataFrame([{k: record.get(k) for k in StatisticsSchema.column_names()}]),
            allow_empty=False,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


#: Реестр табличных схем: имя → класс (используется в CLI и тестах).
SCHEMAS: dict[str, type[DataFrameSchema]] = {
    schema.name: schema
    for schema in (
        VacancySchema,
        InfrastructureSchema,
        BankSchema,
        MatchedVacancySchema,
        StatisticsSchema,
    )
}


def validate_schema(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    """Провалидировать DataFrame схемой по её имени."""
    try:
        schema = SCHEMAS[name]
    except KeyError as exc:
        raise KeyError(
            f"Неизвестная схема {name!r}. Доступны: {sorted(SCHEMAS)}"
        ) from exc
    return schema.validate(frame)
