"""Визуализация результатов ETL-пайплайна «Экономическая активность региона».

Модуль реализует слой **Visualize** (раздел 2.3.7 ВКР) и содержит два
независимых визуализатора:

* :class:`ChartVisualizer` — генерирует ровно 16 аналитических PNG-графиков
  (matplotlib / seaborn), перечисленных в таблице 10 ВКР;
* :class:`MapVisualizer` — строит интерактивную карту Folium: пять слоёв
  объектов инфраструктуры, тепловая карта средних зарплат, легенда,
  заголовок и управление слоями.

Оба класса наследуются от :class:`BaseVisualizer` и работают только с
словарём ``context``, который формирует оркестратор ``main.py``::

    context = {
        "region": SVERDLOVSK,
        "vacancies": vacancies,          # pd.DataFrame по VacancySchema
        "infrastructure": infrastructure,  # pd.DataFrame по InfrastructureSchema
        "matched": matched,              # pd.DataFrame по MatchedVacancySchema
        "stats": statistics,             # dict от StatisticsAnalyzer
    }

Такой контракт реализует принцип инверсии зависимостей: слой визуализации не
знает ни о парсерах, ни об анализаторах, поэтому легко тестируется на
синтетических данных и переиспользуется при смене источника данных.

Устойчивость важнее полноты: для пустых или некорректных данных визуализатор
не поднимает исключение, а строит график-заглушку «Нет данных» (карта —
с сообщением), чтобы пайплайн завершался успешно даже при недоступности
источников. Все ресурсы освобождаются: фигуры matplotlib закрываются после
сохранения, поэтому 16 графиков не приводят к утечке памяти.
"""

from __future__ import annotations

import contextlib
import html
import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Iterator, Mapping, Sequence

import matplotlib

# Бэкенд без дисплея обязан включаться ДО импорта pyplot: серверный прогон
# пайплайна не должен требовать графической сессии.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from folium.plugins import HeatMap  # noqa: E402
from matplotlib import ticker  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.axis import Axis  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

import folium  # noqa: E402

from config import (  # noqa: E402
    CHART_DPI,
    CHART_STYLE,
    DEFAULT_REGION,
    HEATMAP_BLUR,
    HEATMAP_RADIUS,
    MAP_TILE_ATTRIBUTION,
    MAP_TILES,
    OSM_CATEGORY_COLORS,
    OSM_CATEGORY_TITLES,
    OSM_LAYER_ORDER,
    REGIONS,
    RegionConfig,
)

__all__ = [
    "BaseVisualizer",
    "ChartVisualizer",
    "MapVisualizer",
    "CHART_FILENAMES",
    "CHART_TITLES",
]

LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Константы слоя визуализации
# ---------------------------------------------------------------------------
#: Канонические имена файлов графиков (порядок = порядок таблицы 10 ВКР).
CHART_FILENAMES: dict[str, str] = {
    "01": "01_profession_categories_pie.png",
    "02": "02_avg_salary_by_category.png",
    "03": "03_top15_professions.png",
    "04": "04_top15_employers.png",
    "05": "05_banks_vs_atms.png",
    "06": "06_infrastructure_by_type.png",
    "07": "07_salary_distribution_hist.png",
    "08": "08_vacancies_by_city.png",
    "09": "09_avg_salary_by_city.png",
    "10": "10_categories_by_object_type.png",
    "11": "11_top20_objects_by_vacancies.png",
    "12": "12_top20_objects_by_salary.png",
    "13": "13_experience_requirements.png",
    "14": "14_education_requirements.png",
    "15": "15_salary_by_category_boxplot.png",
    "16": "16_matched_by_object_type.png",
}

#: Человекочитаемые названия графиков (они же заголовки на рисунках).
CHART_TITLES: dict[str, str] = {
    "01": "Распределение вакансий по категориям профессий",
    "02": "Средняя зарплата по категориям профессий",
    "03": "Топ-15 самых востребованных профессий",
    "04": "Топ-15 работодателей по количеству вакансий",
    "05": "Распределение банков и банкоматов",
    "06": "Объекты инфраструктуры по категориям",
    "07": "Распределение зарплат",
    "08": "Распределение вакансий по городам",
    "09": "Средняя зарплата по городам",
    "10": "Категории профессий по типам объектов",
    "11": "Топ-20 объектов по количеству вакансий",
    "12": "Топ-20 объектов по средней зарплате",
    "13": "Требования к опыту работы",
    "14": "Требования к образованию",
    "15": "Распределение зарплат по категориям профессий",
    "16": "Распределение связанных вакансий по типам объектов",
}

#: Имя метода, который строит график с указанным идентификатором.
_CHART_METHODS: dict[str, str] = {chart_id: f"_chart_{chart_id}" for chart_id in CHART_FILENAMES}

#: Колонки, которые визуализатор ожидает во входных таблицах контекста.
_VACANCY_COLUMNS: tuple[str, ...] = (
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
)
_INFRASTRUCTURE_COLUMNS: tuple[str, ...] = ("name", "lat", "lon", "address", "object_type")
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

#: Перцентили, по которым отсекаются выбросы в гистограмме зарплат.
_SALARY_PERCENTILES: tuple[float, float] = (1.0, 99.0)

#: Базовые настройки оформления; накладываются поверх ``CHART_STYLE``.
_STYLE_RC: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
    "axes.unicode_minus": False,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.45,
    "grid.linestyle": "--",
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "figure.autolayout": False,
}

#: Цвета Folium → CSS/hex, чтобы легенда и matplotlib-графики совпадали
#: с цветовой схемой маркеров карты.
_FOLIUM_TO_CSS: dict[str, str] = {
    "blue": "#1f77b4",
    "cadetblue": "#5f9ea0",
    "darkgreen": "#006400",
    "pink": "#e377c2",
    "orange": "#ff7f0e",
    "red": "#d62728",
    "darkred": "#8b0000",
    "darkblue": "#00008b",
    "purple": "#800080",
    "darkpurple": "#4b0082",
    "green": "#008000",
    "gray": "#7f7f7f",
    "lightgray": "#d3d3d3",
}

#: Иконки Font Awesome для маркеров по типу объекта.
_LAYER_ICONS: dict[str, str] = {
    "bank": "university",
    "atm": "credit-card",
    "industry": "industry",
    "beauty": "scissors",
    "retail": "shopping-cart",
}

#: Градиент тепловой карты: синий — низкие зарплаты, красный — высокие.
_HEAT_GRADIENT: dict[float, str] = {
    0.0: "#0000ff",
    0.25: "#00ffff",
    0.5: "#00ff00",
    0.75: "#ffff00",
    1.0: "#ff0000",
}

#: Ограничение на длину подписей, чтобы текст не «съедал» площадь графика.
_LABEL_LIMIT: int = 40


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def _chart_style() -> Iterator[None]:
    """Временно применить единый стиль графиков.

    Стиль ``CHART_STYLE`` накладывается через контекстный менеджер, поэтому
    глобальные настройки matplotlib восстанавливаются после построения
    каждого графика (импорт модуля не меняет глобальное состояние).
    """
    style_name = CHART_STYLE if CHART_STYLE in plt.style.available else None
    style_context = (
        plt.style.context(style_name) if style_name else contextlib.nullcontext()
    )
    with style_context:
        with plt.rc_context(_STYLE_RC):
            yield


def _text(value: Any) -> str:
    """Привести значение к «чистой» строке (пропуски → пустая строка)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.replace("\u00a0", " ").strip()
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):  # pragma: no cover - списки/словари
        pass
    return str(value).replace("\u00a0", " ").strip()


def _coerce_float(value: Any) -> float | None:
    """Привести значение к конечному числу; иначе ``None``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _coerce_int(value: Any) -> int:
    """Привести значение к целому числу; иначе 0."""
    number = _coerce_float(value)
    return int(round(number)) if number is not None else 0


def _format_number(value: Any) -> str:
    """Отформатировать число с разделителем разрядов (пробел)."""
    number = _coerce_float(value)
    if number is None:
        return "—"
    return f"{number:,.0f}".replace(",", " ")


def _format_salary(value: Any) -> str:
    """Отформатировать зарплату в рублях."""
    number = _coerce_float(value)
    if number is None:
        return "—"
    return f"{_format_number(number)} руб."


def _truncate(value: Any, limit: int = _LABEL_LIMIT) -> str:
    """Сократить длинную подпись, сохранив начало и добавив многоточие."""
    text = " ".join(_text(value).split())
    if len(text) <= limit:
        return text
    return text[: max(limit - 1, 1)].rstrip(" ,;:-") + "…"


def _map_html_text(value: Any) -> str:
    """Текст для HTML внутри шаблонных строк JavaScript Folium."""
    return html.escape(str(value)).replace("`", "&#96;").replace("$", "&#36;").replace("\\", "&#92;")


def _layer_title(object_type: Any) -> str:
    """Русское название типа объекта (с запасным вариантом)."""
    key = _text(object_type)
    return OSM_CATEGORY_TITLES.get(key, key or "Неизвестный тип")


def _layer_color(object_type: Any) -> str:
    """Цвет типа объекта для matplotlib (hex, совпадает с маркерами Folium)."""
    key = _text(object_type)
    configured = OSM_CATEGORY_COLORS.get(key)
    return _FOLIUM_TO_CSS.get(configured or "", configured or "#7f7f7f")


def _palette(size: int) -> list[Any]:
    """Палитра seaborn нужного размера (без изменения глобальных настроек)."""
    if size <= 0:
        return []
    return list(sns.color_palette("deep", size))


def _numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    """Числовая колонка DataFrame (отсутствующая колонка → все NaN)."""
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce")


def _salary_values(vacancies: pd.DataFrame) -> pd.Series:
    """Зарплата вакансии как среднее ``salary_min`` и ``salary_max``.

    Если задана только одна граница, используется она; если обе — их среднее;
    при отсутствии обеих получается ``NaN``. Индекс сохраняется, чтобы
    результат можно было соединить с исходной таблицей.
    """
    if vacancies is None or vacancies.empty:
        return pd.Series(dtype="float64")
    from data_quality import salary_values

    return salary_values(vacancies)


def _style_salary_axis(axis: Axis) -> None:
    """Форматировать числовую ось как суммы в рублях."""
    axis.set_major_formatter(ticker.FuncFormatter(lambda value, _pos: _format_number(value)))


# ---------------------------------------------------------------------------
# Базовый визуализатор
# ---------------------------------------------------------------------------
class BaseVisualizer(ABC):
    """Общий предок визуализаторов.

    Хранит каталог вывода, логгер и умеет безопасно приводить произвольные
    значения контекста к ``pandas.DataFrame``. Наследники реализуют
    :meth:`visualize`.
    """

    def __init__(
        self,
        output_dir: Path | str,
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        """Создать визуализатор.

        Параметры
        ----------
        output_dir:
            Каталог для результатов; создаётся, если его ещё нет.
        logger:
            Внешний логгер (по умолчанию — логгер модуля), чтобы пайплайн мог
            передать свой настроенный экземпляр.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger if logger is not None else logging.getLogger(__name__)

    # -- публичный контракт --------------------------------------------------
    @abstractmethod
    def visualize(self, context: Mapping[str, Any]) -> Any:
        """Построить все визуализации по контексту пайплайна."""

    # -- подготовка данных ---------------------------------------------------
    def _prepare_context(self, context: Mapping[str, Any] | None) -> dict[str, Any]:
        """Проверить и скопировать контекст.

        Допускается ``None`` (тогда получится пустой контекст и все графики
        будут заглушками). Если передан не ``Mapping``, это ошибка вызывающего
        кода — она сигнализирует о нарушении контракта слоя.
        """
        if context is None:
            return {}
        if isinstance(context, Mapping):
            return dict(context)
        raise TypeError(
            "context должен быть Mapping с ключами region/vacancies/"
            "infrastructure/matched/stats"
        )

    def _stats(self, context: Mapping[str, Any]) -> Mapping[str, Any]:
        """Словарь агрегатов ``stats`` (или пустой словарь)."""
        stats = context.get("stats")
        return stats if isinstance(stats, Mapping) else {}

    def _region(self, context: Mapping[str, Any]) -> RegionConfig:
        """Профиль региона из контекста (с безопасным запасным вариантом)."""
        region = context.get("region")
        if isinstance(region, RegionConfig):
            return region
        self.logger.warning(
            "В контексте отсутствует RegionConfig — используется регион по умолчанию %r",
            DEFAULT_REGION,
        )
        return REGIONS[DEFAULT_REGION]

    @staticmethod
    def _coerce_frame(value: Any, columns: Sequence[str]) -> pd.DataFrame:
        """Привести значение контекста к DataFrame с гарантированными колонками.

        Поддерживаются DataFrame, списки словарей и ``None``; отсутствующие
        колонки заполняются ``NaN``. Исходные объекты не изменяются.
        """
        if isinstance(value, pd.DataFrame):
            frame = value.copy()
        elif value is None:
            return pd.DataFrame(columns=list(columns))
        else:
            try:
                frame = pd.DataFrame(list(value))
            except (TypeError, ValueError):
                return pd.DataFrame(columns=list(columns))
        for column in columns:
            if column not in frame.columns:
                frame[column] = np.nan
        return frame

    def _frame(
        self,
        context: Mapping[str, Any],
        key: str,
        columns: Sequence[str],
    ) -> pd.DataFrame:
        """Таблица данных контекста по ключу (``vacancies``, ``infrastructure``...)."""
        return self._coerce_frame(context.get(key), columns)

    def _stats_frame(
        self,
        context: Mapping[str, Any],
        key: str,
        columns: Sequence[str],
    ) -> pd.DataFrame:
        """Агрегат из ``stats`` по ключу (``by_category``, ``objects``...)."""
        return self._coerce_frame(self._stats(context).get(key), columns)


# ---------------------------------------------------------------------------
# Визуализатор графиков
# ---------------------------------------------------------------------------
class ChartVisualizer(BaseVisualizer):
    """Генератор 16 аналитических графиков (таблица 10 ВКР).

    Каждый график сохраняется отдельным PNG-файлом в ``self.output_dir`` под
    каноническим именем ``01_<slug>.png`` … ``16_<slug>.png``. Порядок методов
    соответствует нумерации; :attr:`CHARTS` содержит идентификаторы графиков.

    Пример::

        charts = ChartVisualizer(CHARTS_DIR).visualize(context)
        assert len(charts) == 16
    """

    CHARTS: ClassVar[tuple[str, ...]] = tuple(CHART_FILENAMES)

    # -- публичный контракт --------------------------------------------------
    def visualize(self, context: Mapping[str, Any]) -> list[Path]:
        """Построить все 16 графиков и вернуть пути к файлам.

        Ошибка в отдельном графике не прерывает работу: рисуется заглушка
        «Нет данных», путь всё равно попадает в результат.
        """
        prepared = self._prepare_context(context)
        self.logger.info(
            "Генерация %d графиков в каталог %s", len(self.CHARTS), self.output_dir
        )
        paths: list[Path] = [self._render_chart(chart_id, prepared) for chart_id in self.CHARTS]
        self.logger.info(
            "Сгенерировано %d графиков: %s",
            len(paths),
            ", ".join(path.name for path in paths),
        )
        return paths

    # -- служебные методы ----------------------------------------------------
    def chart_filename(self, chart_id: str) -> str:
        """Вернуть каноническое имя файла для идентификатора графика."""
        try:
            return CHART_FILENAMES[chart_id]
        except KeyError as exc:
            raise KeyError(
                f"Неизвестный идентификатор графика {chart_id!r}; "
                f"допустимо: {', '.join(CHART_FILENAMES)}"
            ) from exc

    def _render_chart(self, chart_id: str, context: Mapping[str, Any]) -> Path:
        """Построить один график, гарантированно освободив фигуры matplotlib."""
        builder = getattr(self, _CHART_METHODS[chart_id])
        title = CHART_TITLES[chart_id]
        try:
            with _chart_style():
                return builder(context)
        except Exception as exc:  # noqa: BLE001 - пайплайн не должен падать
            self.logger.exception(
                "График %s (%s): ошибка построения — %s. Рисую заглушку",
                chart_id,
                title,
                exc,
            )
            plt.close("all")
            with _chart_style():
                return self._placeholder(chart_id, title, "Ошибка построения графика")
        finally:
            plt.close("all")

    def _save_chart(self, figure: Figure, chart_id: str) -> Path:
        """Сохранить фигуру в PNG и закрыть её (защита от утечки памяти)."""
        path = self.output_dir / self.chart_filename(chart_id)
        try:
            figure.tight_layout()
        except Exception:  # pragma: no cover - редкие случаи с очень плотными осями
            self.logger.debug("tight_layout не удался для графика %s", chart_id)
        figure.savefig(
            path,
            dpi=CHART_DPI,
            facecolor="white",
            bbox_inches="tight",
        )
        plt.close(figure)
        self.logger.debug(
            "Сохранён график %s (%.1f КБ)", path.name, path.stat().st_size / 1024
        )
        return path

    def _placeholder(
        self,
        chart_id: str,
        title: str,
        message: str = "Нет данных для построения графика",
    ) -> Path:
        """Нарисовать график-заглушку (используется для пустых данных)."""
        figure, axis = plt.subplots(figsize=(10.0, 6.0))
        axis.axis("off")
        axis.text(
            0.5,
            0.56,
            message,
            transform=axis.transAxes,
            ha="center",
            va="center",
            fontsize=18,
            color="#555555",
        )
        axis.text(
            0.5,
            0.40,
            "Данные будут построены после успешного сбора и анализа данных",
            transform=axis.transAxes,
            ha="center",
            va="center",
            fontsize=10,
            color="#888888",
        )
        axis.set_title(title)
        return self._save_chart(figure, chart_id)

    @staticmethod
    def _barh(
        axis: Axes,
        labels: Sequence[str],
        values: Sequence[float],
        colors: Sequence[Any],
    ) -> Any:
        """Горизонтальные столбцы с подписями значений."""
        positions = np.arange(len(labels))
        bars = axis.barh(positions, list(values), color=list(colors))
        axis.set_yticks(positions, list(labels))
        axis.bar_label(
            bars,
            labels=[_format_number(value) for value in values],
            padding=4,
            fontsize=8,
        )
        axis.invert_yaxis()
        axis.grid(axis="x")
        axis.grid(axis="y", visible=False)
        return bars

    # -- 01: распределение вакансий по категориям профессий -------------------
    def _chart_01(self, context: Mapping[str, Any]) -> Path:
        """Круговая диаграмма долей категорий профессий (топ-8 + «Прочие»)."""
        title = CHART_TITLES["01"]
        frame = self._stats_frame(context, "by_category", ("category", "count", "share_pct"))
        frame = frame.assign(count=_numeric_series(frame, "count")).dropna(subset=["count"])
        frame = frame[frame["count"] > 0]
        if frame.empty:
            return self._placeholder("01", title)

        frame = frame.sort_values("count", ascending=False)
        head = frame.head(8)
        labels = [_truncate(value, 32) for value in head["category"].tolist()]
        values = head["count"].astype(float).tolist()
        rest = float(frame["count"].iloc[8:].sum())
        if rest > 0:
            labels.append("Прочие")
            values.append(rest)
        total = sum(values) or 1.0

        figure, axis = plt.subplots(figsize=(10.0, 7.0))
        wedges, _texts, _autotexts = axis.pie(
            values,
            colors=_palette(len(values)),
            startangle=90,
            counterclock=False,
            autopct=lambda pct: f"{pct:.1f}%",
            pctdistance=0.78,
            textprops={"fontsize": 9, "color": "white", "fontweight": "bold"},
            wedgeprops={"edgecolor": "white", "linewidth": 1.2},
        )
        axis.set_title(title)
        axis.axis("equal")
        legend_labels = [
            f"{label} — {_format_number(value)} ({value / total * 100:.1f}%)"
            for label, value in zip(labels, values)
        ]
        axis.legend(
            wedges,
            legend_labels,
            title="Категории (вакансий, доля)",
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=True,
            fontsize=9,
            title_fontsize=10,
        )
        return self._save_chart(figure, "01")

    # -- 02: средняя зарплата по категориям -----------------------------------
    def _chart_02(self, context: Mapping[str, Any]) -> Path:
        """Горизонтальная столбчатая диаграмма средней зарплаты по категориям."""
        title = CHART_TITLES["02"]
        frame = self._stats_frame(context, "by_category", ("category", "avg_salary"))
        frame = frame.assign(avg_salary=_numeric_series(frame, "avg_salary"))
        frame = frame.dropna(subset=["avg_salary"])
        frame = frame[frame["avg_salary"] > 0].sort_values("avg_salary").tail(15)
        if frame.empty:
            return self._placeholder("02", title)

        labels = [_truncate(value, 32) for value in frame["category"].tolist()]
        figure, axis = plt.subplots(figsize=(11.0, 7.0))
        self._barh(
            axis,
            labels,
            frame["avg_salary"].astype(float).tolist(),
            _palette(len(frame)),
        )
        axis.set_xlabel("Средняя зарплата, руб.")
        axis.set_ylabel("Категория профессии")
        axis.set_title(title)
        _style_salary_axis(axis.xaxis)
        maximum = float(frame["avg_salary"].max())
        axis.set_xlim(0, maximum * 1.18 if maximum > 0 else 1)
        return self._save_chart(figure, "02")

    # -- 03: топ-15 профессий -------------------------------------------------
    def _chart_03(self, context: Mapping[str, Any]) -> Path:
        """Топ-15 самых востребованных профессий по числу вакансий."""
        title = CHART_TITLES["03"]
        frame = self._stats_frame(context, "top_professions", ("job_name", "count", "avg_salary"))
        frame = frame.assign(count=_numeric_series(frame, "count")).dropna(subset=["count"])
        frame = frame[frame["count"] > 0].sort_values("count", ascending=False).head(15)
        if frame.empty:
            return self._placeholder("03", title)

        frame = frame.iloc[::-1]
        labels = [_truncate(value, 38) for value in frame["job_name"].tolist()]
        values = frame["count"].astype(float).tolist()
        figure, axis = plt.subplots(figsize=(11.0, 7.0))
        self._barh(axis, labels, values, _palette(len(frame)))
        axis.set_xlabel("Количество вакансий")
        axis.set_ylabel("Профессия")
        axis.set_title(title)
        return self._save_chart(figure, "03")

    # -- 04: топ-15 работодателей ---------------------------------------------
    def _chart_04(self, context: Mapping[str, Any]) -> Path:
        """Топ-15 работодателей по количеству вакансий."""
        title = CHART_TITLES["04"]
        frame = self._stats_frame(
            context, "top_employers", ("employer_name", "count", "avg_salary")
        )
        frame = frame.assign(count=_numeric_series(frame, "count")).dropna(subset=["count"])
        frame = frame[frame["count"] > 0].sort_values("count", ascending=False).head(15)
        if frame.empty:
            return self._placeholder("04", title)

        frame = frame.iloc[::-1]
        labels = [_truncate(value, 38) for value in frame["employer_name"].tolist()]
        values = frame["count"].astype(float).tolist()
        figure, axis = plt.subplots(figsize=(11.0, 7.0))
        self._barh(axis, labels, values, _palette(len(frame)))
        axis.set_xlabel("Количество вакансий")
        axis.set_ylabel("Работодатель")
        axis.set_title(title)
        return self._save_chart(figure, "04")

    # -- 05: банки и банкоматы ------------------------------------------------
    def _chart_05(self, context: Mapping[str, Any]) -> Path:
        """Соотношение банков и банкоматов (круговая диаграмма)."""
        title = CHART_TITLES["05"]
        frame = self._stats_frame(context, "infrastructure_counts", ("object_type", "count"))
        counts: dict[str, float] = {}
        if not frame.empty:
            for record in frame.to_dict("records"):
                key = _text(record.get("object_type"))
                counts[key] = _coerce_float(record.get("count")) or 0.0
        bank = counts.get("bank", 0.0)
        atm = counts.get("atm", 0.0)
        total = bank + atm

        figure, axis = plt.subplots(figsize=(10.0, 6.5))
        if total <= 0:
            axis.pie(
                [1.0],
                labels=["Нет данных"],
                colors=[_FOLIUM_TO_CSS["lightgray"]],
                startangle=90,
                wedgeprops={"edgecolor": "white", "linewidth": 1.5},
                textprops={"fontsize": 12},
            )
            axis.set_title(title)
            axis.axis("equal")
            return self._save_chart(figure, "05")

        labels = [
            f"{OSM_CATEGORY_TITLES['bank']} ({_format_number(bank)})",
            f"{OSM_CATEGORY_TITLES['atm']} ({_format_number(atm)})",
        ]
        colors = [_layer_color("bank"), _layer_color("atm")]
        values = [bank, atm]
        axis.pie(
            values,
            labels=labels,
            colors=colors,
            startangle=90,
            counterclock=False,
            autopct=lambda pct: f"{pct:.1f}%",
            textprops={"fontsize": 12},
            wedgeprops={"edgecolor": "white", "linewidth": 1.5},
        )
        axis.set_title(title)
        axis.axis("equal")
        return self._save_chart(figure, "05")

    # -- 06: объекты инфраструктуры по категориям -----------------------------
    def _chart_06(self, context: Mapping[str, Any]) -> Path:
        """Количество объектов инфраструктуры по пяти категориям OSM."""
        title = CHART_TITLES["06"]
        frame = self._stats_frame(context, "infrastructure_counts", ("object_type", "count"))
        counts: dict[str, float] = {}
        if not frame.empty:
            for record in frame.to_dict("records"):
                counts[_text(record.get("object_type"))] = (
                    _coerce_float(record.get("count")) or 0.0
                )
        labels = [OSM_CATEGORY_TITLES.get(kind, kind) for kind in OSM_LAYER_ORDER]
        values = [counts.get(kind, 0.0) for kind in OSM_LAYER_ORDER]
        if sum(values) <= 0:
            return self._placeholder("06", title)

        figure, axis = plt.subplots(figsize=(11.0, 6.5))
        bars = axis.bar(
            labels,
            values,
            color=[_layer_color(kind) for kind in OSM_LAYER_ORDER],
        )
        axis.bar_label(
            bars,
            labels=[_format_number(value) for value in values],
            padding=3,
            fontsize=9,
        )
        axis.set_xlabel("Тип объекта")
        axis.set_ylabel("Количество объектов")
        axis.set_title(title)
        axis.grid(axis="y")
        axis.grid(axis="x", visible=False)
        axis.tick_params(axis="x", labelsize=9)
        return self._save_chart(figure, "06")

    # -- 07: гистограмма распределения зарплат --------------------------------
    def _chart_07(self, context: Mapping[str, Any]) -> Path:
        """Гистограмма зарплат с линиями медианы и среднего (выбросы отсечены)."""
        title = CHART_TITLES["07"]
        vacancies = self._frame(context, "vacancies", _VACANCY_COLUMNS)
        salary = _salary_values(vacancies).replace([np.inf, -np.inf], np.nan).dropna()
        salary = salary[salary > 0]
        if salary.empty:
            return self._placeholder("07", title)

        lower = float(salary.quantile(_SALARY_PERCENTILES[0] / 100.0))
        upper = float(salary.quantile(_SALARY_PERCENTILES[1] / 100.0))
        if not math.isfinite(lower) or not math.isfinite(upper) or upper <= lower:
            lower = float(salary.min())
            upper = float(salary.max())
        if upper <= lower:
            upper = lower + 1.0
        clipped = salary.clip(lower, upper)
        mean_value = float(salary.mean())
        median_value = float(salary.median())

        figure, axis = plt.subplots(figsize=(11.0, 6.5))
        axis.hist(
            clipped,
            bins=30,
            color="#4c72b0",
            edgecolor="white",
            alpha=0.85,
        )
        axis.axvline(
            median_value,
            color="#dd8452",
            linestyle="-",
            linewidth=2.0,
            label=f"Медиана: {_format_salary(median_value)}",
        )
        axis.axvline(
            mean_value,
            color="#c44e52",
            linestyle="--",
            linewidth=2.0,
            label=f"Среднее: {_format_salary(mean_value)}",
        )
        axis.set_xlabel("Зарплата, руб.")
        axis.set_ylabel("Количество вакансий")
        axis.set_title(title)
        _style_salary_axis(axis.xaxis)
        axis.legend(loc="upper right")
        axis.grid(axis="y")
        axis.grid(axis="x", visible=False)
        return self._save_chart(figure, "07")

    # -- 08: распределение вакансий по городам --------------------------------
    def _chart_08(self, context: Mapping[str, Any]) -> Path:
        """Топ-15 городов по количеству вакансий (горизонтальные столбцы)."""
        title = CHART_TITLES["08"]
        frame = self._stats_frame(context, "by_city", ("city", "count", "avg_salary"))
        frame = frame.assign(count=_numeric_series(frame, "count")).dropna(subset=["count"])
        frame = frame[frame["count"] > 0].sort_values("count", ascending=False).head(15)
        if frame.empty:
            return self._placeholder("08", title)

        frame = frame.iloc[::-1]
        labels = [_truncate(value, 26) for value in frame["city"].tolist()]
        values = frame["count"].astype(float).tolist()
        figure, axis = plt.subplots(figsize=(11.0, 7.0))
        self._barh(axis, labels, values, _palette(len(frame)))
        axis.set_xlabel("Количество вакансий")
        axis.set_ylabel("Город")
        axis.set_title(title)
        return self._save_chart(figure, "08")

    # -- 09: средняя зарплата по городам --------------------------------------
    def _chart_09(self, context: Mapping[str, Any]) -> Path:
        """Средняя зарплата по 15 городам с наибольшим числом вакансий."""
        title = CHART_TITLES["09"]
        frame = self._stats_frame(context, "by_city", ("city", "count", "avg_salary"))
        frame = frame.assign(
            count=_numeric_series(frame, "count"),
            avg_salary=_numeric_series(frame, "avg_salary"),
        )
        frame = frame.dropna(subset=["count", "avg_salary"])
        frame = frame[(frame["count"] > 0) & (frame["avg_salary"] > 0)]
        if frame.empty:
            return self._placeholder("09", title)

        frame = frame.sort_values("count", ascending=False).head(15)
        frame = frame.sort_values("avg_salary")
        labels = [_truncate(value, 26) for value in frame["city"].tolist()]
        values = frame["avg_salary"].astype(float).tolist()
        figure, axis = plt.subplots(figsize=(11.0, 7.0))
        self._barh(axis, labels, values, _palette(len(frame)))
        axis.set_xlabel("Средняя зарплата, руб.")
        axis.set_ylabel("Город")
        axis.set_title(title)
        _style_salary_axis(axis.xaxis)
        maximum = max(values) if values else 0.0
        axis.set_xlim(0, maximum * 1.18 if maximum > 0 else 1)
        return self._save_chart(figure, "09")

    # -- 10: категории профессий по типам объектов ----------------------------
    def _chart_10(self, context: Mapping[str, Any]) -> Path:
        """Stacked bar категорий профессий по типам объектов (топ-8 категорий)."""
        title = CHART_TITLES["10"]
        frame = self._stats_frame(
            context, "object_professions", ("object_type", "category", "count", "avg_salary")
        )
        frame = frame.assign(count=_numeric_series(frame, "count")).dropna(subset=["count"])
        frame = frame[frame["count"] > 0]
        if frame.empty:
            return self._chart_10_heatmap(frame, title)

        pivot = frame.pivot_table(
            index="object_type",
            columns="category",
            values="count",
            aggfunc="sum",
            fill_value=0.0,
        )
        if pivot.empty or float(np.nansum(pivot.to_numpy(dtype=float))) <= 0:
            return self._chart_10_heatmap(frame, title)

        top_categories = (
            pivot.sum(axis=0).sort_values(ascending=False).head(8).index.tolist()
        )
        pivot = pivot[top_categories]
        ordered_index = [kind for kind in OSM_LAYER_ORDER if kind in pivot.index]
        ordered_index += [kind for kind in pivot.index if kind not in ordered_index]
        pivot = pivot.loc[ordered_index]

        figure, axis = plt.subplots(figsize=(12.0, 7.0))
        colors = _palette(len(pivot.columns))
        bottom = np.zeros(len(pivot), dtype=float)
        tick_labels = [_layer_title(kind) for kind in pivot.index]
        for position, category in enumerate(pivot.columns):
            values = pivot[category].to_numpy(dtype=float)
            axis.bar(
                tick_labels,
                values,
                bottom=bottom,
                color=colors[position],
                edgecolor="white",
                linewidth=0.8,
                label=_truncate(category, 28),
            )
            bottom += values
        axis.set_xlabel("Тип объекта")
        axis.set_ylabel("Количество вакансий")
        axis.set_title(title)
        axis.set_ylim(0, float(bottom.max()) * 1.38 if len(bottom) else 1.0)
        axis.grid(axis="y")
        axis.grid(axis="x", visible=False)
        axis.tick_params(axis="x", labelsize=9)
        axis.legend(
            title="Категории профессий",
            fontsize=8,
            title_fontsize=9,
            ncol=2,
            loc="upper right",
        )
        return self._save_chart(figure, "10")

    def _chart_10_heatmap(self, frame: pd.DataFrame, title: str) -> Path:
        """Резервный вариант графика 10 — тепловая карта тех же данных."""
        figure, axis = plt.subplots(figsize=(12.0, 7.0))
        if frame.empty or float(np.nansum(_numeric_series(frame, "count"))) <= 0:
            axis.imshow(np.full((1, 1), np.nan), cmap="YlGnBu")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.text(
                0.5,
                0.5,
                "Нет данных для построения графика",
                transform=axis.transAxes,
                ha="center",
                va="center",
                fontsize=18,
                color="#555555",
            )
            axis.set_title(title)
            return self._save_chart(figure, "10")

        pivot = frame.pivot_table(
            index="object_type",
            columns="category",
            values="count",
            aggfunc="sum",
            fill_value=0.0,
        )
        ordered_index = [kind for kind in OSM_LAYER_ORDER if kind in pivot.index]
        ordered_index += [kind for kind in pivot.index if kind not in ordered_index]
        pivot = pivot.loc[ordered_index]
        sns.heatmap(
            pivot,
            annot=True,
            fmt=".0f",
            cmap="YlGnBu",
            linewidths=0.5,
            ax=axis,
            cbar_kws={"label": "Количество вакансий"},
        )
        axis.set_yticks(
            np.arange(len(pivot.index)) + 0.5,
            [_layer_title(kind) for kind in pivot.index],
        )
        axis.set_xticks(
            np.arange(len(pivot.columns)) + 0.5,
            [_truncate(category, 24) for category in pivot.columns],
            rotation=40,
            ha="right",
        )
        axis.set_xlabel("Категория профессии")
        axis.set_ylabel("Тип объекта")
        axis.set_title(title)
        return self._save_chart(figure, "10")

    # -- 11: топ-20 объектов по числу вакансий --------------------------------
    def _chart_11(self, context: Mapping[str, Any]) -> Path:
        """Топ-20 объектов инфраструктуры по количеству связанных вакансий."""
        title = CHART_TITLES["11"]
        frame = self._stats_frame(context, "objects", _OBJECTS_COLUMNS)
        frame = frame.assign(
            vacancy_count=_numeric_series(frame, "vacancy_count")
        ).dropna(subset=["vacancy_count"])
        frame = frame[frame["vacancy_count"] > 0]
        frame = frame.sort_values("vacancy_count", ascending=False).head(20)
        if frame.empty:
            return self._placeholder("11", title)

        labels = self._object_labels(frame, context)
        colors = [_layer_color(kind) for kind in frame["object_type"].tolist()]
        figure, axis = plt.subplots(figsize=(11.0, 7.0))
        self._barh(axis, labels, frame["vacancy_count"].astype(float).tolist(), colors)
        axis.set_xlabel("Количество вакансий")
        axis.set_ylabel("Объект инфраструктуры")
        axis.set_title(title)
        return self._save_chart(figure, "11")

    # -- 12: топ-20 объектов по средней зарплате ------------------------------
    def _chart_12(self, context: Mapping[str, Any]) -> Path:
        """Топ-20 объектов по средней зарплате связанных вакансий."""
        title = CHART_TITLES["12"]
        frame = self._stats_frame(context, "objects", _OBJECTS_COLUMNS)
        frame = frame.assign(
            avg_salary=_numeric_series(frame, "avg_salary"),
            vacancy_count=_numeric_series(frame, "vacancy_count"),
        )
        frame = frame.dropna(subset=["avg_salary", "vacancy_count"])
        frame = frame[(frame["avg_salary"] > 0) & (frame["vacancy_count"] > 0)]
        frame = frame.sort_values("avg_salary", ascending=False).head(20)
        if frame.empty:
            return self._placeholder("12", title)

        labels = self._object_labels(frame, context)
        values = frame["avg_salary"].astype(float).tolist()
        colors = [_layer_color(kind) for kind in frame["object_type"].tolist()]
        figure, axis = plt.subplots(figsize=(11.0, 7.0))
        self._barh(axis, labels, values, colors)
        axis.set_xlabel("Средняя зарплата, руб.")
        axis.set_ylabel("Объект инфраструктуры")
        axis.set_title(title)
        _style_salary_axis(axis.xaxis)
        maximum = max(values) if values else 0.0
        axis.set_xlim(0, maximum * 1.18 if maximum > 0 else 1)
        return self._save_chart(figure, "12")

    # -- 13: требования к опыту -----------------------------------------------
    def _chart_13(self, context: Mapping[str, Any]) -> Path:
        """Распределение вакансий по требуемому опыту работы."""
        title = CHART_TITLES["13"]
        frame = self._stats_frame(
            context, "by_experience", ("experience_label", "count", "avg_salary")
        )
        frame = frame.assign(count=_numeric_series(frame, "count")).dropna(subset=["count"])
        frame = frame[frame["count"] > 0]
        if frame.empty:
            return self._placeholder("13", title)

        labels = [_truncate(value, 24) for value in frame["experience_label"].tolist()]
        values = frame["count"].astype(float).tolist()
        figure, axis = plt.subplots(figsize=(10.0, 6.0))
        bars = axis.bar(labels, values, color=_palette(len(frame)))
        axis.bar_label(
            bars,
            labels=[_format_number(value) for value in values],
            padding=3,
            fontsize=9,
        )
        axis.set_xlabel("Требуемый опыт")
        axis.set_ylabel("Количество вакансий")
        axis.set_title(title)
        axis.grid(axis="y")
        axis.grid(axis="x", visible=False)
        axis.tick_params(axis="x", labelsize=9)
        return self._save_chart(figure, "13")

    # -- 14: требования к образованию -----------------------------------------
    def _chart_14(self, context: Mapping[str, Any]) -> Path:
        """Распределение вакансий по требуемому уровню образования."""
        title = CHART_TITLES["14"]
        frame = self._stats_frame(context, "by_education", ("education", "count", "avg_salary"))
        frame = frame.assign(count=_numeric_series(frame, "count")).dropna(subset=["count"])
        frame = frame[frame["count"] > 0].sort_values("count", ascending=False).head(15)
        if frame.empty:
            return self._placeholder("14", title)

        frame = frame.iloc[::-1]
        labels = [_truncate(value, 34) for value in frame["education"].tolist()]
        values = frame["count"].astype(float).tolist()
        figure, axis = plt.subplots(figsize=(11.0, 6.5))
        self._barh(axis, labels, values, _palette(len(frame)))
        axis.set_xlabel("Количество вакансий")
        axis.set_ylabel("Уровень образования")
        axis.set_title(title)
        return self._save_chart(figure, "14")

    # -- 15: ящик с усами по категориям ---------------------------------------
    def _chart_15(self, context: Mapping[str, Any]) -> Path:
        """Boxplot зарплат по 10 самым массовым категориям профессий."""
        title = CHART_TITLES["15"]
        vacancies = self._frame(context, "vacancies", _VACANCY_COLUMNS)
        if vacancies.empty:
            return self._placeholder("15", title)

        salary = _salary_values(vacancies)
        prepared = pd.DataFrame(
            {
                "category": vacancies["category"].astype("object"),
                "salary": salary,
            }
        )
        prepared = prepared.dropna(subset=["category", "salary"])
        prepared = prepared[prepared["salary"] > 0]
        if prepared.empty:
            return self._placeholder("15", title)

        top_categories = prepared["category"].value_counts().head(10).index.tolist()
        groups = [
            prepared.loc[prepared["category"] == category, "salary"].to_numpy(dtype=float)
            for category in top_categories
        ]
        groups = [group for group in groups if len(group)]
        if not groups:
            return self._placeholder("15", title)
        labels = [_truncate(category, 24) for category in top_categories]

        figure, axis = plt.subplots(figsize=(12.0, 7.0))
        boxplot = axis.boxplot(
            groups,
            showfliers=True,
            patch_artist=True,
            widths=0.6,
            medianprops={"color": "#1a1a1a", "linewidth": 1.6},
            whiskerprops={"color": "#666666", "linewidth": 1.1},
            capprops={"color": "#666666", "linewidth": 1.1},
            flierprops={
                "marker": "o",
                "markersize": 3,
                "markerfacecolor": "#c44e52",
                "markeredgecolor": "none",
                "alpha": 0.45,
            },
        )
        for patch, color in zip(boxplot["boxes"], _palette(len(groups))):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
            patch.set_edgecolor("#444444")
        axis.set_xticks(np.arange(1, len(labels) + 1), labels, rotation=30, ha="right")
        axis.set_xlabel("Категория профессии")
        axis.set_ylabel("Зарплата, руб.")
        axis.set_title(title)
        _style_salary_axis(axis.yaxis)
        axis.grid(axis="y")
        axis.grid(axis="x", visible=False)
        return self._save_chart(figure, "15")

    # -- 16: связанные вакансии по типам объектов -----------------------------
    def _chart_16(self, context: Mapping[str, Any]) -> Path:
        """Столбцы числа связок по типам объектов + линия средней зарплаты."""
        title = CHART_TITLES["16"]
        frame = self._stats_frame(
            context, "matched_by_type", ("object_type", "count", "avg_salary")
        )
        frame = frame.assign(
            count=_numeric_series(frame, "count"),
            avg_salary=_numeric_series(frame, "avg_salary"),
        )
        frame = frame.dropna(subset=["count"])
        frame = frame[frame["count"] > 0]
        if frame.empty:
            return self._placeholder("16", title)

        order = {kind: position for position, kind in enumerate(OSM_LAYER_ORDER)}
        frame = frame.assign(
            __order=frame["object_type"].map(lambda kind: order.get(_text(kind), len(order)))
        ).sort_values("__order")

        labels = [_layer_title(kind) for kind in frame["object_type"].tolist()]
        counts = frame["count"].astype(float).tolist()
        colors = [_layer_color(kind) for kind in frame["object_type"].tolist()]
        salaries = frame["avg_salary"].to_numpy(dtype=float)

        figure, axis = plt.subplots(figsize=(11.0, 6.5))
        bars = axis.bar(labels, counts, color=colors, label="Связанных вакансий")
        axis.bar_label(
            bars,
            labels=[_format_number(value) for value in counts],
            padding=3,
            fontsize=9,
        )
        axis.set_xlabel("Тип объекта")
        axis.set_ylabel("Количество связанных вакансий")
        axis.set_title(title)
        axis.set_ylim(0, max(counts) * 1.35 if counts else 1.0)
        axis.grid(axis="y")
        axis.grid(axis="x", visible=False)
        axis.tick_params(axis="x", labelsize=9)

        handles, legend_labels = axis.get_legend_handles_labels()
        valid = np.isfinite(salaries) & (salaries > 0)
        if bool(valid.any()):
            salary_axis = axis.twinx()
            positions = np.arange(len(labels), dtype=float)
            salary_axis.plot(
                positions[valid],
                salaries[valid],
                marker="o",
                markersize=6,
                linewidth=2.0,
                color="#c44e52",
                label="Средняя зарплата",
            )
            salary_axis.set_ylabel("Средняя зарплата, руб.")
            salary_axis.grid(False)
            _style_salary_axis(salary_axis.yaxis)
            salary_handles, salary_legend = salary_axis.get_legend_handles_labels()
            handles += salary_handles
            legend_labels += salary_legend
        axis.legend(handles, legend_labels, loc="upper right")
        return self._save_chart(figure, "16")

    @staticmethod
    def _object_labels(frame: pd.DataFrame, context: Mapping[str, Any]) -> list[str]:
        """Различать филиалы одной сети: адрес либо координаты точки."""
        records = frame.to_dict("records")
        labels = [ChartVisualizer._object_label(record) for record in records]
        counts = pd.Series(labels, dtype=object).value_counts()
        infrastructure = context.get("infrastructure")
        addresses = {}
        if isinstance(infrastructure, pd.DataFrame):
            addresses = {str(row.get("object_id", row.get("osm_id"))): _text(row.get("address")) for row in infrastructure.to_dict("records")}
        result = []
        for record, label in zip(records, labels):
            if counts[label] > 1:
                detail = addresses.get(str(record.get("object_id")))
                if not detail:
                    detail = f"{float(record.get('lat', 0)):.4f}, {float(record.get('lon', 0)):.4f}"
                label += " · " + _truncate(detail, 34)
            if label in result:
                label += f" · точка {len(result) + 1}"
            result.append(label)
        return result

    @staticmethod
    def _object_label(record: Mapping[str, Any]) -> str:
        """Подпись объекта на графике: название и, если есть, город."""
        name = _truncate(record.get("object_name"), 30)
        city = _truncate(record.get("city"), 16)
        if not name:
            name = "Объект без названия"
        return f"{name} ({city})" if city else name


# ---------------------------------------------------------------------------
# Визуализатор карты
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class _MapObject:
    """Нормализованная запись объекта для карты (внутренняя структура)."""

    name: str
    object_type: str
    lat: float
    lon: float
    address: str = ""
    city: str = ""
    vacancy_count: int = 0
    avg_salary: float | None = None
    professions: str = ""
    object_id: str = ""
    city_method: str = ""


class MapVisualizer(BaseVisualizer):
    """Интерактивная карта Folium с пятью слоями и тепловой картой зарплат.

    Карта содержит:

    * базовый слой CartoDB positron с центром региона из конфигурации;
    * по одному ``FeatureGroup`` на каждый тип объекта (порядок
      :data:`config.OSM_LAYER_ORDER`) с цветными маркерами и HTML-popup;
    * тепловую карту средних зарплат (синий → красный);
    * легенду с цветовой кодировкой, счётчиками и шкалой зарплат;
    * заголовок карты и управление слоями (``LayerControl``).

    Результат сохраняется как ``<region.key>_map.html``.
    """

    LAYER_ORDER: ClassVar[tuple[str, ...]] = OSM_LAYER_ORDER

    # -- публичный контракт --------------------------------------------------
    def visualize(self, context: Mapping[str, Any]) -> Path:
        """Построить карту и вернуть путь к HTML-файлу."""
        prepared = self._prepare_context(context)
        region = self._region(prepared)
        raw_objects = self._collect_raw_objects(prepared)
        records, counters = self._normalize_objects(raw_objects, region)
        self.logger.info(
            "Карта %s: объектов в источнике %d, отрисовано %d "
            "(отброшено: без координат %d, вне региона %d, дубликаты %d, "
            "неизвестный тип %d)",
            region.key,
            counters["total"],
            len(records),
            counters["bad_coords"],
            counters["outside"],
            counters["duplicates"],
            counters["unknown_type"],
        )

        folium_map = folium.Map(
            location=[region.center_lat, region.center_lon],
            zoom_start=region.zoom_start,
            tiles=MAP_TILES,
            attr=MAP_TILE_ATTRIBUTION,
            control_scale=True,
        )
        self._add_object_layers(folium_map, records)
        salary_range = self._add_heat_layer(folium_map, records)
        self._add_title(folium_map, region, records, self._stats(prepared).get("summary", {}))
        self._add_legend(folium_map, records, salary_range)
        if not records:
            self._add_empty_message(folium_map, region)
        folium.LayerControl(collapsed=False, position="topright").add_to(folium_map)

        path = self.output_dir / f"{region.key}_map.html"
        folium_map.save(str(path))
        self.logger.info(
            "Интерактивная карта сохранена: %s (%.1f КБ)",
            path,
            path.stat().st_size / 1024,
        )
        return path

    # -- сбор и нормализация данных ------------------------------------------
    def _collect_raw_objects(self, context: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Собрать «сырые» записи объектов из ``stats["objects"]`` или инфраструктуры."""
        objects_frame = self._stats_frame(context, "objects", _OBJECTS_COLUMNS)
        infrastructure = self._frame(context, "infrastructure", _INFRASTRUCTURE_COLUMNS)
        addresses_by_coords, addresses_by_name = self._address_index(infrastructure)

        rows: list[dict[str, Any]] = []
        city_methods = {str(record.get("osm_id", record.get("object_id"))): _text(record.get("city_method")) for record in infrastructure.to_dict("records")}
        if not objects_frame.empty:
            for record in objects_frame.to_dict("records"):
                lat = _coerce_float(record.get("lat"))
                lon = _coerce_float(record.get("lon"))
                points = (self._coord_key(lat, lon),)
                address = self._lookup_address(
                    record.get("object_name"),
                    points,
                    addresses_by_coords,
                    addresses_by_name,
                )
                rows.append(
                    {
                        "name": record.get("object_name"),
                        "object_id": record.get("object_id"),
                        "city_method": city_methods.get(str(record.get("object_id")), ""),
                        "object_type": record.get("object_type"),
                        "lat": lat,
                        "lon": lon,
                        "address": address,
                        "city": _text(record.get("city")),
                        "vacancy_count": _coerce_int(record.get("vacancy_count")),
                        "avg_salary": _coerce_float(record.get("avg_salary")),
                        "professions": _text(record.get("professions")),
                    }
                )
            self.logger.debug("Источник объектов карты: stats['objects'] (%d)", len(rows))
            return rows

        if not infrastructure.empty:
            for record in infrastructure.to_dict("records"):
                lat = _coerce_float(record.get("lat"))
                lon = _coerce_float(record.get("lon"))
                rows.append(
                    {
                        "name": record.get("name"),
                        "object_id": record.get("osm_id", record.get("object_id")),
                        "city_method": record.get("city_method"),
                        "object_type": record.get("object_type"),
                        "lat": lat,
                        "lon": lon,
                        "address": _text(record.get("address")),
                        "city": "",
                        "vacancy_count": 0,
                        "avg_salary": None,
                        "professions": "",
                    }
                )
            self.logger.debug(
                "Источник объектов карты: infrastructure (%d)", len(rows)
            )
        return rows

    @staticmethod
    def _coord_key(lat: float | None, lon: float | None) -> tuple[float, float] | None:
        """Ключ координат с округлением (устойчивость к float-дрейфу)."""
        if lat is None or lon is None:
            return None
        return (round(lat, 5), round(lon, 5))

    @staticmethod
    def _address_index(
        infrastructure: pd.DataFrame,
    ) -> tuple[dict[tuple[float, float], str], dict[str, str]]:
        """Индексы адресов объектов: по координатам и по названию."""
        by_coords: dict[tuple[float, float], str] = {}
        by_name: dict[str, str] = {}
        if infrastructure is None or infrastructure.empty:
            return by_coords, by_name
        for record in infrastructure.to_dict("records"):
            address = _text(record.get("address"))
            if not address:
                continue
            lat = _coerce_float(record.get("lat"))
            lon = _coerce_float(record.get("lon"))
            if lat is not None and lon is not None:
                by_coords[(round(lat, 5), round(lon, 5))] = address
            name = _text(record.get("name")).casefold()
            if name:
                by_name.setdefault(name, address)
        return by_coords, by_name

    @staticmethod
    def _lookup_address(
        name: Any,
        points: Sequence[tuple[float, float] | None],
        by_coords: Mapping[tuple[float, float], str],
        by_name: Mapping[str, str],
    ) -> str:
        """Найти адрес объекта по координатам, затем по названию."""
        for point in points:
            if point is not None and point in by_coords:
                return by_coords[point]
        return ""

    def _normalize_objects(
        self,
        raw_objects: Sequence[Mapping[str, Any]],
        region: RegionConfig,
    ) -> tuple[list[_MapObject], dict[str, int]]:
        """Отфильтровать дубликаты, битые координаты и точки вне региона."""
        counters = {
            "total": len(raw_objects),
            "bad_coords": 0,
            "outside": 0,
            "duplicates": 0,
            "unknown_type": 0,
        }
        seen: set[tuple[str, str, float, float]] = set()
        records: list[_MapObject] = []
        outside_samples: list[str] = []
        for item in raw_objects:
            object_type = _text(item.get("object_type")).lower()
            if object_type not in OSM_LAYER_ORDER:
                counters["unknown_type"] += 1
                continue
            lat = _coerce_float(item.get("lat"))
            lon = _coerce_float(item.get("lon"))
            if lat is None or lon is None:
                counters["bad_coords"] += 1
                continue
            if not region.is_inside(lat, lon, margin=0.0):
                counters["outside"] += 1
                if len(outside_samples) < 3:
                    outside_samples.append(_text(item.get("name")) or "без названия")
                continue
            name = _text(item.get("name")) or "Объект без названия"
            dedupe_key = _text(item.get("object_id")) or (object_type, name.casefold(), round(lat, 5), round(lon, 5))
            if dedupe_key in seen:
                counters["duplicates"] += 1
                continue
            seen.add(dedupe_key)
            records.append(
                _MapObject(
                    name=name,
                    object_id=_text(item.get("object_id")),
                    city_method=_text(item.get("city_method")),
                    object_type=object_type,
                    lat=lat,
                    lon=lon,
                    address=_text(item.get("address")),
                    city=_text(item.get("city")),
                    vacancy_count=_coerce_int(item.get("vacancy_count")),
                    avg_salary=_coerce_float(item.get("avg_salary")),
                    professions=_text(item.get("professions")),
                )
            )

        if counters["bad_coords"]:
            self.logger.warning(
                "Пропущено объектов с некорректными координатами: %d",
                counters["bad_coords"],
            )
        if counters["outside"]:
            self.logger.warning(
                "Пропущено объектов вне bbox региона %s: %d (примеры: %s)",
                region.key,
                counters["outside"],
                ", ".join(outside_samples),
            )
        if counters["duplicates"]:
            self.logger.debug("Пропущено дубликатов объектов: %d", counters["duplicates"])
        if counters["unknown_type"]:
            self.logger.warning(
                "Пропущено объектов с неизвестным типом: %d", counters["unknown_type"]
            )
        return records, counters

    # -- слои карты ----------------------------------------------------------
    def _add_object_layers(
        self,
        folium_map: folium.Map,
        records: Sequence[_MapObject],
    ) -> dict[str, folium.FeatureGroup]:
        """Добавить пять слоёв маркеров (по одному на тип объекта)."""
        grouped: dict[str, list[_MapObject]] = {kind: [] for kind in OSM_LAYER_ORDER}
        for record in records:
            grouped.setdefault(record.object_type, []).append(record)

        groups: dict[str, folium.FeatureGroup] = {}
        for kind in OSM_LAYER_ORDER:
            items = grouped.get(kind, [])
            title = _layer_title(kind)
            group = folium.FeatureGroup(name=f"{title} — {len(items)}")
            for record in items:
                folium.Marker(
                    location=[record.lat, record.lon],
                    tooltip=folium.Tooltip(_map_html_text(record.name)),
                    popup=folium.Popup(self._popup_html(record), max_width=340),
                    icon=folium.Icon(
                        color=OSM_CATEGORY_COLORS.get(kind, "gray"),
                        icon=_LAYER_ICONS.get(kind, "circle"),
                        prefix="fa",
                    ),
                ).add_to(group)
            group.add_to(folium_map)
            groups[kind] = group
        return groups

    def _popup_html(self, record: _MapObject) -> str:
        """HTML всплывающего окна объекта (все значения экранируются)."""
        salary = (
            "нет данных"
            if record.avg_salary is None
            else f"{_format_number(record.avg_salary)} руб."
        )
        professions = _truncate(record.professions, 240) if record.professions else "нет данных"
        rows = [
            ("Тип", _layer_title(record.object_type)),
            ("Город", (record.city + " (ближайший центр)") if record.city and record.city_method == "nearest_city" else record.city or "не указан"),
            ("Адрес", record.address or "не указан"),
            ("Вакансий (вероятные связи)", _format_number(record.vacancy_count)),
            ("Средняя зарплата", salary),
            ("Профсостав вакансий", professions),
            ("Координаты", f"{record.lat:.5f}, {record.lon:.5f}"),
        ]
        rows_html = "".join(
            '<tr><td style="color:#666666; padding:1px 8px 1px 0; '
            'vertical-align:top; white-space:nowrap;">'
            f"{_map_html_text(label)}</td>"
            '<td style="padding:1px 0; vertical-align:top;">'
            f"{_map_html_text(value)}</td></tr>"
            for label, value in rows
        )
        return (
            '<div style="font-family: Arial, sans-serif; font-size: 12px; '
            'color: #222222; max-width: 320px;">'
            '<div style="font-weight: 700; font-size: 13px; margin-bottom: 4px;">'
            f"{_map_html_text(record.name)}</div>"
            f"<table>{rows_html}</table><p>Принадлежность вакансий требует проверки.</p>"
            "</div>"
        )

    def _add_heat_layer(
        self,
        folium_map: folium.Map,
        records: Sequence[_MapObject],
    ) -> tuple[float, float] | None:
        """Добавить слой тепловой карты средних зарплат.

        Вес точки — нормированная средняя зарплата объекта в диапазоне
        ``[0, 1]``: синий цвет соответствует минимальной зарплате выборки,
        красный — максимальной.
        """
        with_salary = [
            record
            for record in records
            if record.avg_salary is not None and record.avg_salary > 0
        ]
        group = folium.FeatureGroup(name="Тепловая карта средних зарплат")
        salary_range: tuple[float, float] | None = None
        if with_salary:
            salaries = [float(record.avg_salary) for record in with_salary if record.avg_salary is not None]
            low, high = min(salaries), max(salaries)
            salary_range = (low, high)
            span = high - low
            points = [
                [
                    record.lat,
                    record.lon,
                    round(
                        0.5
                        if span <= 0
                        else (float(record.avg_salary) - low) / span,  # type: ignore[arg-type]
                        4,
                    ),
                ]
                for record in with_salary
            ]
            HeatMap(
                points,
                radius=HEATMAP_RADIUS,
                blur=HEATMAP_BLUR,
                min_opacity=0.35,
                gradient=_HEAT_GRADIENT,
            ).add_to(group)
            self.logger.info(
                "Тепловая карта: %d объектов, диапазон зарплат %s – %s руб.",
                len(points),
                _format_number(low),
                _format_number(high),
            )
        else:
            self.logger.warning(
                "Нет объектов со средней зарплатой — тепловая карта останется пустой"
            )
        group.add_to(folium_map)
        return salary_range

    # -- заголовок, легенда, сообщения ---------------------------------------
    def _add_title(
        self,
        folium_map: folium.Map,
        region: RegionConfig,
        records: Sequence[_MapObject],
        summary: Mapping[str, Any] | None = None,
    ) -> None:
        """Титульный HTML-блок карты со сводными счётчиками."""
        summary = summary or {}
        total_vacancies = summary.get("total_vacancies", 0)
        linked = summary.get("matched_vacancy_count", 0)
        links = summary.get("total_matched", sum(record.vacancy_count for record in records))
        average = summary.get("avg_salary_total")
        subtitle = (
            f"Объектов: {_format_number(len(records))} · "
            f"вакансий: {_format_number(total_vacancies)} · "
            f"со связью: {_format_number(linked)} · связок: {_format_number(links)} · "
            f"средняя зарплата: {_format_salary(average)}"
        )
        counters = " · ".join(
            f"{_layer_title(kind)}: "
            f"{sum(1 for record in records if record.object_type == kind)}"
            for kind in OSM_LAYER_ORDER
        )
        title_html = (
            '<div style="position: fixed; top: 10px; left: 50%; '
            "transform: translateX(-50%); z-index: 9999; "
            "background: rgba(255, 255, 255, 0.94); padding: 8px 18px; "
            "border-radius: 8px; box-shadow: 0 1px 6px rgba(0, 0, 0, 0.3); "
            'font-family: Arial, sans-serif; text-align: center; '
            'pointer-events: none;">'
            '<div style="font-size: 15px; font-weight: 700; color: #1a1a1a;">'
            f"{html.escape(region.name)}: экономическая активность</div>"
            '<div style="font-size: 11px; color: #444444; margin-top: 2px;">'
            f"{html.escape(subtitle)}</div>"
            '<div style="font-size: 10px; color: #777777; margin-top: 1px;">'
            f"{html.escape(counters)}</div>"
            "</div>"
        )
        folium_map.get_root().html.add_child(folium.Element(title_html))

    def _add_legend(
        self,
        folium_map: folium.Map,
        records: Sequence[_MapObject],
        salary_range: tuple[float, float] | None,
    ) -> None:
        """Легенда в левом нижнем углу: цвета, счётчики и шкала зарплат."""
        rows_html = "".join(
            '<div style="display: flex; align-items: center; gap: 6px; '
            'margin: 2px 0;">'
            '<span style="display: inline-block; width: 12px; height: 12px; '
            "border-radius: 50%; background: "
            f"{_layer_color(kind)}; border: 1px solid rgba(0, 0, 0, 0.25);\"></span>"
            f"<span>{html.escape(_layer_title(kind))} — "
            f"{sum(1 for record in records if record.object_type == kind)}</span>"
            "</div>"
            for kind in OSM_LAYER_ORDER
        )
        if salary_range is not None:
            low, high = salary_range
            heat_html = (
                '<div style="margin-top: 8px; border-top: 1px solid #dddddd; '
                'padding-top: 6px;">'
                '<div style="font-weight: 700; margin-bottom: 3px;">'
                "Тепловая карта зарплат</div>"
                '<div style="height: 9px; border-radius: 4px; '
                "background: linear-gradient(90deg, #0000ff 0%, #00ffff 25%, "
                "#00ff00 50%, #ffff00 75%, #ff0000 100%);\"></div>"
                '<div style="display: flex; justify-content: space-between; '
                'font-size: 10px; color: #555555; margin-top: 2px;">'
                f"<span>{_format_number(low)} руб.</span>"
                f"<span>{_format_number(high)} руб.</span>"
                "</div>"
                '<div style="font-size: 10px; color: #777777; margin-top: 2px;">'
                "Интенсивность зависит от зарплаты и плотности точек. "
                "Точная сумма — в карточке объекта.</div>"
                "</div>"
            )
        else:
            heat_html = (
                '<div style="margin-top: 8px; border-top: 1px solid #dddddd; '
                'padding-top: 6px; font-size: 11px; color: #777777;">'
                "Тепловая карта: нет данных о средних зарплатах</div>"
            )
        legend_html = (
            '<div style="position: fixed; bottom: 24px; left: 12px; z-index: 9999; '
            "background: rgba(255, 255, 255, 0.94); padding: 9px 12px; "
            "border-radius: 8px; box-shadow: 0 1px 6px rgba(0, 0, 0, 0.3); "
            'font-family: Arial, sans-serif; font-size: 12px; color: #222222; '
            'max-width: 290px;">'
            '<div style="font-weight: 700; font-size: 13px; margin-bottom: 4px;">'
            "Легенда</div>"
            f"{rows_html}{heat_html}"
            "</div>"
        )
        folium_map.get_root().html.add_child(folium.Element(legend_html))

    def _add_empty_message(self, folium_map: folium.Map, region: RegionConfig) -> None:
        """Сообщение для карты без данных (карта всё равно строится)."""
        message = (
            "Данные об объектах отсутствуют. Карта построена с центром "
            f"{region.name}; слои пусты — запустите сбор данных повторно."
        )
        message_html = (
            '<div style="position: fixed; top: 86px; left: 50%; '
            "transform: translateX(-50%); z-index: 9999; "
            "background: #fff3cd; border: 1px solid #ffe08a; color: #664d03; "
            "padding: 8px 16px; border-radius: 8px; "
            'font-family: Arial, sans-serif; font-size: 12px; max-width: 520px; '
            'text-align: center;">'
            f"{html.escape(message)}</div>"
        )
        folium_map.get_root().html.add_child(folium.Element(message_html))
        folium.Marker(
            location=[region.center_lat, region.center_lon],
            tooltip="Нет данных",
            popup=folium.Popup(html.escape(message), max_width=320),
            icon=folium.Icon(color="gray", icon="info-sign"),
        ).add_to(folium_map)
