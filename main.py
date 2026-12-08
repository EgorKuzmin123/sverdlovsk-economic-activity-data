"""Оркестратор ETL-пайплайна «Экономическая активность региона».

Сквозной сценарий (Extract → Analyze → Visualize → Load):

1. справочник кредитных организаций ЦБ РФ (:class:`parsers.CBRParser`);
2. объекты инфраструктуры из OSM (:class:`parsers.OSMParser`);
3. вакансии из trudvsem / HeadHunter (:class:`parsers.TrudvsemParser` /
   :class:`parsers.HhParser`);
4. верификация банков по справочнику ЦБ (:class:`analyzers.BankAnalyzer`);
5. пространственное связывание вакансий и объектов
   (:class:`analyzers.MatchingAnalyzer`);
6. расчёт статистики (:class:`analyzers.StatisticsAnalyzer`);
7. 16 аналитических графиков (:class:`visualizers.ChartVisualizer`);
8. интерактивная карта (:class:`visualizers.MapVisualizer`).

Запуск::

    python main.py --region sverdlovsk --parser trudvsem

Дополнительно поддерживается офлайн-режим ``--parser demo``: синтетические,
но реалистичные данные по Свердловской области, позволяющие проверить весь
конвейер (включая графики и карту) без обращения к внешним API.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

import config
from analyzers import (
    BankAnalyzer,
    GeocoderModule,
    MatchingAnalyzer,
    StatisticsAnalyzer,
)
from config import REGIONS, RegionConfig, setup_logging
from data_quality import PROCESSING_VERSION, normalize_vacancies, vacancy_quality
from parsers import (
    CBRParser,
    HhParser,
    OSMParser,
    TrudvsemParser,
    TrudvsemPartitionedParser,
)
from schemas import (
    InfrastructureSchema,
    MatchedVacancySchema,
    StatisticsSchema,
    VacancySchema,
)
from visualizers import ChartVisualizer, MapVisualizer

__all__ = ["Pipeline", "PipelineArtifacts", "build_parser", "main"]

LOGGER = logging.getLogger("main")

PROCESSED_FILES: dict[str, str] = {
    "vacancies": "vacancies.csv",
    "infrastructure": "infrastructure.csv",
    "matched": "matched.csv",
    "cbr_banks": "cbr_banks.csv",
    "statistics": "statistics.csv",
    "match_candidates": "match_candidates.csv",
}


# ---------------------------------------------------------------------------
# Результат прогона
# ---------------------------------------------------------------------------
@dataclass
class PipelineArtifacts:
    """Всё, что произвёл пайплайн: таблицы, графики, карта."""

    region: RegionConfig
    parser: str
    vacancies: pd.DataFrame = field(default_factory=VacancySchema.empty)
    infrastructure: pd.DataFrame = field(default_factory=InfrastructureSchema.empty)
    matched: pd.DataFrame = field(default_factory=MatchedVacancySchema.empty)
    cbr: pd.DataFrame = field(default_factory=pd.DataFrame)
    statistics: dict[str, Any] = field(default_factory=dict)
    charts: list[Path] = field(default_factory=list)
    map_path: Path | None = None
    elapsed_s: float = 0.0

    @property
    def summary(self) -> dict[str, Any]:
        return dict(self.statistics.get("summary", {}))


# ---------------------------------------------------------------------------
# Оркестратор
# ---------------------------------------------------------------------------
class Pipeline:
    """Координатор этапов ETL.

    Класс не содержит бизнес-логики: он только связывает реализации,
    обрабатывает частичные отказы (деградация вместо падения) и сохраняет
    артефакты. Замена любого слоя не требует изменения оркестратора
    (Dependency Inversion).
    """

    def __init__(
        self,
        region_key: str = config.DEFAULT_REGION,
        parser: str = "trudvsem",
        *,
        limit: int | None = None,
        max_pages: int | None = None,
        osm_mode: str | None = None,
        osm_pbf: Path | str | None = None,
        osm_boundary: bool | None = None,
        skip_osm: bool = False,
        skip_charts: bool = False,
        skip_map: bool = False,
        no_geocode: bool = False,
        force: bool = False,
        full: bool = False,
        partitioned: bool = False,
        offline: bool = False,
        output_dir: Path | str | None = None,
        processed_dir: Path | str | None = None,
    ) -> None:
        if region_key not in REGIONS:
            raise KeyError(
                f"Неизвестный регион {region_key!r}. Доступны: {sorted(REGIONS)}"
            )
        if parser not in {"trudvsem", "hh", "auto", "demo"}:
            raise ValueError(
                f"Неизвестный парсер {parser!r}. Ожидалось trudvsem|hh|auto|demo"
            )
        self.region: RegionConfig = REGIONS[region_key]
        self.parser = "trudvsem" if full or partitioned else parser
        if offline and partitioned:
            raise ValueError("--partitioned требует сеть и несовместим с --offline")
        self.limit = limit
        self.max_pages = max_pages
        self.osm_mode = osm_mode or config.OSM_MODE
        self.osm_pbf = Path(osm_pbf) if osm_pbf is not None else None
        self.osm_boundary = (
            config.OSM_PBF_USE_BOUNDARY if osm_boundary is None else bool(osm_boundary)
        )
        self.skip_osm = skip_osm
        self.skip_charts = skip_charts
        self.skip_map = skip_map
        self.no_geocode = no_geocode
        self.force = force
        self.full = full
        self.partitioned = partitioned
        self.offline = offline
        self.output_dir = Path(output_dir) if output_dir else config.OUTPUT_DIR
        self.charts_dir = self.output_dir / "charts"
        self.maps_dir = self.output_dir / "maps"
        self.charts_dir.mkdir(parents=True, exist_ok=True)
        self.maps_dir.mkdir(parents=True, exist_ok=True)

        self.processed_dir = (
            Path(processed_dir) if processed_dir else config.PROCESSED_DIR
        )
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.meta_file = self.processed_dir / "_pipeline_meta.json"

        self._started_at = time.perf_counter()
        self._stage_started_at = self._started_at

    # -- служебное -----------------------------------------------------------
    def _stage(self, title: str) -> None:
        self._stage_started_at = time.perf_counter()
        LOGGER.info("=" * 78)
        LOGGER.info("ЭТАП: %s", title)
        LOGGER.info("=" * 78)

    def _stage_done(self) -> None:
        LOGGER.info(
            "Этап завершён за %.2f с", time.perf_counter() - self._stage_started_at
        )

    def _path(self, key: str) -> Path:
        return self.processed_dir / PROCESSED_FILES[key]

    def _save(self, key: str, frame: pd.DataFrame) -> None:
        if frame is None:
            return
        path = self._path(key)
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        LOGGER.info("Сохранено %s (%d строк) → %s", key, len(frame), path)

    def _save_statistics(self, statistics: Mapping[str, Any]) -> None:
        """Сохранить агрегаты: summary одной таблицей, остальные — отдельно."""
        summary = statistics.get("summary", {})
        if summary:
            try:
                frame = StatisticsSchema.validate_summary(summary)
            except Exception as exc:  # noqa: BLE001 - производная витрина не критична
                LOGGER.warning("summary не прошёл валидацию схемы: %s", exc)
                frame = pd.DataFrame([summary])
            self._save("statistics", frame)
        for name, value in statistics.items():
            if name == "summary":
                continue
            if isinstance(value, pd.DataFrame):
                path = self.processed_dir / f"stats_{name}.csv"
                value.to_csv(path, index=False, encoding="utf-8-sig")

    def _meta_payload(self) -> dict[str, Any]:
        return {
            "region": self.region.key,
            "parser": self.parser,
            "limit": self.limit,
            "full": self.full,
            "partitioned": self.partitioned,
            "osm_mode": self.osm_mode if self.osm_pbf is None else "pbf",
            "offline": self.offline,
            "processing_version": PROCESSING_VERSION,
        }

    @staticmethod
    def _read_meta_file(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        try:
            import json

            return dict(json.loads(path.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001 - повреждённый meta не должен ломать прогон
            return {}

    def _cache_usable(self, key: str) -> bool:
        """Можно ли переиспользовать кэш слоя без повторного сбора.

        Кэш вакансий/инфраструктуры зависит от региона и источника, поэтому
        сверяемся с meta последнего успешного прогона. Смена парсера или
        неполный предыдущий прогон (``--limit``) требуют пересбора.
        """
        if key not in {"vacancies", "infrastructure"}:
            return True
        meta = self._read_meta_file(self.meta_file)
        if not meta:
            return True
        if meta.get("region") != self.region.key:
            return False
        if key == "vacancies" and meta.get("processing_version") != PROCESSING_VERSION:
            return False
        if key == "infrastructure":
            cached_mode = meta.get("osm_mode")
            current_mode = self.osm_mode if self.osm_pbf is None else "pbf"
            if cached_mode is not None and cached_mode != current_mode:
                LOGGER.info(
                    "Кэш инфраструктуры собран в другом режиме (%s) — пересобираю",
                    cached_mode,
                )
                return False
        if key == "vacancies" and meta.get("parser") != self.parser:
            LOGGER.info(
                "Кэш вакансий относится к другому источнику (%s) — пересобираю",
                meta.get("parser"),
            )
            return False
        if key == "vacancies" and (
            bool(meta.get("full")) != self.full
            or bool(meta.get("partitioned")) != self.partitioned
        ):
            LOGGER.info("Кэш вакансий собран в другом режиме — пересобираю")
            return False
        cached_limit = meta.get("limit")
        if key == "vacancies" and self.limit != cached_limit:
            LOGGER.info("Кэш вакансий неполный (limit=%s) — пересобираю", cached_limit)
            return False
        return True

    def _read_processed(self, key: str) -> pd.DataFrame | None:
        path = self._path(key)
        if self.force or not path.exists() or not self._cache_usable(key):
            return None
        try:
            frame = pd.read_csv(path, encoding="utf-8-sig")
        except Exception as exc:  # noqa: BLE001 - кэш не должен ломать прогон
            LOGGER.warning("Не удалось прочитать кэш %s: %s", path, exc)
            return None
        LOGGER.info("Использую кэш %s (%d строк)", path.name, len(frame))
        return frame

    # -- этапы ---------------------------------------------------------------
    def _collect_cbr(self) -> pd.DataFrame:
        self._stage("Загрузка справочника кредитных организаций ЦБ РФ")
        if self.offline:
            if config.CBR_CACHE_FILE.exists():
                frame = CBRParser()._parse_xml(config.CBR_CACHE_FILE.read_bytes())
                self._save("cbr_banks", frame)
                return frame
            path = self._path("cbr_banks")
            return pd.read_csv(path, encoding="utf-8-sig", dtype={"bic": str}) if path.exists() else pd.DataFrame(columns=["name", "bic"])
        cached = self._read_processed("cbr_banks")
        if cached is not None:
            self._stage_done()
            return cached
        try:
            frame = CBRParser().parse()
        except Exception as exc:  # noqa: BLE001 - деградация без падения
            LOGGER.warning(
                "Справочник ЦБ РФ недоступен (%s); верификация банков будет "
                "пропущена, все объекты получат verified=False",
                exc,
            )
            frame = pd.DataFrame(columns=["name", "bic"])
        self._save("cbr_banks", frame)
        self._stage_done()
        return frame

    def _collect_infrastructure(self) -> pd.DataFrame:
        self._stage("Сбор объектов инфраструктуры (OpenStreetMap)")
        if self.offline:
            meta = self._read_meta_file(self.meta_file)
            if meta.get("region") and meta["region"] != self.region.key:
                raise ValueError("Локальный слой инфраструктуры относится к другому региону")
            for filename in ("infrastructure_pbf.csv", "infrastructure.csv"):
                path = self.processed_dir / filename
                if path.exists():
                    frame = InfrastructureSchema.validate(pd.read_csv(path, encoding="utf-8-sig"))
                    if "source" in frame and frame.source.eq("geofabrik_pbf").all():
                        self.osm_mode = "pbf"
                    return frame
            raise FileNotFoundError("Нет локального слоя инфраструктуры для --offline")
        if self.skip_osm:
            # --skip-osm означает «взять уже собранный слой», поэтому кэш
            # читается даже при --force (иначе слой молча обнуляется).
            path = self._path("infrastructure")
            if path.exists():
                try:
                    frame = pd.read_csv(path, encoding="utf-8-sig")
                    frame = InfrastructureSchema.validate(frame, allow_empty=True)
                    LOGGER.info(
                        "--skip-osm: использую %s (%d объектов)", path.name, len(frame)
                    )
                    self._stage_done()
                    return frame
                except Exception as exc:  # noqa: BLE001
                    LOGGER.warning("Не удалось прочитать %s: %s", path, exc)
            LOGGER.warning(
                "--skip-osm: кэш infrastructure.csv отсутствует, слой пуст"
            )
            self._stage_done()
            return InfrastructureSchema.empty()
        cached = self._read_processed("infrastructure")
        if cached is not None:
            self._stage_done()
            return cached

        try:
            if self.osm_mode == "pbf" or self.osm_pbf is not None:
                # Локальный разбор регионального дампа Geofabrik (osmium).
                from osm_pbf import OsmPbfParser

                pbf_parser = OsmPbfParser(
                    self.region,
                    pbf_path=self.osm_pbf,
                    use_boundary=self.osm_boundary,
                    download=config.OSM_PBF_AUTO_DOWNLOAD,
                )
                frame = pbf_parser.parse()
            else:
                frame = OSMParser(
                    self.region,
                    mode=self.osm_mode,
                    use_reverse_geocoding=not self.no_geocode,
                ).parse()
        except Exception as exc:  # noqa: BLE001
            LOGGER.error(
                "Сбор инфраструктуры не удался (%s); карта и объектная "
                "статистика будут неполными",
                exc,
            )
            frame = InfrastructureSchema.empty()
        self._save("infrastructure", frame)
        self._stage_done()
        return frame

    def _collect_vacancies(self) -> pd.DataFrame:
        self._stage(f"Сбор вакансий (источник: {self.parser})")
        cached = self._read_processed("vacancies")
        if cached is not None:
            self._stage_done()
            return normalize_vacancies(VacancySchema.validate(cached, allow_empty=True), self.region)

        if self.offline and not self.full and self.parser != "demo":
            meta = self._read_meta_file(self.meta_file)
            if meta.get("region") != self.region.key:
                raise ValueError("Не подтверждён регион локального кэша вакансий")
            path = self._path("vacancies")
            if not path.exists():
                raise FileNotFoundError("Нет локальных вакансий; используйте --full с локальным XML")
            return normalize_vacancies(VacancySchema.validate(pd.read_csv(path, encoding="utf-8-sig")), self.region)

        geocoder = GeocoderModule(self.region, enabled=not self.no_geocode)
        frames: list[pd.DataFrame] = []
        try:
            if self.full or self.partitioned:
                frames.append(self._collect_vacancies_bulk(geocoder))
            elif self.parser == "demo":
                frames.append(self._build_demo_vacancies())
            elif self.parser == "trudvsem":
                frames.append(
                    TrudvsemParser(
                        self.region,
                        limit=self.limit,
                        max_pages=self.max_pages,
                        use_geocoding=not self.no_geocode,
                        geocoder=geocoder,
                    ).parse()
                )
            elif self.parser == "hh":
                frames.append(
                    HhParser(
                        self.region,
                        limit=self.limit,
                        use_geocoding=not self.no_geocode,
                        geocoder=geocoder,
                    ).parse()
                )
            else:  # auto: официальный портал + агрегатор
                try:
                    frames.append(
                        TrudvsemParser(
                            self.region,
                            limit=self.limit,
                            max_pages=self.max_pages,
                            use_geocoding=not self.no_geocode,
                            geocoder=geocoder,
                        ).parse()
                    )
                except Exception as exc:  # noqa: BLE001
                    LOGGER.warning("trudvsem недоступен: %s", exc)
                try:
                    frames.append(
                        HhParser(
                            self.region,
                            limit=self.limit,
                            use_geocoding=not self.no_geocode,
                            geocoder=geocoder,
                        ).parse()
                    )
                except Exception as exc:  # noqa: BLE001
                    LOGGER.warning("HeadHunter недоступен: %s", exc)
        except Exception as exc:  # noqa: BLE001
            LOGGER.error("Сбор вакансий не удался: %s", exc)

        frames = [frame for frame in frames if frame is not None and not frame.empty]
        if not frames:
            LOGGER.error("Не удалось получить ни одной вакансии — анализ невозможен")
            return VacancySchema.empty()

        vacancy = pd.concat(frames, ignore_index=True)
        vacancy = vacancy.drop_duplicates(subset=["id"], keep="first")
        vacancy = VacancySchema.validate(vacancy, allow_empty=True)
        vacancy = normalize_vacancies(vacancy, self.region)
        self._save("vacancies", vacancy)
        self._stage_done()
        return vacancy

    def _save_raw_frame(
        self, frame: pd.DataFrame, name: str, meta: Mapping[str, Any] | None = None
    ) -> dict[str, str]:
        """Сохранить сырую выгрузку в ``data/raw/trudvsem`` (CSV + JSONL + manifest).

        Требование: полный массив вакансий должен лежать в ``data/raw`` в
        дедуплицированном по ``id`` виде, пригодном для повторного анализа без
        обращения к сети.
        """
        import json

        raw_dir = config.TRUDVSEM_FULL_RAW_DIR
        raw_dir.mkdir(parents=True, exist_ok=True)
        csv_path = raw_dir / f"{self.region.key}_{name}.csv"
        jsonl_path = raw_dir / f"{self.region.key}_{name}.jsonl"
        frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
        with jsonl_path.open("w", encoding="utf-8") as handle:
            from reporting import json_ready

            for record in frame.to_dict("records"):
                handle.write(json.dumps(json_ready(record), ensure_ascii=False, allow_nan=False) + "\n")
        manifest_path = raw_dir / "raw_manifest.json"
        manifest: dict[str, Any] = {}
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                manifest = {}
        manifest[name] = {
            "region": self.region.key,
            "region_code": self.region.code_trudvsem,
            "rows": int(len(frame)),
            "unique_ids": int(frame["id"].nunique()) if "id" in frame else int(len(frame)),
            "columns": list(frame.columns),
            "files": [csv_path.name, jsonl_path.name],
            "generated_at": pd.Timestamp.now().isoformat(),
            **(dict(meta) if meta else {}),
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        LOGGER.info(
            "Сырая выгрузка сохранена: %s (%d строк, %d уникальных id)",
            csv_path,
            len(frame),
            frame["id"].nunique() if "id" in frame else len(frame),
        )
        return {"csv": str(csv_path), "jsonl": str(jsonl_path)}

    def _collect_vacancies_bulk(self, geocoder: GeocoderModule) -> pd.DataFrame:
        """Полная выгрузка вакансий региона.

        Два независимых механизма:

        * ``--partitioned`` — партиционирование выдачи API по ``text``
          (обход предохранителя ``offset * limit < 10000``); покрытие
          измеряется по ``meta.total`` и заведомо неполное;
        * ``--full`` — официальный дамп федерального округа с фильтрацией по
          коду региона: гарантирует весь массив (~17 тыс. записей).

        При совместном использовании результаты объединяются и дедуплицируются
        по ``id``.
        """
        parts: list[pd.DataFrame] = []
        stats: dict[str, Any] = {"mode": "full" if self.full else "partitioned"}

        if self.partitioned and self.offline:
            raise ValueError("--partitioned обращается к API и несовместим с --offline")
        if self.partitioned:
            LOGGER.info("trudvsem: режим партиционирования по text")
            try:
                parser = TrudvsemPartitionedParser(
                    self.region,
                    limit=self.limit,
                    use_geocoding=not self.no_geocode,
                    geocoder=geocoder,
                )
                part_df = parser.parse()
                parts.append(part_df)
                stats["partitioning"] = {
                    "root_total": parser.root_total,
                    "unique": int(len(part_df)),
                    "coverage": round(parser.coverage, 5),
                    "requests": int(parser._requests),
                }
                if not part_df.empty:
                    self._save_raw_frame(part_df, "partitioned", stats["partitioning"])
                LOGGER.info(
                    "trudvsem: партиционирование собрало %d вакансий (покрытие %.1f%%)",
                    len(part_df),
                    parser.coverage * 100,
                )
            except Exception as exc:  # noqa: BLE001
                LOGGER.exception("Партиционирование trudvsem не удалось: %s", exc)
                stats["partitioning"] = {"error": str(exc)}

        if self.full:
            LOGGER.info("trudvsem: полная выгрузка из официального дампа УрФО")
            from trudvsem_bulk import TrudvsemDumpParser

            dump_parser = TrudvsemDumpParser(
                self.region, limit=self.limit, offline=self.offline,
                force_download=self.force and not self.offline,
            )
            dump_df = dump_parser.parse()
            parts.append(dump_df)
            stats["dump"] = {"rows": int(len(dump_df))}
            if not dump_df.empty:
                # Дамп-парсер уже сохраняет полный срез в data/raw/trudvsem;
                # дублировать его здесь не нужно.
                LOGGER.info(
                    "trudvsem: полный срез сохранён дамп-парсером в data/raw/trudvsem"
                )
            LOGGER.info("trudvsem: дамп дал %d вакансий", len(dump_df))

        parts = [frame for frame in parts if frame is not None and not frame.empty]
        if not parts:
            LOGGER.error("Полная выгрузка не дала ни одной вакансии")
            return VacancySchema.empty()

        merged = pd.concat(parts, ignore_index=True)
        merged = merged.drop_duplicates(subset=["id"], keep="first")
        merged = VacancySchema.validate(merged, allow_empty=True)
        stats["merged_unique"] = int(len(merged))
        self._save_raw_frame(merged, "full", stats)
        self._last_bulk_stats = stats
        return merged

    def _verify_banks(self, infrastructure: pd.DataFrame, cbr: pd.DataFrame) -> pd.DataFrame:
        self._stage("Верификация банков по справочнику ЦБ РФ")
        if infrastructure.empty:
            self._stage_done()
            return infrastructure
        bank_mask = infrastructure["object_type"].isin(["bank", "atm"])
        if not bank_mask.any():
            LOGGER.info("Банковских объектов нет — верификация пропущена")
            self._stage_done()
            return infrastructure
        try:
            analyzer = BankAnalyzer(cbr)
            verified = analyzer.analyze(infrastructure.loc[bank_mask].copy())
            # Сохраняем исходный порядок строк и не теряем небанковские объекты.
            frame = infrastructure.copy()
            frame["verified"] = False
            frame["cbr_name"] = None
            frame["match_score"] = np.nan
            frame["verification_status"] = "not_applicable"
            frame.loc[bank_mask, "verified"] = (
                verified["verified"].astype("boolean").fillna(False).to_numpy()
            )
            frame.loc[bank_mask, "cbr_name"] = verified["cbr_name"].to_numpy()
            frame.loc[bank_mask, "match_score"] = (
                pd.to_numeric(verified["match_score"], errors="coerce").to_numpy()
            )
            frame.loc[bank_mask, "verification_status"] = verified["verification_status"].to_numpy()
        except Exception as exc:  # noqa: BLE001
            LOGGER.error("Верификация банков не удалась: %s", exc)
            frame = infrastructure.copy()
            frame["verified"] = False
            frame["verification_status"] = "error"
        share = float(
            frame.loc[bank_mask, "verified"].astype("boolean").fillna(False).mean()
        )
        LOGGER.info("Доля верифицированных банковских объектов: %.1f%%", share * 100)
        self._stage_done()
        return frame

    def _match(
        self, vacancies: pd.DataFrame, infrastructure: pd.DataFrame
    ) -> pd.DataFrame:
        self._stage("Связывание вакансий с объектами инфраструктуры")
        if vacancies.empty or infrastructure.empty:
            LOGGER.warning("Недостаточно данных для связывания — слой matched пуст")
            self._stage_done()
            return MatchedVacancySchema.empty()
        payload = {
            "vacancies": vacancies,
            "infrastructure": infrastructure,
        }
        try:
            analyzer = MatchingAnalyzer(self.region)
            matched = analyzer.analyze(payload)
            self._save("match_candidates", analyzer.candidates)
            self._matching_stats = analyzer.last_stats
        except Exception as exc:  # noqa: BLE001
            LOGGER.error("Связывание не удалось: %s", exc)
            matched = MatchedVacancySchema.empty()
        coverage = (
            matched["vacancy_id"].nunique() / max(vacancies["id"].nunique(), 1)
            if not matched.empty
            else 0.0
        )
        LOGGER.info(
            "Связано %d записей; покрытие вакансий %.1f%%",
            len(matched),
            coverage * 100,
        )
        self._save("matched", matched)
        self._stage_done()
        return matched

    def _analyze(
        self, vacancies: pd.DataFrame, infrastructure: pd.DataFrame, matched: pd.DataFrame
    ) -> dict[str, Any]:
        self._stage("Расчёт статистики рынка труда")
        try:
            statistics = StatisticsAnalyzer(self.region).analyze(
                {
                    "vacancies": vacancies,
                    "matched": matched,
                    "infrastructure": infrastructure,
                }
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("Расчёт статистики не удался: %s", exc)
            statistics = {"summary": {}}
        summary = statistics.get("summary", {})
        if summary:
            LOGGER.info(
                "Вакансий: %s | профессий: %s | работодателей: %s | "
                "средняя зарплата: %.0f руб. | медиана: %.0f руб.",
                summary.get("total_vacancies", 0),
                summary.get("unique_professions", 0),
                summary.get("unique_employers", 0),
                summary.get("avg_salary_total") or float("nan"),
                summary.get("median_salary_total") or float("nan"),
            )
        self._save_statistics(statistics)
        self._stage_done()
        return statistics

    def _visualize(self, artifacts: PipelineArtifacts) -> None:
        context: dict[str, Any] = {
            "region": self.region,
            "vacancies": artifacts.vacancies,
            "infrastructure": artifacts.infrastructure,
            "matched": artifacts.matched,
            "stats": artifacts.statistics,
        }
        if not self.skip_charts:
            self._stage("Генерация 16 аналитических графиков")
            try:
                visualizer = ChartVisualizer(self.charts_dir)
                artifacts.charts = visualizer.visualize(context)
                LOGGER.info("Сгенерировано графиков: %d", len(artifacts.charts))
            except Exception as exc:  # noqa: BLE001
                LOGGER.exception("Генерация графиков не удалась: %s", exc)
            self._stage_done()
        if not self.skip_map:
            self._stage("Построение интерактивной карты (Folium)")
            try:
                artifacts.map_path = MapVisualizer(self.maps_dir).visualize(context)
                LOGGER.info("Карта сохранена: %s", artifacts.map_path)
            except Exception as exc:  # noqa: BLE001
                LOGGER.exception("Построение карты не удалось: %s", exc)
            self._stage_done()

    # -- публичный запуск ----------------------------------------------------
    def run(self) -> PipelineArtifacts:
        """Выполнить конвейер целиком и вернуть артефакты."""
        started = time.perf_counter()
        LOGGER.info(
            "Запуск пайплайна: регион=%s (%s), парсер=%s, limit=%s%s%s",
            self.region.key,
            self.region.name,
            self.parser,
            self.limit,
            ", full" if self.full else "",
            ", partitioned" if self.partitioned else "",
        )
        artifacts = PipelineArtifacts(region=self.region, parser=self.parser)

        if self.parser == "demo":
            cbr = self._build_demo_cbr()
        else:
            cbr = self._collect_cbr()
        artifacts.cbr = cbr

        if self.parser == "demo":
            infrastructure = self._build_demo_infrastructure()
            self._save("infrastructure", infrastructure)
        else:
            infrastructure = self._collect_infrastructure()
        infrastructure = self._verify_banks(infrastructure, cbr)
        artifacts.infrastructure = InfrastructureSchema.validate(
            infrastructure, allow_empty=True
        )
        # Верифицированный слой сохраняем в кэш: при --skip-osm он поднимется
        # уже с колонками verified/cbr_name/match_score.
        if not artifacts.infrastructure.empty:
            self._save("infrastructure", artifacts.infrastructure)

        artifacts.vacancies = self._collect_vacancies()
        if artifacts.vacancies.empty:
            return artifacts
        self._save("vacancies", artifacts.vacancies)
        artifacts.matched = self._match(artifacts.vacancies, artifacts.infrastructure)
        artifacts.statistics = self._analyze(
            artifacts.vacancies, artifacts.infrastructure, artifacts.matched
        )

        self._visualize(artifacts)

        artifacts.elapsed_s = time.perf_counter() - started
        self._write_meta()
        from reporting import write_results

        write_results(
            artifacts, self.processed_dir, self.output_dir,
            matching_stats=getattr(self, "_matching_stats", {}),
            quality=vacancy_quality(artifacts.vacancies), offline=self.offline,
        )
        self._print_report(artifacts)
        return artifacts

    def _write_meta(self) -> None:
        import json

        self.meta_file.write_text(
            json.dumps(
                {
                    **self._meta_payload(),
                    "finished_at": pd.Timestamp.now().isoformat(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    # -- итоговый отчёт в консоль -------------------------------------------
    @staticmethod
    def _print_report(artifacts: PipelineArtifacts) -> None:
        summary = artifacts.summary

        def fmt(value: Any, digits: int = 1) -> str:
            if value is None or (isinstance(value, float) and math.isnan(value)):
                return "—"
            if isinstance(value, (int, np.integer)):
                return f"{int(value):,}".replace(",", " ")
            return f"{float(value):,.{digits}f}".replace(",", " ")

        lines = [
            "",
            "=" * 78,
            f"ИТОГИ ПРОГОНА — {artifacts.region.name}",
            "=" * 78,
            f"Источник вакансий:        {artifacts.parser}",
            f"Вакансий:                 {fmt(summary.get('total_vacancies'))}",
            f"Уникальных профессий:     {fmt(summary.get('unique_professions'))}",
            f"Уникальных работодателей: {fmt(summary.get('unique_employers'))}",
            f"Средняя зарплата, руб.:   {fmt(summary.get('avg_salary_total'))}",
            f"Медианная зарплата, руб.: {fmt(summary.get('median_salary_total'))}",
            f"Объектов инфраструктуры:  {fmt(summary.get('total_infrastructure'))}",
            f"Связанных вакансий:       {fmt(summary.get('total_matched'))}",
            f"Покрытие связыванием:     {fmt(summary.get('coverage_pct'))} %",
            f"Графиков:                 {len(artifacts.charts)}",
            f"Карта:                    {artifacts.map_path or '—'}",
            f"Время выполнения:         {artifacts.elapsed_s:.1f} с",
            "=" * 78,
            "",
        ]
        LOGGER.info("\n".join(lines))

    # ------------------------------------------------------------------
    # Демонстрационный набор данных (офлайн-режим)
    # ------------------------------------------------------------------
    @staticmethod
    def _city_weights(cities: Sequence[str]) -> np.ndarray:
        """Веса городов по численности населения (убывающие, нормированные)."""
        base = np.array([0.38, 0.14, 0.10, 0.08, 0.06, 0.05, 0.04], dtype=float)
        if not cities:
            raise ValueError("Список городов региона пуст")
        if len(cities) <= len(base):
            weights = base[: len(cities)]
        else:
            rest = 0.15 / (len(cities) - len(base))
            weights = np.concatenate([base, np.full(len(cities) - len(base), rest)])
        return weights / weights.sum()

    @staticmethod
    def _build_demo_cbr() -> pd.DataFrame:
        """Справочник ЦБ РФ для офлайн-режима: официальные названия банков."""
        names = [
            "ПАО СБЕРБАНК",
            "БАНК ВТБ (ПАО)",
            "АО «АЛЬФА-БАНК»",
            "ГАЗПРОМБАНК (АО)",
            "АО «РОССЕЛЬХОЗБАНК»",
            "ПАО БАНК «УРАЛСИБ»",
            "ПАО «УБРиР»",
            "ПАО «СОВКОМБАНК»",
            "АО «РАЙФФАЙЗЕНБАНК»",
            "АО «ТИНЬКОФФ БАНК»",
            "ПАО «ПРОМСВЯЗЬБАНК»",
            "ПАО БАНК «ФК ОТКРЫТИЕ»",
            "ПАО «АК БАРС» БАНК",
            "АО «ПОЧТА БАНК»",
        ]
        return pd.DataFrame(
            {
                "name": names,
                "bic": [f"04{index:03d}0000" for index in range(len(names))],
            }
        )

    def _build_demo_infrastructure(self) -> pd.DataFrame:
        """Синтетическая, но реалистичная инфраструктура по городам области."""
        LOGGER.info("Демо-режим: генерирую синтетическую инфраструктуру")
        rng = np.random.default_rng(20261017)
        region = self.region
        cities = list(region.city_coords)
        weights = self._city_weights(cities)

        banks = (
            "Сбербанк", "ВТБ", "Альфа-Банк", "Газпромбанк", "Россельхозбанк",
            "Уралсиб", "УБРиР", "Совкомбанк", "Райффайзенбанк", "Тинькофф Банк",
            "Промсвязьбанк", "Открытие", "Ак Барс Банк", "Почта Банк",
        )
        enterprises = (
            ("Нижнетагильский металлургический комбинат", "Нижний Тагил"),
            ("Уралвагонзавод", "Нижний Тагил"),
            ("Каменск-Уральский металлургический завод", "Каменск-Уральский"),
            ("Уральский алюминиевый завод", "Каменск-Уральский"),
            ("Первоуральский новотрубный завод", "Первоуральск"),
            ("Серовский металлургический завод", "Серов"),
            ("Уралэлектромедь", "Верхняя Пышма"),
            ("ВСМПО-Ависма", "Верхняя Салда"),
            ("Богословский алюминиевый завод", "Краснотурьинск"),
            ("Уральский завод тяжёлого машиностроения", "Екатеринбург"),
            ("Уралхимпласт", "Нижний Тагил"),
            ("Качканарский горно-обогатительный комбинат", "Качканар"),
            ("Режский никелевый завод", "Реж"),
            ("Асбестовский горно-обогатительный комбинат", "Асбест"),
            ("Уральский трубный завод", "Первоуральск"),
            ("Машиностроительный завод им. Калинина", "Екатеринбург"),
            ("Гурьевский металлургический завод", "Екатеринбург"),
            ("Уральская горно-металлургическая компания", "Верхняя Пышма"),
        )
        salons = (
            "Салон красоты «Уралочка»", "Парикмахерская «Стиль»",
            "Студия красоты «Афродита»", "Барбершоп «Бородач»",
            "Салон «Лотос»", "Спа-салон «Жемчужина»",
        )
        retailers = (
            "Пятёрочка", "Магнит", "Монетка", "Перекрёсток", "Лента",
            "Кировский", "Дикси", "Верный", "Магнит Косметик", "Красное & Белое",
        )
        rows: list[dict[str, Any]] = []

        def add(name: str, object_type: str, city: str, spread: float) -> None:
            lat0, lon0 = region.city_coords[city]
            rows.append(
                {
                    "name": name,
                    "lat": lat0 + float(rng.normal(0, spread)),
                    "lon": lon0 + float(rng.normal(0, spread)),
                    "address": f"{city}, ул. Ленина, д. {int(rng.integers(1, 120))}",
                    "object_type": object_type,
                    "city": city,
                    "source": "demo",
                }
            )

        for city in cities:
            for bank in rng.choice(banks, size=3, replace=False):
                add(f"{bank}", "bank", city, 0.018)
            for bank in rng.choice(banks, size=6, replace=False):
                add(f"{bank}, банкомат", "atm", city, 0.022)
            for _ in range(2):
                retail = rng.choice(retailers)
                add(str(retail), "retail", city, 0.025)
            add(str(rng.choice(salons)), "beauty", city, 0.025)

        for name, city in enterprises:
            add(name, "industry", city, 0.03)
        # дополнительные объекты в Екатеринбурге и Нижнем Тагиле
        for city, extra in (("Екатеринбург", 6), ("Нижний Тагил", 3)):
            for _ in range(extra):
                add(str(rng.choice(retailers)), "retail", city, 0.03)
                add(str(rng.choice(banks)), "bank", city, 0.02)

        frame = pd.DataFrame(rows)
        return InfrastructureSchema.validate(frame, allow_empty=True)

    def _build_demo_vacancies(self) -> pd.DataFrame:
        """Синтетические вакансии, согласованные с демо-инфраструктурой."""
        LOGGER.info("Демо-режим: генерирую синтетические вакансии")
        rng = np.random.default_rng(42)
        region = self.region
        infrastructure = self._build_demo_infrastructure()
        cities = list(region.city_coords)
        weights = self._city_weights(cities)

        templates: dict[str, dict[str, Any]] = {
            "Металлургия": {
                "jobs": ("Сталевар", "Вальцовщик", "Горновой", "Плавильщик",
                         "Слесарь-ремонтник", "Электромонтёр"),
                "salary": (55000, 110000), "education": "Среднее профессиональное",
                "object_type": "industry",
            },
            "Машиностроение": {
                "jobs": ("Токарь", "Фрезеровщик", "Сварщик", "Инженер-технолог",
                         "Конструктор", "Наладчик станков"),
                "salary": (50000, 105000), "education": "Среднее профессиональное",
                "object_type": "industry",
            },
            "ИТ и связь": {
                "jobs": ("Программист", "Системный администратор", "Аналитик данных",
                         "Инженер по тестированию", "Специалист поддержки"),
                "salary": (70000, 180000), "education": "Высшее", "object_type": "bank",
            },
            "Здравоохранение": {
                "jobs": ("Врач-терапевт", "Медицинская сестра", "Фельдшер",
                         "Врач-хирург", "Лаборант"),
                "salary": (45000, 95000), "education": "Высшее", "object_type": "beauty",
            },
            "Образование": {
                "jobs": ("Учитель начальных классов", "Преподаватель математики",
                         "Воспитатель", "Педагог дополнительного образования"),
                "salary": (35000, 70000), "education": "Высшее", "object_type": "beauty",
            },
            "Торговля": {
                "jobs": ("Продавец-кассир", "Администратор магазина", "Товаровед",
                         "Мерчендайзер", "Комплектовщик"),
                "salary": (30000, 60000), "education": "Среднее",
                "object_type": "retail",
            },
            "Транспорт и логистика": {
                "jobs": ("Водитель", "Логист", "Экспедитор", "Машинист",
                         "Диспетчер"),
                "salary": (40000, 85000), "education": "Среднее",
                "object_type": "industry",
            },
            "Строительство": {
                "jobs": ("Каменщик", "Прораб", "Монтажник", "Сметчик",
                         "Инженер ПТО"),
                "salary": (45000, 95000), "education": "Среднее профессиональное",
                "object_type": "industry",
            },
            "Финансы и банки": {
                "jobs": ("Специалист по кредитованию", "Операционист",
                         "Менеджер по продажам", "Аналитик", "Кассир"),
                "salary": (45000, 100000), "education": "Высшее", "object_type": "bank",
            },
            "Бытовые услуги": {
                "jobs": ("Парикмахер", "Мастер маникюра", "Косметолог",
                         "Администратор салона", "Массажист"),
                "salary": (35000, 80000), "education": "Среднее профессиональное",
                "object_type": "beauty",
            },
        }

        objects = infrastructure
        rows: list[dict[str, Any]] = []
        count = self.limit or 1200
        start = date(2026, 9, 1)

        for index in range(count):
            category = str(rng.choice(list(templates)))
            template = templates[category]
            city = str(rng.choice(cities, p=weights))
            candidates = objects[objects["city"] == city]
            if candidates.empty:
                candidates = objects
            target_type = template["object_type"]
            typed = candidates[candidates["object_type"] == target_type]
            if typed.empty:
                typed = candidates
            obj = typed.iloc[int(rng.integers(0, len(typed)))]
            spread = 0.0009 if target_type != "industry" else 0.0035
            lat = float(obj["lat"]) + float(rng.normal(0, spread))
            lon = float(obj["lon"]) + float(rng.normal(0, spread))
            salary_min = int(rng.integers(*template["salary"]))
            salary_max = int(salary_min * rng.uniform(1.05, 1.35))
            experience = float(rng.choice([0.0, 0.0, 1.5, 1.5, 4.5, 7.0]))
            rows.append(
                {
                    "id": f"DEMO-{index + 1:06d}",
                    "job_name": str(rng.choice(template["jobs"])),
                    "salary_min": float(salary_min),
                    "salary_max": float(salary_max),
                    "experience": experience,
                    "education": template["education"],
                    "employer_name": str(obj["name"]),
                    "address": f"{city}, ул. Ленина, д. {int(rng.integers(1, 120))}",
                    "category": category,
                    "lat": lat,
                    "lon": lon,
                    "source_date": (start + timedelta(days=int(rng.integers(0, 40)))).isoformat(),
                    "city": city,
                    "source": "demo",
                }
            )
        return VacancySchema.validate(pd.DataFrame(rows), allow_empty=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    """Собрать CLI-парсер (вынесено отдельно для тестируемости)."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "ETL-пайплайн «Экономическая активность региона»: сбор объектов "
            "инфраструктуры (OSM), вакансий (trudvsem/HH), верификация банков "
            "(ЦБ РФ), пространственное связывание, статистика, карта и графики."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--region",
        default=config.DEFAULT_REGION,
        choices=sorted(REGIONS),
        help="Регион из config.REGIONS",
    )
    parser.add_argument(
        "--parser",
        default="trudvsem",
        choices=["trudvsem", "hh", "auto", "demo"],
        help="Источник вакансий; demo — офлайн-синтетика",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Ограничить число вакансий"
    )
    parser.add_argument("--offline", action="store_true", help="Пересобрать результаты из локальных файлов без сети")
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Ограничить число страниц trudvsem (100 вакансий на страницу)",
    )
    parser.add_argument(
        "--osm-mode",
        default=None,
        choices=["auto", "overpass", "osm_api", "pbf", "demo"],
        help=(
            "Режим сбора инфраструктуры: Overpass, OSM API, локальный PBF-дамп "
            "(pbf) или demo"
        ),
    )
    parser.add_argument(
        "--osm-pbf",
        default=None,
        help="Путь к локальному .osm.pbf (включает режим pbf); по умолчанию кэш дампа УрФО",
    )
    parser.add_argument(
        "--no-osm-boundary",
        action="store_true",
        help="Для режима pbf: фильтровать только по bbox, без полигона области",
    )
    parser.add_argument("--skip-osm", action="store_true", help="Не собирать OSM-слой")
    parser.add_argument(
        "--skip-charts", action="store_true", help="Не генерировать графики"
    )
    parser.add_argument("--skip-map", action="store_true", help="Не строить карту")
    parser.add_argument(
        "--no-geocode",
        action="store_true",
        help="Отключить обращение к Nominatim (быстрее, меньше точности)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help=(
            "Полная выгрузка всех вакансий региона из официального дампа "
            "УрФО (~331 МБ, гарантированно весь массив); результат пишется "
            "в data/raw/trudvsem с дедупликацией по id"
        ),
    )
    parser.add_argument(
        "--partitioned",
        action="store_true",
        help=(
            "Обходить предохранитель offset*limit<10000 партиционированием "
            "выдачи trudvsem по text (покрытие < 100%, отчёт в data/raw)"
        ),
    )
    parser.add_argument(
        "--force", action="store_true", help="Игнорировать кэш data/processed"
    )
    parser.add_argument(
        "--log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Уровень логирования",
    )
    parser.add_argument(
        "--list-regions", action="store_true", help="Показать доступные регионы и выйти"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI. Возвращает код выхода процесса."""
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    if args.list_regions:
        for key, region in REGIONS.items():
            print(
                f"{key:12s} | {region.name:32s} | trudvsem={region.code_trudvsem} "
                f"| hh={region.code_hh} | центр={region.center_lat},{region.center_lon}"
            )
        return 0

    try:
        pipeline = Pipeline(
            region_key=args.region,
            parser=args.parser,
            limit=args.limit,
            max_pages=args.max_pages,
            osm_mode=args.osm_mode,
            osm_pbf=args.osm_pbf,
            osm_boundary=False if args.no_osm_boundary else None,
            skip_osm=args.skip_osm,
            skip_charts=args.skip_charts,
            skip_map=args.skip_map,
            no_geocode=args.no_geocode,
            force=args.force,
            full=args.full,
            partitioned=args.partitioned,
            offline=args.offline,
        )
        artifacts = pipeline.run()
    except KeyboardInterrupt:
        LOGGER.warning("Прервано пользователем")
        return 130
    except Exception:  # noqa: BLE001 - CLI обязан вернуть понятный код
        LOGGER.exception("Пайплайн завершился с ошибкой")
        return 1

    if artifacts.vacancies.empty:
        LOGGER.error("Результат пуст: вакансии не собраны")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
