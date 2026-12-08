"""Тесты партиционирования выдачи trudvsem по ``text`` (офлайн, без сети)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from config import SVERDLOVSK
from main import build_parser
from parsers import TrudvsemPartitionedParser


class FakeResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def json(self) -> dict[str, Any]:
        return self._payload


class FakeSession:
    """Имитация API: выдаёт записи по offset/limit внутри партиции."""

    def __init__(self, totals: dict[str, int], *, fail_after: int | None = None) -> None:
        self.totals = totals
        self.fail_after = fail_after
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, params: dict[str, Any], timeout: float | None = None) -> FakeResponse:
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            return FakeResponse({"meta": {"error": "boom"}}, status_code=500)
        self.calls.append(dict(params))
        text = params.get("text") or ""
        total = self.totals.get(text, self.totals.get("*", 0))
        offset = int(params["offset"])
        limit = int(params["limit"])
        if offset * limit >= 10000:
            return FakeResponse({"meta": {"error": "guard"}}, status_code=500)
        start = offset * limit
        count = max(0, min(limit, total - start))
        vacancies = [
            {
                "vacancy": {
                    "id": f"{text or 'root'}-{start + index}",
                    "job-name": f"Должность {text or 'регион'} {index}",
                    "company": {"name": f"ООО Компания {index}"},
                    "salary_min": 40000 + index,
                    "salary_max": 50000 + index,
                    "requirement": {"experience": 1, "education": "Высшее"},
                    "category": {"specialisation": "Производство"},
                    "addresses": {
                        "address": [
                            {
                                "location": "Свердловская область, г Екатеринбург, ул. Ленина, 1",
                                "lat": "56.83",
                                "lng": "60.60",
                            }
                        ]
                    },
                    "creation-date": "2026-10-01",
                }
            }
            for index in range(count)
        ]
        return FakeResponse(
            {"meta": {"total": total, "limit": limit}, "results": {"vacancies": vacancies}}
        )


def _parser(**kwargs: Any) -> TrudvsemPartitionedParser:
    kwargs.setdefault("save_raw", False)
    kwargs.setdefault("harvest", False)
    parser = TrudvsemPartitionedParser(SVERDLOVSK, **kwargs)
    return parser


def test_partition_text_is_single_term() -> None:
    parser = _parser()
    assert parser._partition_text(["инженер"]) == "инженер"
    assert parser._partition_text(["Инженер", "Водитель"]) == "инженер водитель"
    assert parser._partition_text([]) == ""


def test_terms_are_normalized_and_deduplicated() -> None:
    parser = _parser(partition_terms=["Инженер", "инженер", "  Водитель ", "ё"])
    assert parser.partition_terms == ["инженер", "водитель", "е"]


def test_parser_collects_partitions_and_deduplicates() -> None:
    parser = _parser(partition_terms=["инженер", "водитель"], max_requests=50)
    parser._session = FakeSession({"*": 40, "": 100})
    frame = parser.parse()

    assert len(frame) == 80
    assert frame["id"].nunique() == len(frame)
    assert parser.root_total == 100
    assert parser.coverage == pytest.approx(0.8)


def test_pagination_uses_consecutive_pages_with_fixed_size() -> None:
    parser = _parser(partition_terms=["инженер"], max_requests=100)
    parser._session = FakeSession({"*": 0, "": 100, "инженер": 150})
    frame = parser.parse()

    assert len(frame) == 150
    partition_limits = [
        call["limit"] for call in parser._session.calls if call.get("text") == "инженер"
    ]
    assert partition_limits == [100, 100]
    calls = [call for call in parser._session.calls if call.get("text") == "инженер"]
    assert [call["offset"] for call in calls] == [0, 1]
    assert set(frame.id) == {f"инженер-{index}" for index in range(150)}


def test_retry_budget_counts_actual_http_attempts(monkeypatch):
    import parsers
    monkeypatch.setattr(parsers.time, "sleep", lambda _: None)
    parser = _parser(partition_terms=["инженер"], max_requests=2)
    calls = []
    class FailedSession:
        def get(self, *args, **kwargs):
            calls.append(kwargs["params"].copy())
            return FakeResponse({}, status_code=500)
    parser._session = FailedSession()
    assert parser._request_partition(["инженер"], 0, 100) is None
    assert len(calls) == parser._requests == 2


def test_regular_api_limit_does_not_change_page_size(monkeypatch):
    import parsers
    monkeypatch.setattr(parsers, "TRUDVSEM_PAUSE_S", 0)
    parser = parsers.TrudvsemParser(SVERDLOVSK, limit=150, save_raw=False, use_geocoding=False)
    calls = []
    def page(offset, limit):
        calls.append((offset, limit))
        return {"meta": {"total": 205}, "results": {"vacancies": [{"id": str(index)} for index in range(offset * limit, min((offset + 1) * limit, 205))]}}
    monkeypatch.setattr(parser, "_fetch_page", page)
    monkeypatch.setattr(parser, "_vacancy_to_row", lambda item: item)
    frame = parser._parse_impl()
    assert calls == [(0, 100), (1, 100)]
    assert frame.id.tolist() == [str(index) for index in range(150)]


def test_request_budget_is_respected() -> None:
    parser = _parser(
        partition_terms=["инженер", "водитель", "продавец"], max_requests=3
    )
    parser._session = FakeSession({"*": 50, "": 500})
    frame = parser.parse()
    assert len(parser._session.calls) <= 3
    assert len(frame) <= 150


def test_harvest_extends_term_dictionary() -> None:
    parser = _parser(partition_terms=["инженер"], harvest=True, max_terms=5)
    rows = [{"job_name": "Слесарь-ремонтник"}, {"job_name": "Слесарь-инструментальщик"}]
    new_terms = parser._harvest_terms(rows, known={"инженер"})
    assert "слесарь" in new_terms
    assert "ремонтник" in new_terms


def test_empty_region_returns_empty_contract_frame() -> None:
    parser = _parser(partition_terms=["инженер"], max_requests=5)
    parser._session = FakeSession({"*": 0, "": 0})
    frame = parser.parse()
    assert frame.empty
    assert set(VacancyColumns) <= set(frame.columns)


VacancyColumns = [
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


def test_raw_partition_files_are_written(tmp_path: Path) -> None:
    parser = _parser(partition_terms=["инженер"], save_raw=True)
    parser.raw_dir = tmp_path / "partitions"
    parser.raw_dir.mkdir()
    parser._session = FakeSession({"*": 5, "": 5})
    parser.parse()

    files = list(parser.raw_dir.glob("part_*.json"))
    assert files, "сырые партиции должны сохраняться в data/raw"
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    assert "results" in payload
    manifest = parser.raw_dir.parent / "partitions_manifest.json"
    assert manifest.exists()
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["root_total"] == 5
    assert data["coverage"] == pytest.approx(1.0)


def test_cli_accepts_full_and_partitioned_flags() -> None:
    args = build_parser().parse_args(["--full", "--partitioned"])
    assert args.full is True
    assert args.partitioned is True
