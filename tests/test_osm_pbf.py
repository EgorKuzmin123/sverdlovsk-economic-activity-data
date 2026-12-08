"""Тесты локального парсинга PBF-дампа OSM (без сети; pyosmium — в дочернем процессе)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from shapely.geometry import box

from config import SVERDLOVSK
from osm_pbf import (
    OsmPbfParser,
    _address_from_tags,
    _name_from_tags,
    _point_in_geometry,
    build_arg_parser,
    classify_tags,
    load_boundary_geojson,
)
from schemas import InfrastructureSchema

FIXTURE_DIR = Path(__file__).parent / "fixtures"
TINY_PBF = FIXTURE_DIR / "tiny_sverdlovsk.osm.pbf"
BBOX = (56.0, 60.0, 57.0, 61.0)


# ---------------------------------------------------------------------------
# Чистые функции
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("tags", "expected"),
    [
        ({"amenity": "bank"}, "bank"),
        ({"amenity": "atm"}, "atm"),
        ({"industrial": "factory"}, "industry"),
        ({"industrial": "metal_processing"}, "industry"),
        ({"shop": "beauty"}, "beauty"),
        ({"shop": "hairdresser"}, "beauty"),
        ({"leisure": "tanning_salon"}, "beauty"),
        ({"shop": "supermarket"}, "retail"),
        ({"shop": "convenience"}, "retail"),
        ({"amenity": "cafe"}, None),
        ({"shop": "car"}, None),
        ({}, None),
    ],
)
def test_classify_tags(tags, expected) -> None:
    assert classify_tags(tags) == expected


def test_classify_tags_prefers_bank_over_retail() -> None:
    assert classify_tags({"amenity": "bank", "shop": "convenience"}) == "bank"


def test_address_from_tags() -> None:
    assert (
        _address_from_tags(
            {"addr:city": "Екатеринбург", "addr:street": "Ленина", "addr:housenumber": "1"}
        )
        == "Екатеринбург, Ленина, 1"
    )
    assert _address_from_tags({}) == ""
    assert _address_from_tags({"addr:street": "Мира"}) == "Мира"


def test_name_fallback() -> None:
    assert _name_from_tags({"name": "Сбербанк"}, "bank", "node/1") == "Сбербанк"
    assert _name_from_tags({}, "bank", "node/7") == "Банки node/7"
    assert _name_from_tags({"name:ru": "ВТБ"}, "atm", "node/8") == "ВТБ"


def test_point_in_polygon_and_hole() -> None:
    city = box(60.5, 56.7, 60.8, 57.0)
    assert _point_in_geometry(60.6, 56.8, city) is True
    assert _point_in_geometry(61.5, 56.8, city) is False
    holed = box(60.5, 56.7, 60.8, 57.0).difference(box(60.55, 56.75, 60.65, 56.85))
    assert _point_in_geometry(60.6, 56.8, holed) is False
    assert _point_in_geometry(60.7, 56.9, holed) is True


def test_centroid_preserves_lat_lon_order() -> None:
    ring = [
        (56.80, 60.55),
        (56.80, 60.65),
        (56.86, 60.65),
        (56.86, 60.55),
        (56.80, 60.55),
    ]
    center = OsmPbfParser._centroid(ring)
    assert center is not None
    lat, lon = center
    assert 56.7 < lat < 57.0
    assert 60.4 < lon < 60.8


def test_centroid_of_line() -> None:
    center = OsmPbfParser._centroid([(56.0, 60.0), (57.0, 61.0)])
    assert center == pytest.approx((56.5, 60.5))
    assert OsmPbfParser._centroid([]) is None


def test_boundary_cache_roundtrip(tmp_path: Path) -> None:
    cache = tmp_path / "boundary.geojson"
    cache.write_text(
        json.dumps(
            {
                "region": "sverdlovsk",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [[60.0, 56.0], [61.0, 56.0], [61.0, 57.0], [60.0, 57.0], [60.0, 56.0]]
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    geometry = load_boundary_geojson(SVERDLOVSK, cache_file=cache)
    assert geometry is not None
    assert geometry.geom_type == "Polygon"
    assert geometry.area == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Сквозной разбор крошечного PBF (pyosmium изолирован в дочернем процессе)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def parsed_frame():
    parser = OsmPbfParser(
        SVERDLOVSK,
        pbf_path=TINY_PBF,
        use_boundary=False,
        bbox=BBOX,
    )
    return parser.parse()


def test_pbf_parse_end_to_end(parsed_frame) -> None:
    assert not parsed_frame.empty
    assert len(parsed_frame) == 3
    assert set(parsed_frame["object_type"]) == {"bank", "atm", "industry"}
    assert InfrastructureSchema.is_valid(parsed_frame) == (True, [])
    assert parsed_frame["osm_id"].is_unique
    assert set(parsed_frame["source"]) == {"geofabrik_pbf"}


def test_pbf_parse_geometry(parsed_frame) -> None:
    assert parsed_frame["lat"].between(56.0, 57.0).all()
    assert parsed_frame["lon"].between(60.0, 61.0).all()


def test_pbf_parser_limit() -> None:
    parser = OsmPbfParser(
        SVERDLOVSK,
        pbf_path=TINY_PBF,
        use_boundary=False,
        bbox=BBOX,
        limit=1,
    )
    frame = parser.parse()
    assert len(frame) == 1


def test_pbf_parser_missing_file_raises(tmp_path: Path) -> None:
    parser = OsmPbfParser(
        SVERDLOVSK, pbf_path=tmp_path / "missing.osm.pbf", use_boundary=False
    )
    with pytest.raises(FileNotFoundError):
        parser.parse()


def test_save_parquet_and_csv(tmp_path: Path) -> None:
    import pandas as pd

    frame = InfrastructureSchema.validate(
        pd.DataFrame(
            [
                {
                    "name": "Сбербанк",
                    "lat": 56.8,
                    "lon": 60.6,
                    "address": "Екатеринбург",
                    "object_type": "bank",
                    "osm_id": "node/1",
                }
            ]
        )
    )
    target = tmp_path / "infra.parquet"
    paths = OsmPbfParser.save(frame, target, fmt="both")
    assert {path.suffix for path in paths} == {".parquet", ".csv"}
    restored = pd.read_parquet(target.with_suffix(".parquet"))
    assert len(restored) == 1
    assert restored["object_type"].iloc[0] == "bank"


def test_cli_defaults() -> None:
    args = build_arg_parser().parse_args([])
    assert args.region == "sverdlovsk"
    assert args.format == "both"
    assert args.no_boundary is False
    assert args.categories is None


def test_cli_accepts_pbf_options() -> None:
    args = build_arg_parser().parse_args(
        [
            "--pbf",
            "x.osm.pbf",
            "--no-boundary",
            "--categories",
            "bank",
            "atm",
            "--format",
            "parquet",
            "--bbox",
            "56,60,57,61",
        ]
    )
    assert args.pbf == "x.osm.pbf"
    assert args.no_boundary is True
    assert args.categories == ["bank", "atm"]
    assert args.format == "parquet"
