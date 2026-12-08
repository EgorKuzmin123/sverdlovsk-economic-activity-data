"""Тесты конфигурации (config.py)."""

from __future__ import annotations

import logging

import pytest

import config


def test_sverdlovsk_profile_matches_assignment() -> None:
    region = config.SVERDLOVSK
    assert region.key == "sverdlovsk"
    assert region.name == "Свердловская область"
    assert region.osm_place == "Свердловская область, Россия"
    assert region.code_trudvsem == "6600000000000"
    assert region.code_hh == 1260
    assert region.center_lat == pytest.approx(56.8389)
    assert region.center_lon == pytest.approx(60.6057)
    assert region.zoom_start == 9


def test_key_cities_present_with_coordinates() -> None:
    region = config.SVERDLOVSK
    expected = {
        "Екатеринбург",
        "Нижний Тагил",
        "Каменск-Уральский",
        "Первоуральск",
        "Серов",
        "Новоуральск",
        "Асбест",
    }
    assert expected == set(region.key_cities)
    for city in region.key_cities:
        assert city in region.city_coords
        assert city in region.city_aliases


def test_bbox_is_sane_and_contains_center() -> None:
    region = config.SVERDLOVSK
    south, west, north, east = region.bbox
    assert south < region.center_lat < north
    assert west < region.center_lon < east
    assert region.is_inside(region.center_lat, region.center_lon)
    assert not region.is_inside(0.0, 0.0)


def test_city_bbox_around_center() -> None:
    region = config.SVERDLOVSK
    south, west, north, east = region.city_bbox("Екатеринбург", delta_deg=0.05)
    assert south < 56.8389 < north
    assert west < 60.6057 < east


def test_city_bbox_unknown_city_raises() -> None:
    region = config.SVERDLOVSK
    with pytest.raises(KeyError):
        region.city_bbox("Атлантида")


def test_all_regions_have_required_fields() -> None:
    for key, region in config.REGIONS.items():
        assert region.key == key
        assert region.name
        assert region.osm_place
        assert len(region.code_trudvsem) == 13
        assert region.code_hh > 0
        assert region.zoom_start >= 1
        assert region.center_lat and region.center_lon


def test_osm_tags_cover_all_layers() -> None:
    assert set(config.OSM_CATEGORY_TAGS) == set(config.OSM_LAYER_ORDER)
    assert set(config.OSM_CATEGORY_TITLES) == set(config.OSM_LAYER_ORDER)
    assert set(config.OSM_CATEGORY_COLORS) == set(config.OSM_LAYER_ORDER)
    assert config.OSM_CATEGORY_TAGS["bank"]["amenity"] == ["bank"]
    assert config.OSM_CATEGORY_TAGS["atm"]["amenity"] == ["atm"]
    assert "factory" in config.OSM_CATEGORY_TAGS["industry"]["industrial"]
    assert "beauty" in config.OSM_CATEGORY_TAGS["beauty"]["shop"]


def test_matching_thresholds() -> None:
    assert config.MATCH_DISTANCE_KM == pytest.approx(0.1)
    assert config.MATCH_MAX_DISTANCE_KM["industry"] == pytest.approx(0.5)
    assert config.MATCH_MAX_DISTANCE_KM["retail"] == pytest.approx(0.1)


def test_directories_are_created() -> None:
    for directory in (
        config.DATA_DIR,
        config.RAW_DIR,
        config.PROCESSED_DIR,
        config.CACHE_DIR,
        config.MAPS_DIR,
        config.CHARTS_DIR,
        config.LOGS_DIR,
    ):
        assert directory.is_dir()


def test_setup_logging_is_idempotent() -> None:
    config.setup_logging("INFO")
    handlers_after_first = len(logging.getLogger().handlers)
    config.setup_logging("INFO")
    assert len(logging.getLogger().handlers) == handlers_after_first
