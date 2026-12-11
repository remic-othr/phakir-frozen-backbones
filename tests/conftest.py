"""Pytest configuration and shared fixtures.

Tests that read data use only video_11 and video_13.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


_MODULE_DIR = Path(__file__).resolve().parent.parent   # repository root
_CODE_DIR = _MODULE_DIR / "src"

if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

CONF_DIR = _MODULE_DIR / "conf"
DEFAULTS_PATH = CONF_DIR / "defaults.yaml"
SCHEMA_PATH = CONF_DIR / "schema.yaml"
OVERLAY_ROOT = CONF_DIR / "overlays"
SPLITS_DIR = _MODULE_DIR / "splits"
# Published split manifest.
MANIFEST_PATH = SPLITS_DIR / "phakir_hidden_v2.json"
CHECKSUMS_PATH = SPLITS_DIR / "phakir_hidden_v2.sha256"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="session")
def manifest():
    from frozen_backbones.data.splits import load_manifest

    return load_manifest(MANIFEST_PATH, CHECKSUMS_PATH)
