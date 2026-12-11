"""Tests for the mobile shell helpers and web-app assets."""

import json
from pathlib import Path

import ui

ROOT = Path(__file__).resolve().parent.parent


def test_mobile_detection_from_user_agent():
    assert ui.is_mobile({"User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0)"})
    assert ui.is_mobile({"User-Agent": "Mozilla/5.0 (Linux; Android 14; Pixel 8)"})
    assert not ui.is_mobile(
        {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/152"}
    )
    assert not ui.is_mobile({})


def test_qr_code_is_a_png():
    data = ui.qr_png("http://192.168.1.25:8501")
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(data) > 500


def test_manifest_and_icons_are_present():
    manifest = json.loads((ROOT / "static" / "manifest.webmanifest").read_text("utf-8"))
    assert manifest["name"] == "Aegis Movement Check"
    assert manifest["display"] == "standalone"
    assert manifest["start_url"] == "/"
    assert {icon["sizes"] for icon in manifest["icons"]} == {"192x192", "512x512"}
    for icon in manifest["icons"]:
        path = ROOT / icon["src"].removeprefix("/app/")
        assert path.exists(), path


def test_phone_preview_page_exists():
    assert (ROOT / "static" / "phone-preview.html").exists()
