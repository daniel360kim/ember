"""Tests for the tiny .env loader."""

import os

from ember_gs.core.dotenv import _parse_line, load_dotenv


def test_parse_line_variants():
    assert _parse_line("KEY=value") == ("KEY", "value")
    assert _parse_line("export KEY=value") == ("KEY", "value")
    assert _parse_line('KEY="quoted value"') == ("KEY", "quoted value")
    assert _parse_line("KEY='single'") == ("KEY", "single")
    assert _parse_line("  KEY = spaced  ") == ("KEY", "spaced")
    assert _parse_line("# comment") is None
    assert _parse_line("") is None
    assert _parse_line("no_equals_here") is None
    assert _parse_line("=novalue") is None


def test_load_dotenv_respects_existing_env(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("EMBER_TEST_A=from_file\nEMBER_TEST_B=file_b\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EMBER_TEST_A", "from_env")
    monkeypatch.delenv("EMBER_TEST_B", raising=False)
    loaded = load_dotenv()
    assert os.environ["EMBER_TEST_A"] == "from_env"  # real env wins
    assert os.environ["EMBER_TEST_B"] == "file_b"
    assert "EMBER_TEST_B" in loaded and "EMBER_TEST_A" not in loaded
    monkeypatch.delenv("EMBER_TEST_B")
