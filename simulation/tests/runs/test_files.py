"""Replacing a file that somebody else is just reading, which Windows refuses."""

import os

import pytest

from ember_sim import files


def test_it_is_tried_again_while_somebody_reads(tmp_path, monkeypatch):
    refusals, real = [PermissionError(13, "in use")] * 3, os.replace

    def replace(source, target):
        if refusals:
            raise refusals.pop()
        real(source, target)

    monkeypatch.setattr(files, "_WAITS", (0.0,) * 5)
    monkeypatch.setattr(files.os, "replace", replace)
    monkeypatch.setattr(files.os, "name", "nt")
    (tmp_path / "new").write_text("new")
    files.replace_file(tmp_path / "new", tmp_path / "old")
    monkeypatch.undo()
    assert (tmp_path / "old").read_text() == "new" and not (tmp_path / "new").exists()


def test_a_folder_that_cannot_be_written_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "_WAITS", (0.0,) * 3)
    monkeypatch.setattr(files.os, "name", "nt")

    def refuse(source, target):
        raise PermissionError(13, "no")

    monkeypatch.setattr(files.os, "replace", refuse)
    with pytest.raises(PermissionError):
        files.replace_file("a", "b")


def test_a_library_that_is_in_use_already_stays(tmp_path, monkeypatch):
    (tmp_path / "mine").write_text("same")
    (tmp_path / "there").write_text("same")

    def refuse(source, target):
        raise PermissionError(13, "in use")

    monkeypatch.setattr(files.os, "replace", refuse)
    files.add_file(tmp_path / "mine", tmp_path / "there")
    with pytest.raises(PermissionError):
        files.add_file(tmp_path / "mine", tmp_path / "nowhere")


def test_a_file_that_is_just_being_replaced_is_read_a_moment_later(tmp_path, monkeypatch):
    (tmp_path / "a").write_bytes(b"new")
    refusals, real = [PermissionError(13, "being replaced")] * 2, files.Path.read_bytes

    def read(path):
        if refusals:
            raise refusals.pop()
        return real(path)

    monkeypatch.setattr(files, "_WAITS", (0.0,) * 3)
    monkeypatch.setattr(files.Path, "read_bytes", read)
    path = tmp_path / "a"
    monkeypatch.setattr(files.os, "name", "nt")
    seen = files._patiently(lambda: read(path))
    monkeypatch.undo()
    assert seen == b"new" and not refusals
