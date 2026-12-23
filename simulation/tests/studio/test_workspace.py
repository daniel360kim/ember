import threading

import pytest
from studio_support import HOSTILE

from ember_sim.studio import workspace as ws
from ember_sim.studio.configs import ConfigError


@pytest.mark.parametrize("name", HOSTILE)
def test_ids_are_plain_names(workspace, name):
    (workspace.root / "configs" / "vehicles").mkdir(parents=True)
    (workspace.root / "configs" / "secrets.yaml").write_text("password: 1234")
    with pytest.raises(ws.NotFound):
        workspace.find("vehicles", name)
    for write in (workspace.save, workspace.create):
        with pytest.raises(ConfigError):
            write("vehicles", name, b"x")
    assert list(workspace.folder("vehicles").iterdir()) == []


@pytest.mark.parametrize("name", ["atlas", "Atlas V1 (copy)", "50% scale #2", "my.rocket", "Ракета", "a_b-c"])
def test_names_people_give_their_files_work(workspace, name):
    workspace.save("vehicles", name, b"x")
    assert list(workspace.files("vehicles")) == [name]
    assert workspace.find("vehicles", name).name == name + ".yaml"


def test_listing_ignores_other_files_and_keeps_the_suffix(workspace):
    assert workspace.files("vehicles") == {}
    assert not workspace.root.exists()  # looking creates nothing
    folder = workspace.folder("vehicles")
    folder.mkdir(parents=True)
    for name in ("b.yml", "a.yaml", "a.yml", "notes.txt", ".b.yaml.1234.tmp", ".hidden.yaml"):
        (folder / name).write_text(name)
    (folder / "folder.yaml").mkdir()
    assert {k: p.name for k, p in workspace.files("vehicles").items()} == {"a": "a.yaml", "b": "b.yml"}
    workspace.save("vehicles", "b", b"new")
    assert (folder / "b.yml").read_bytes() == b"new" and not (folder / "b.yaml").exists()


def test_a_failed_save_leaves_the_old_file(workspace, monkeypatch):
    path = workspace.save("vehicles", "atlas", b"old")

    def disk_full(fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(ws.os, "fsync", disk_full)
    with pytest.raises(OSError):
        workspace.save("vehicles", "atlas", b"new")
    assert path.read_bytes() == b"old"
    assert [p.name for p in path.parent.iterdir()] == ["atlas.yaml"]


def test_creating_never_overwrites(workspace):
    workspace.folder("vehicles").mkdir(parents=True)
    (workspace.folder("vehicles") / "atlas.yml").write_text("by hand")
    start = threading.Barrier(8)
    made = []

    def create(i):
        start.wait()
        made.append(workspace.create("vehicles", "atlas", str(i).encode()))

    threads = [threading.Thread(target=create, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(p.stem for p in made) == [f"atlas-{k}" for k in range(2, 10)]
    assert sorted(p.read_text() for p in made) == [str(i) for i in range(8)]


def test_trash_keeps_everything(workspace):
    for text in (b"first", b"second"):
        workspace.trash(workspace.save("vehicles", "atlas", text))
    assert workspace.files("vehicles") == {}
    assert sorted(p.read_bytes() for p in (workspace.root / ".trash").iterdir()) == [b"first", b"second"]
