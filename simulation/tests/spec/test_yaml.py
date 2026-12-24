"""Files from strangers: a document may be wrong, but it must not hang the program."""

import pytest
import yaml

from ember_sim.spec import VehicleSpec
from ember_sim.spec.base import read_yaml

REPEATED = "a0: &a0 [x, x, x, x, x, x, x, x, x, x]\n" + "".join(f"a{i}: &a{i} [{', '.join([f'*a{i - 1}'] * 10)}]\n" for i in range(1, 12))


def test_ordinary_documents_and_references_are_read():
    assert read_yaml("tube: &tube {length: 0.5, diameter: 0.076}\nother: *tube\nmore: {<<: *tube, length: 0.3}") == {
        "tube": {"length": 0.5, "diameter": 0.076}, "other": {"length": 0.5, "diameter": 0.076}, "more": {"length": 0.3, "diameter": 0.076}}
    assert read_yaml("") is None and read_yaml("0.5") == 0.5


@pytest.mark.parametrize("text, why", [
    (REPEATED, "repeats its contents too often"), ("a: &a [*a, *a]", "repeats its contents too often"), ("[" * 20000, "nested too deeply"),
    ("- a\n" * 300_000, "longer than 1000000 characters"), ("a: [1, 2", "expected"), ("!!python/object/apply:os.system ['true']", "could not determine a constructor"),
])
def test_traps_and_mistakes_are_refused(text, why, tmp_path):
    with pytest.raises(yaml.YAMLError, match=why):
        read_yaml(text)
    (tmp_path / "vehicle.yaml").write_text(text)
    with pytest.raises(yaml.YAMLError):
        VehicleSpec.from_yaml(tmp_path / "vehicle.yaml")
