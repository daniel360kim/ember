"""Record what the server's metadata endpoints return, for tests, type generation and the mock.

Run through ``npm run schemas`` with the ember environment active, after changing a spec.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from pydantic.json_schema import GenerateJsonSchema, NoDefault

from ember_sim.core.param_defs import PARAMS
from ember_sim.jobs import JOBS
from ember_sim.sim.result import CHANNELS
from ember_sim.spec import FINISHES, MATERIALS, VehicleSpec

OUT = Path(__file__).resolve().parents[1] / "mock" / "fixtures"
NAMES = {"flight": "mission", "train": "training"}


class WithFactories(GenerateJsonSchema):
    """Also writes the defaults that come from a ``default_factory``."""

    def get_default_value(self, schema):
        if "default_factory" in schema and not schema.get("default_factory_takes_data"):
            return schema["default_factory"]()
        return schema.get("default", NoDefault)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    specs = {"vehicle": VehicleSpec, **{NAMES.get(kind, kind): spec for kind, (spec, _) in JOBS.items()}}
    documents = {
        "schemas": {name: spec.model_json_schema(schema_generator=WithFactories) for name, spec in specs.items()},
        "channels": {name: asdict(channel) for name, channel in CHANNELS.items()},
        "parameters": [asdict(p) for p in PARAMS],
        "materials": {"materials": [m.model_dump() for m in MATERIALS.values()], "finishes": [{"name": k, "roughness": v} for k, v in FINISHES.items()]},
    }
    for name, document in documents.items():
        (OUT / f"{name}.json").write_text(json.dumps(document, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
