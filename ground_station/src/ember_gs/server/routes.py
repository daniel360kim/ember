"""The requests of the web application. ``types.ts`` describes them."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, UploadFile, WebSocket
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from ember_proto.framing import VERSIONS

from ..assistant.chat import Assistant
from ..core.commander import Refused
from ..core.flights import NotAFlight, csv_rows
from ..core.ports import find_ports
from ..core.station import Station
from ..core.transport import TransportError
from . import emb1, live


class Connect(BaseModel):
    source: Literal["serial", "sim", "replay"]
    port: str = ""
    baud: int = Field(115200, ge=300, le=4_000_000)
    firmware: Literal[1, 2] = 2
    flight: str = ""
    speed: float = Field(1.0, gt=0, le=50)


class Command(BaseModel):
    name: str
    args: dict[str, Any] = {}


class Change(BaseModel):
    name: str | None = Field(None, max_length=200)
    notes: str | None = Field(None, max_length=20_000)


class GainSet(BaseModel):
    x: dict[str, float]
    y: dict[str, float]


class Items(BaseModel):
    items: list[str]


class Tick(BaseModel):
    done: bool


class Override(BaseModel):
    ids: list[str] = Field(max_length=200)
    on: bool


class Said(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)


class Answer(BaseModel):
    id: str
    ok: bool
    word: str | None = None


def create_routes(station: Station, assistant: Assistant) -> APIRouter:
    api = APIRouter(prefix="/api")
    library = station.library

    @api.websocket("/live")
    async def feed(socket: WebSocket) -> None:
        await live.serve(socket, station, assistant)

    @api.get("/meta")
    def meta() -> dict:
        try:
            number = version("ember-gs")
        except PackageNotFoundError:
            number = "0"
        return {"version": number, "protocols": list(VERSIONS), "folder": str(station.folder), "assistant": assistant.status()}

    # --- connection ---------------------------------------------------------------------------------------------------

    @api.get("/ports")
    def ports() -> list[dict]:
        return [vars(port) for port in find_ports()]

    @api.post("/connect", status_code=204)
    def connect(to: Connect) -> None:
        try:
            match to.source:
                case "serial":
                    station.connect_serial(to.port, to.baud)
                case "sim":
                    station.connect_sim(to.firmware)
                case "replay":
                    station.connect_replay(to.flight, to.speed)
        except TransportError as e:
            raise HTTPException(409, str(e)) from None
        except KeyError:
            raise HTTPException(404, "There is no such recording.") from None

    @api.post("/disconnect", status_code=204)
    def disconnect() -> None:
        station.connect_by_itself = False       # the port may be wanted for flashing
        station.disconnect()

    @api.post("/sim", status_code=204)
    def sim(action: dict[str, Any]) -> None:
        try:
            station.simulate(action)
        except Refused as e:
            raise HTTPException(409, str(e)) from None

    @api.post("/command")
    def command(command: Command) -> dict:
        return station.command(command.name, command.args)

    # --- flights --------------------------------------------------------------------------------------------------------

    def flight_or_404(flight: str) -> None:
        try:
            library.path(flight)
        except KeyError:
            raise HTTPException(404, "There is no such flight.") from None

    @api.get("/flights")
    def flights() -> list[dict]:
        return library.list(busy=station.recorder.path if station.recorder else None)

    @api.post("/flights")
    def add_flight(file: UploadFile) -> dict:
        try:
            return library.info(library.import_file(file.filename or "", file.file.read()))
        except NotAFlight as e:
            raise HTTPException(415, str(e)) from None

    @api.get("/flights/{flight}/data")
    def flight_data(flight: str, n: int = 20_000) -> Response:
        flight_or_404(flight)
        try:
            columns = library.load(flight).thinned(max(n, 100))
        except NotAFlight as e:
            raise HTTPException(415, str(e)) from None
        return Response(emb1.table({"info": library.info(flight), "columns": list(columns)}, columns), media_type=emb1.MEDIA_TYPE)

    @api.get("/flights/{flight}/csv")
    def flight_csv(flight: str) -> Response:
        flight_or_404(flight)
        try:
            rows = csv_rows(library.load(flight))
        except NotAFlight as e:
            raise HTTPException(415, str(e)) from None
        name = flight.rsplit(".", 1)[0].encode("ascii", "replace").decode().replace('"', "_")
        return StreamingResponse(rows, media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{name}.csv"'})

    @api.get("/flights/{flight}/file")
    def flight_file(flight: str) -> Response:
        flight_or_404(flight)
        return FileResponse(library.path(flight), filename=flight, media_type="application/octet-stream")

    @api.patch("/flights/{flight}", status_code=204)
    def change_flight(flight: str, change: Change) -> None:
        flight_or_404(flight)
        library.change(flight, name=change.name, notes=change.notes)

    @api.delete("/flights/{flight}", status_code=204)
    def remove_flight(flight: str) -> None:
        flight_or_404(flight)
        if station.recorder is not None and station.recorder.path is not None and station.recorder.path.name == flight:
            raise HTTPException(409, "This one is being recorded right now. Disconnect first.")
        try:
            library.remove(flight)
        except OSError as e:
            raise HTTPException(409, f"The file cannot be deleted: {e.strerror or e}. Is it open in another program, or being replayed?") from None

    # --- kept on this computer -------------------------------------------------------------------------------------------

    @api.put("/gains/{name}", status_code=204)
    def keep_gains(name: str, gains: GainSet) -> None:
        with station.changed:
            try:
                station.gains.keep(name, gains.x, gains.y)
            except Refused as e:
                raise HTTPException(422, str(e)) from None

    @api.delete("/gains/{name}", status_code=204)
    def drop_gains(name: str) -> None:
        with station.changed:
            try:
                station.gains.drop(name)
            except KeyError:
                raise HTTPException(404, "There is no such set of gains.") from None

    @api.put("/checklist", status_code=204)
    def write_checklist(items: Items) -> None:
        with station.changed:
            station.checks.write(items.items)

    @api.post("/checklist/{item}", status_code=204)
    def tick(item: str, ticked: Tick) -> None:
        with station.changed:
            try:
                station.checks.tick_off(item, ticked.done)
            except KeyError:
                raise HTTPException(404, "That is no longer on the list.") from None

    @api.post("/override", status_code=204)
    def override(what: Override) -> None:
        with station.changed:
            try:
                station.checks.override(what.ids, what.on)
            except KeyError:
                raise HTTPException(404, "There is no such check now.") from None
            except Refused as e:
                raise HTTPException(409, str(e)) from None

    # --- assistant ---------------------------------------------------------------------------------------------------------

    @api.get("/assistant")
    def assistant_view() -> dict:
        return assistant.view()

    @api.post("/assistant", status_code=204)
    def say(said: Said) -> None:
        if problem := assistant.say(said.text):
            raise HTTPException(409, problem)

    @api.post("/assistant/stop", status_code=204)
    def stop() -> None:
        assistant.stop()

    @api.post("/assistant/reset", status_code=204)
    def reset() -> None:
        assistant.reset()

    @api.post("/assistant/answer", status_code=204)
    def answer(answer: Answer) -> None:
        if not assistant.answer(answer.id, answer.ok, answer.word):
            raise HTTPException(409, "This question is no longer open, or the word is wrong.")

    return api
