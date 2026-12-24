"""Flights in passing: what the settings on screen would lead to."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from ...spec import MissionSpec
from .. import container
from ..deps import JobsDep, PreviewsDep, WorkspaceDep
from ..preview import TooSlow

router = APIRouter()


@router.post("/preview")
async def preview(request: Request, body: dict[str, Any], workspace: WorkspaceDep, previews: PreviewsDep, jobs: JobsDep) -> Response:
    """The nominal flight of a mission. Clients that want another one meanwhile hang up."""
    jobs.expect()  # whoever looks at previews will want to fly
    workspace.use_motors()  # the folder may have come or gone since the server started
    mission, hung_up = await asyncio.to_thread(workspace.complete, MissionSpec, body), threading.Event()
    flight = asyncio.wrap_future(previews.fly(mission, hung_up.is_set))
    end = asyncio.create_task(_hanging_up(request))
    try:
        await asyncio.wait([flight, end], return_when=asyncio.FIRST_COMPLETED)
        message = flight.result() if flight.done() else None
    except TooSlow as e:
        raise HTTPException(503, str(e)) from None
    except RuntimeError as e:
        raise HTTPException(500, str(e)) from None
    finally:
        hung_up.set()
        flight.cancel()  # if its turn has not come yet
        end.cancel()
    return Response(status_code=204) if message is None else Response(message, media_type=container.MEDIA_TYPE)


async def _hanging_up(request: Request) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass
