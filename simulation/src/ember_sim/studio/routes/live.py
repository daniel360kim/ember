"""The live-update socket."""

from __future__ import annotations

import asyncio
from contextlib import suppress

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, ValidationError

from ..deps import IndexDep
from ..live import Feed

router = APIRouter()


class Subscription(BaseModel):
    subscribe: list[str] = Field(max_length=100)


@router.websocket("/ws")
async def live(socket: WebSocket, index: IndexDep) -> None:
    await socket.accept()
    feed, loop, news = Feed(index), asyncio.get_running_loop(), asyncio.Event()

    async def push() -> None:
        with index.listening(lambda: loop.call_soon_threadsafe(news.set)):
            while True:
                news.clear()
                for message in await asyncio.to_thread(feed.poll):
                    await socket.send_json(message)
                pause = await asyncio.to_thread(feed.pause)
                with suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(news.wait(), pause)

    async def listen() -> None:
        async for text in socket.iter_text():
            feed.subscribe(Subscription.model_validate_json(text).subscribe)

    tasks = [asyncio.create_task(push()), asyncio.create_task(listen())]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    except ValidationError:
        with suppress(WebSocketDisconnect):
            await socket.close(1007, 'expected {"subscribe": ["<run id>", ...]}')
    except WebSocketDisconnect:
        pass
    finally:
        for task in tasks:
            task.cancel()
