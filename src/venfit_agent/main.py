import asyncio
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from .chat import install_chat
from .log import setup_logging
from .quotes import install_quotes
from .runs import Runs, install_runs
from .service import install_errors

# Each Bedrock call holds a thread until it is answered, and so does looking up the address of the
# tool API. The default is six on a node with two CPUs, so a few slow models would stop the tools.
# This is above all model calls (3 per harness) and Titan calls (10) that can run at once.
THREADS = 64


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(THREADS))
    app.state.runs = Runs()
    app.state.ready = True
    try:
        yield
    finally:
        app.state.ready = False
        await app.state.runs.close()


# uvicorn imports this module after its own log setup and before its first line.
setup_logging()
app = FastAPI(title="Ven:Fit Agent", lifespan=lifespan)
install_errors(app)
install_chat(app)
install_runs(app)
install_quotes(app)


@app.get("/healthz")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/readyz", responses={503: {"description": "Not ready"}})
async def readiness(request: Request) -> dict[str, str]:
    if not getattr(request.app.state, "ready", False):
        raise HTTPException(status_code=503, detail="Not ready")
    return {"status": "ready"}
