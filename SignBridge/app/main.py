import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from app.audio import ROOT
from app.contracts import Burst, Decision
from app.service import Service


@asynccontextmanager
async def lifespan(app):
    app.state.service = Service(os.getenv("SIGNBRIDGE_MODELS"))
    yield
    if "camera" in app.state.service.models:
        app.state.service.models["camera"].engine.close()


app = FastAPI(title="SignBridge", version="0.1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    # Never echo raw capture fields into an error body.
    return JSONResponse(
        status_code=422, content={"detail": "Invalid capture fields or timestamps"}
    )


@app.get("/api/health")
def health(request: Request):
    service = request.app.state.service
    return {
        "version": app.version,
        "available": sorted(service.models),
        "faults": service.faults,
    }


@app.post("/api/turn", response_model=Decision, response_model_exclude_none=True)
def turn(burst: Burst, request: Request):
    try:
        return request.app.state.service.run(burst)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="mobile")
