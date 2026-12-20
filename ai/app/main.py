from contextlib import asynccontextmanager
import logging
import os
import threading

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import health, ocr, qr, verify, liveness, tamper

logger = logging.getLogger("id-verification")
_WARMUP_DONE = False


def _warmup_ekyc_models() -> None:
    """Pre-load lazy eKYC models (OCR, QR, Face, Liveness, Tamper) in background so
    the first verification request after boot or idle never times out."""
    global _WARMUP_DONE
    try:
        svc = verify.svc
        for name, fn in [
            ("face", lambda: getattr(svc.face, "_ensure_model", lambda: None)()),
            ("ocr", lambda: getattr(svc.ocr, "_ensure_ocr", lambda: None)()),
            ("liveness", lambda: getattr(svc.liveness, "_ensure_model", lambda: None)()),
            ("active_liveness", lambda: getattr(svc.active, "_ensure_landmarker", lambda: None)()),
            ("tamper", lambda: getattr(svc.tamper, "_ensure_model", lambda: None)()),
        ]:
            try:
                fn()
            except Exception as exc:
                logger.warning("Warmup skipped for %s: %s", name, exc)
        _WARMUP_DONE = True
        logger.info("eKYC AI warmup completed.")
    except Exception as exc:
        logger.warning("eKYC AI warmup failed: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(
        target=_warmup_ekyc_models, name="ekyc-warmup", daemon=True
    ).start()
    yield


app = FastAPI(title="AI eKYC Service", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(ocr.router)
app.include_router(qr.router)
app.include_router(verify.router)
app.include_router(liveness.router)
app.include_router(tamper.router)


@app.get("/")
async def root():
    return {"message": "AI eKYC Service is running", "warmed_up": _WARMUP_DONE}


@app.get("/readyz")
async def readyz():
    return {"status": "ok", "warmed_up": _WARMUP_DONE}


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8001"))
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=port,
        reload=False,
        timeout_keep_alive=75,
    )
