from typing import List, Optional
from fastapi import APIRouter, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.services.active_liveness_service import ActiveLivenessService
from app.services.face_service import FaceService

router = APIRouter(prefix="/liveness", tags=["liveness"])
svc = ActiveLivenessService()
face_svc = FaceService()


@router.get("/healthz")
async def liveness_health():
    return {"status": "ok"}


@router.post("/pose")
async def liveness_pose(
    file: UploadFile = File(...),
    reference: Optional[UploadFile] = File(None),
):
    """Estimate head pose (and optional same-person consistency vs reference) for a single frame."""
    try:
        content = await file.read()
        result = await run_in_threadpool(svc.pose, content)
        if reference is not None and result.get("face_found"):
            ref_bytes = await reference.read()
            consistency = await run_in_threadpool(
                face_svc.check_liveness_consistency, ref_bytes, [content]
            )
            result["same_person"] = consistency.get("consistent", True)
            result["identity_score"] = consistency.get("min_score")
        else:
            result["same_person"] = True
        return {"success": True, "result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/active")
async def liveness_active(frames: List[UploadFile] = File(...)):
    """Verify an ordered challenge sequence (straight + left + right)."""
    try:
        payload = [await f.read() for f in frames]
        result = await run_in_threadpool(svc.analyze, payload)
        return {"success": True, "result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
