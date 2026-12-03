"""Punto de entrada de demostración con diagnóstico de disponibilidad."""
from fastapi import Request
from app import create_app

app = create_app()


@app.get("/health")
def health(request: Request):
    from fastapi.responses import JSONResponse

    bundle = getattr(request.app.state, "bundle", None)
    if bundle is None:
        return JSONResponse(status_code=503, content={"status": "unavailable"})
    manifest = bundle["manifest"]
    segmenter = getattr(request.app.state, "segmenter", None)
    segmentation_ready = (
        segmenter is not None
        and segmenter.metadata.get("scenario") == manifest.get("scenario")
        and segmenter.metadata.get("dataset_logical_sha256") == manifest.get("dataset_logical_sha256")
    )
    return JSONResponse(
        status_code=200 if segmentation_ready else 503,
        content={"status": "ready" if segmentation_ready else "degraded",
                 "scenario": manifest["scenario"],
                 "artifact_set_id": manifest["artifact_set_id"],
                 "segmentation_ready": segmentation_ready,
                 "scope": "synthetic academic demonstration"},
    )
