import os
from functools import lru_cache
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from PIL import Image
from ultralytics import YOLO
import io


security = HTTPBearer()


def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    expected = os.environ.get("API_BEARER_TOKEN")
    if not expected:
        raise HTTPException(status_code=500, detail="API_BEARER_TOKEN not configured")
    if credentials.credentials != expected:
        raise HTTPException(status_code=401, detail="Invalid bearer token")


@lru_cache
def yolo_model():
    return YOLO("yolov8n.pt")


@asynccontextmanager
async def lifecycle(app: FastAPI):
    yolo_model()
    yield


app = FastAPI(title="YOLO Object Detection API", lifespan=lifecycle)



@app.get("/health")
async def health_check():
    return {"status": "healthy"}


@app.post("/detect")
async def detect_objects(file: UploadFile = File(...), _=Depends(verify_token)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    contents = await file.read()
    image = Image.open(io.BytesIO(contents))

    model = yolo_model()
    results = model(image)

    detections = []
    for result in results:
        boxes = result.boxes
        for box in boxes:
            detection = {
                "class_id": int(box.cls[0]),
                "class_name": model.names[int(box.cls[0])],
                "confidence": float(box.conf[0]),
                "bbox": {
                    "x1": float(box.xyxy[0][0]),
                    "y1": float(box.xyxy[0][1]),
                    "x2": float(box.xyxy[0][2]),
                    "y2": float(box.xyxy[0][3]),
                },
            }
            detections.append(detection)

    return JSONResponse(
        content={
            "filename": file.filename,
            "detections": detections,
            "count": len(detections),
        }
    )


@app.post("/detect/classes")
async def detect_specific_classes(
    file: UploadFile = File(...),
    classes: list[str] | None = None,
    _=Depends(verify_token),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    contents = await file.read()
    image = Image.open(io.BytesIO(contents))

    model = yolo_model()

    results = model(image)

    detections = []
    for result in results:
        boxes = result.boxes
        for box in boxes:
            class_name = model.names[int(box.cls[0])]
            if classes is None or class_name in classes:
                detection = {
                    "class_id": int(box.cls[0]),
                    "class_name": class_name,
                    "confidence": float(box.conf[0]),
                    "bbox": {
                        "x1": float(box.xyxy[0][0]),
                        "y1": float(box.xyxy[0][1]),
                        "x2": float(box.xyxy[0][2]),
                        "y2": float(box.xyxy[0][3]),
                    },
                }
                detections.append(detection)

    return JSONResponse(
        content={
            "filename": file.filename,
            "detections": detections,
            "count": len(detections),
        }
    )
