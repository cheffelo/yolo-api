import io

import httpx
import pytest
from PIL import Image

from src.settings import get_test_settings


@pytest.fixture
def api_url() -> str:
    """Get the YOLO API URL from settings (resolved by takk)."""
    settings = get_test_settings()
    return str(settings.yolo_api_url).rstrip("/")


@pytest.fixture
def auth_headers() -> dict[str, str]:
    """Get authorization headers with the bearer token."""
    settings = get_test_settings()
    return {"Authorization": f"Bearer {settings.api_bearer_token}"}


@pytest.fixture
def sample_image() -> bytes:
    """Create a sample test image."""
    img = Image.new("RGB", (640, 480), color="red")
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer.getvalue()


def test_health_check(api_url: str):
    """Test the health endpoint returns healthy status."""
    response = httpx.get(f"{api_url}/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"


def test_detect_objects(api_url: str, sample_image: bytes, auth_headers: dict[str, str]):
    """Test object detection endpoint with a sample image."""
    files = {"file": ("test.png", sample_image, "image/png")}
    response = httpx.post(f"{api_url}/detect", files=files, headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert "filename" in data
    assert "detections" in data
    assert "count" in data
    assert isinstance(data["detections"], list)
    assert data["count"] == len(data["detections"])


def test_detect_returns_valid_detection_format(api_url: str, sample_image: bytes, auth_headers: dict[str, str]):
    """Test that detections have the correct structure."""
    files = {"file": ("test.png", sample_image, "image/png")}
    response = httpx.post(f"{api_url}/detect", files=files, headers=auth_headers)
    assert response.status_code == 200
    data = response.json()

    for detection in data["detections"]:
        assert "class_id" in detection
        assert "class_name" in detection
        assert "confidence" in detection
        assert "bbox" in detection
        assert isinstance(detection["class_id"], int)
        assert isinstance(detection["class_name"], str)
        assert isinstance(detection["confidence"], float)
        assert 0 <= detection["confidence"] <= 1
        bbox = detection["bbox"]
        assert all(key in bbox for key in ["x1", "y1", "x2", "y2"])


def test_detect_rejects_non_image(api_url: str, auth_headers: dict[str, str]):
    """Test that non-image files are rejected."""
    files = {"file": ("test.txt", b"not an image", "text/plain")}
    response = httpx.post(f"{api_url}/detect", files=files, headers=auth_headers)
    assert response.status_code == 400


def test_detect_specific_classes(api_url: str, sample_image: bytes, auth_headers: dict[str, str]):
    """Test detection with class filtering."""
    files = {"file": ("test.png", sample_image, "image/png")}
    response = httpx.post(f"{api_url}/detect/classes", files=files, headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert "detections" in data
    assert "count" in data


def test_detect_rejects_invalid_token(api_url: str, sample_image: bytes):
    """Test that requests with an invalid bearer token are rejected."""
    files = {"file": ("test.png", sample_image, "image/png")}
    headers = {"Authorization": "Bearer wrong-token"}
    response = httpx.post(f"{api_url}/detect", files=files, headers=headers)
    assert response.status_code == 401


def test_detect_rejects_missing_token(api_url: str, sample_image: bytes):
    """Test that requests without a bearer token are rejected."""
    files = {"file": ("test.png", sample_image, "image/png")}
    response = httpx.post(f"{api_url}/detect", files=files)
    assert response.status_code == 403
