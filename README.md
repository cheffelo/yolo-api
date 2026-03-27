# YOLO Object Detection API

A FastAPI service that exposes a [YOLOv8](https://docs.ultralytics.com/) object detection model behind authenticated endpoints. Upload an image and get back detected objects with bounding boxes, class names, and confidence scores.

## Endpoints

All detection endpoints require a Bearer token via the `Authorization` header.

| Method | Path              | Auth | Description                          |
|--------|-------------------|------|--------------------------------------|
| GET    | `/health`         | No   | Health check                         |
| POST   | `/detect`         | Yes  | Detect all objects in an image       |
| POST   | `/detect/classes` | Yes  | Detect objects, optionally filtering by class |

## Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) - Python package manager
- [Docker](https://www.docker.com/) - required by takk to build and run services

## Getting Started

### 1. Install dependencies

```sh
uv sync
```

### 2. Generate environment config

```sh
uv run takk dotenv
```

This generates a `.env` file with the required configuration, including `API_BEARER_TOKEN` and service URLs resolved by [takk](https://takk.dev).

### 3. Build and run the application

```sh
uv run takk up
```

This builds the Docker image and starts the API. The health check at `/health` is used to verify the service is ready.

## Development

### Running integration tests

```sh
uv run takk test
```

This starts the application (if not already running), resolves service URLs and secrets, then runs the integration test suite against the live API.

### Project structure

```
project.py          # Takk project definition (services, settings)
src/
  app.py            # FastAPI application with YOLO model and auth
  settings.py       # Pydantic settings for test configuration
tests/
  test_api.py       # Integration tests for all endpoints
```

## Learn more

- [takk documentation](https://takk.dev)
- [takk LLM docs](https://takk.dev/llms.txt)
- [Ultralytics YOLO](https://docs.ultralytics.com/)
