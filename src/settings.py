from typing import Annotated

from pydantic import AnyUrl
from pydantic_settings import BaseSettings
from takk.secrets import ServiceUrl


class TestSettings(BaseSettings):
    """Settings for testing the YOLO API.

    Uses ServiceUrl to reference the yolo_api service defined in project.py.
    Takk automatically resolves the URL based on whether we're running locally or in the cloud.
    """

    yolo_api_url: Annotated[AnyUrl, ServiceUrl("yolo_api", "internal")]
    api_bearer_token: str


def get_test_settings() -> TestSettings:
    return TestSettings()
