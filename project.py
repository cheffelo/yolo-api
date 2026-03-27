from takk.models import FastAPIApp, Project

from src.settings import TestSettings

project = Project(
    name="yolo-api",
    shared_settings=[TestSettings],

    yolo_api=FastAPIApp(
        "src.app",
        health_check="/health"
    ),
)
