from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.endpoints import system
from app.schemas.admin import HealthCheckServiceResponse


def test_system_health_is_public_and_omits_internal_details(monkeypatch):
    for name in (
        "_check_db",
        "_check_redis",
        "_check_celery",
        "_check_vector_store",
        "_check_llm",
    ):
        monkeypatch.setattr(
            system,
            name,
            AsyncMock(
                return_value=HealthCheckServiceResponse(
                    status="healthy", message="internal configuration"
                )
            ),
        )
    monkeypatch.setattr(
        system,
        "_check_db",
        AsyncMock(
            return_value=HealthCheckServiceResponse(
                status="unhealthy", error="private-db.example:5432"
            )
        ),
    )

    app = FastAPI()
    app.include_router(system.router, prefix="/api/v1/system")
    client = TestClient(app)
    response = client.get("/api/v1/system/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["overall_status"] == "unhealthy"
    assert payload["services"]["database"]["status"] == "unhealthy"
    assert payload["services"]["redis"]["status"] == "healthy"
    assert "private-db.example" not in response.text
    assert "internal configuration" not in response.text
    assert client.get("/api/v1/system/unsafe-exec/status").status_code == 401
