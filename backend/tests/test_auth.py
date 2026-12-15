"""
Tests for authentication endpoints.
"""

from fastapi.testclient import TestClient


def test_register_user(client: TestClient):
    """Test user registration."""
    response = client.post(
        "/api/v1/auth/register",
        json={
            "username": "newuser",
            "email": "newuser@example.com",
            "password": "newpassword123",
            "full_name": "New User",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"


def test_register_duplicate_username(client: TestClient, test_user):
    """Test registration with duplicate username."""
    response = client.post(
        "/api/v1/auth/register",
        json={
            "username": "testuser",
            "email": "different@example.com",
            "password": "password123",
        },
    )

    assert response.status_code == 400


def test_login(client: TestClient, test_user):
    """Test user login."""
    response = client.post(
        "/api/v1/auth/login",
        data={"username": "testuser", "password": "testpassword123"},
    )

    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"


def test_login_invalid_credentials(client: TestClient, test_user):
    """Test login with invalid credentials."""
    response = client.post(
        "/api/v1/auth/login", data={"username": "testuser", "password": "wrongpassword"}
    )

    assert response.status_code == 401


def test_get_current_user(client: TestClient, auth_headers):
    """Test getting current user info."""
    response = client.get("/api/v1/auth/me", headers=auth_headers)

    assert response.status_code == 200
    data = response.json()
    assert data["username"] == "testuser"
    assert data["email"] == "test@example.com"


def test_get_current_user_unauthorized(client: TestClient):
    """Test getting current user without authentication."""
    response = client.get("/api/v1/auth/me")

    assert response.status_code == 401


def test_edit_and_clear_own_full_name(client: TestClient, auth_headers):
    for entered, expected in [("  Lea Müller  ", "Lea Müller"), ("  ", None)]:
        response = client.put(
            "/api/v1/users/me/profile",
            headers=auth_headers,
            json={"full_name": entered},
        )
        assert response.status_code == 200
        assert response.json()["full_name"] == expected
        assert response.json()["auth_provider"] == "local"
        saved = client.get("/api/v1/auth/me", headers=auth_headers).json()
        assert saved["full_name"] == expected


def test_profile_update_only_accepts_a_bounded_name(client: TestClient, auth_headers):
    url = "/api/v1/users/me/profile"
    assert client.put(url, json={"full_name": "Alice"}).status_code == 401
    for body in [{}, {"full_name": "x" * 201}, {"full_name": "Bob", "role": "admin"}]:
        assert client.put(url, headers=auth_headers, json=body).status_code == 422


async def test_directory_controls_full_name(
    client, test_user, auth_headers, db_session
):
    test_user.auth_provider = "ldap"
    await db_session.commit()
    profile = client.get("/api/v1/auth/me", headers=auth_headers).json()
    assert profile["auth_provider"] == "ldap"
    assert "auth_metadata" not in profile
    assert "auth_subject" not in profile
    response = client.put(
        "/api/v1/users/me/profile", headers=auth_headers, json={"full_name": "Other"}
    )
    assert response.status_code == 400
    assert "managed by the directory" in response.json()["detail"]
