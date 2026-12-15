"""Deletion permissions in the shared library, using real accounts and HTTP."""

import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import pytest
from sqlalchemy import func, select, text

from app.core.config import settings
from app.models.document import Document, DocumentChunk, DocumentSource
from app.models.persona import Persona
from app.models.upload_session import UploadSession
from app.models.user import User
from app.services.auth_service import AuthService
from app.services.document_deletion import (
    DocumentDeletionError,
    can_delete_source_documents,
)
from app.services.document_service import DocumentService
from app.services.persona_service import persona_service
from app.services.storage_service import storage_service
from app.services.vector_store import vector_store_service
from tests.conftest import TEST_ON_POSTGRES, TestSessionLocal
from tests.factories import create_test_document, create_test_document_source

pytestmark = pytest.mark.unit
LIBRARY = "/api/v1/documents"


@pytest.fixture
async def other(db_session, test_user):
    # A display name is not unique. Either user can choose this one.
    user = User(
        username="colleague",
        email="colleague@example.com",
        full_name=test_user.full_name,
        hashed_password="unused",
    )
    db_session.add(user)
    await db_session.commit()
    return user


def _headers(user):
    token = AuthService().create_access_token(user.id)
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def stores(monkeypatch):
    deleted = SimpleNamespace(
        file=AsyncMock(return_value=True), vectors=AsyncMock(), event=Mock()
    )
    monkeypatch.setattr(storage_service, "delete_file", deleted.file)
    monkeypatch.setattr(vector_store_service, "delete_document_chunks", deleted.vectors)
    monkeypatch.setattr(vector_store_service, "add_document_chunks", AsyncMock())
    monkeypatch.setattr(vector_store_service, "initialize", AsyncMock())
    monkeypatch.setattr("app.services.document_service.send_now", deleted.event)
    monkeypatch.setattr(settings, "KNOWLEDGE_GRAPH_ENABLED", False)
    monkeypatch.setattr(settings, "AUTO_SUMMARIZE_ON_PROCESS", False)
    monkeypatch.setattr(settings, "RAG_CHUNKING_STRATEGY", "fixed")
    return deleted


def _nothing_deleted(stores):
    stores.file.assert_not_awaited()
    stores.vectors.assert_not_awaited()
    stores.event.assert_not_called()


async def test_duplicate_upload_and_matching_names_do_not_transfer_ownership(
    client, auth_headers, db_session, other, stores, monkeypatch
):
    async def save(document_id, filename, **kwargs):
        return f"documents/{document_id}/{filename}"

    monkeypatch.setattr(storage_service, "upload_file", save)

    def upload(headers, body):
        response = client.post(
            f"{LIBRARY}/upload",
            headers=headers,
            files={"file": ("notes.txt", body, "text/plain")},
        )
        assert response.status_code == 200, response.text
        return UUID(response.json()["document_id"])

    their_headers = _headers(other)
    original = upload(auth_headers, b"First user's important meeting notes.")
    separate = upload(their_headers, b"Second user's separate notes.")
    assert original != separate
    assert upload(their_headers, b"First user's important meeting notes.") == original

    def permissions(headers):
        response = client.get(f"{LIBRARY}/", headers=headers)
        assert response.status_code == 200, response.text
        return {UUID(row["id"]): row["can_delete"] for row in response.json()["items"]}

    assert permissions(auth_headers) == {original: True, separate: False}
    assert permissions(their_headers) == {original: False, separate: True}
    url = f"{LIBRARY}/{original}"
    detail = client.get(url, headers=their_headers)
    assert detail.status_code == 200, detail.text
    assert detail.json()["can_delete"] is False
    assert client.get(url, headers=auth_headers).json()["can_delete"] is True
    count = (
        select(func.count())
        .select_from(DocumentChunk)
        .where(DocumentChunk.document_id == original)
    )
    chunks = await db_session.scalar(count)
    assert chunks > 0
    stores.event.reset_mock()
    stores.vectors.reset_mock()

    assert client.delete(url, headers=their_headers).status_code == 403
    assert (
        client.delete(f"{LIBRARY}/{separate}", headers=auth_headers).status_code == 403
    )
    _nothing_deleted(stores)
    assert await db_session.scalar(count) == chunks
    assert await db_session.get(Document, original) is not None

    assert client.delete(url, headers=auth_headers).status_code == 200
    stores.file.assert_awaited_once_with(f"documents/{original}/notes.txt")
    stores.vectors.assert_awaited_once_with(original)
    assert await db_session.scalar(count) == 0
    assert await db_session.get(Document, separate) is not None
    assert client.delete(url, headers=auth_headers).status_code == 404


async def test_chunked_upload_belongs_to_the_account_that_started_it(
    client, auth_headers, other, stores, monkeypatch
):
    content = b"Resumable upload from the first account"

    async def download(object_path, local_path):
        Path(local_path).write_bytes(content)
        return True

    monkeypatch.setattr(storage_service, "download_file", download)
    for method, result in (
        ("create_multipart_upload", "multipart-id"),
        ("upload_part", "etag"),
        ("complete_multipart_upload", True),
        ("copy_file", True),
    ):
        monkeypatch.setattr(storage_service, method, AsyncMock(return_value=result))
    monkeypatch.setattr(
        "app.services.transcription_service.get_transcription_service", lambda: None
    )

    started = client.post(
        "/api/v1/upload/init",
        headers=auth_headers,
        data={
            "filename": "recap.txt",
            "file_size": len(content),
            "content_type": "text/plain",
        },
    )
    assert started.status_code == 200, started.text
    session = f"/api/v1/upload/{started.json()['session_id']}"
    sent = client.post(
        f"{session}/chunk",
        headers=auth_headers,
        data={"chunk_number": 0},
        files={"chunk": ("recap.txt", content, "text/plain")},
    )
    assert sent.status_code == 200, sent.text
    theirs = _headers(other)
    assert client.post(f"{session}/complete", headers=theirs).status_code == 404
    completed = client.post(f"{session}/complete", headers=auth_headers)
    assert completed.status_code == 200, completed.text
    document_id = completed.json()["document_id"]
    url = f"{LIBRARY}/{document_id}"
    stores.file.reset_mock()  # Completion removed the temporary upload.

    assert client.get(url, headers=theirs).json()["can_delete"] is False
    assert client.delete(url, headers=theirs).status_code == 403
    _nothing_deleted(stores)
    assert client.get(f"{session}/status", headers=auth_headers).status_code == 200
    assert client.delete(url, headers=auth_headers).status_code == 200
    stores.file.assert_awaited_once_with(f"{document_id}/recap.txt")
    assert client.get(f"{session}/status", headers=auth_headers).status_code == 404


async def test_access_is_checked_before_transcoding_or_cleaning_up_an_upload(
    client, db_session, auth_headers, test_user, other, stores
):
    source = await create_test_document_source(db_session, source_type="file")
    doc = await create_test_document(db_session, source)
    doc.owner_persona_id = await persona_service.owner_id_for_user(
        db_session, test_user.id
    )
    doc.extra_metadata = {"is_transcoding": True}
    doc.file_path = "uploads/clip.mp4"
    session = UploadSession(
        user_id=test_user.id,
        filename="clip.mp4",
        file_size=1234,
        total_chunks=1,
        document_id=doc.id,
        status="completed",
    )
    db_session.add(session)
    await db_session.commit()
    url = f"{LIBRARY}/{doc.id}"

    assert client.delete(url, headers=_headers(other)).status_code == 403
    assert client.delete(url, headers=auth_headers).status_code == 409
    assert (
        client.post(
            f"/api/v1/agent/confirm-delete/{doc.id}", headers=auth_headers
        ).status_code
        == 409
    )
    assert await db_session.get(UploadSession, session.id) is not None
    _nothing_deleted(stores)


async def test_unverified_ownership_is_admin_only(
    client, db_session, auth_headers, admin_headers, test_user, other, stores
):
    source = await create_test_document_source(
        db_session, source_type="file", config={"requested_by": test_user.username}
    )
    doc = await create_test_document(db_session, source)
    doc.author = test_user.full_name
    doc.tags = [test_user.username]
    doc.extra_metadata = {"user_id": str(test_user.id), "owner_id": str(test_user.id)}
    await db_session.commit()
    url = f"{LIBRARY}/{doc.id}"
    assert client.delete(url, headers=auth_headers).status_code == 403

    # Old display-name collisions could leave contradictory links.
    doc.owner_persona = Persona(
        name=test_user.full_name, user_id=test_user.id, platform_id=f"user:{other.id}"
    )
    await db_session.commit()
    original_link = doc.owner_persona_id
    fresh = await persona_service.ensure_user_persona(db_session, other)
    assert fresh.id != original_link
    assert (await persona_service.ensure_user_persona(db_session, other)).id == fresh.id
    await db_session.commit()
    assert client.delete(url, headers=auth_headers).status_code == 403
    assert client.delete(url, headers=_headers(other)).status_code == 403
    _nothing_deleted(stores)
    assert client.get(url, headers=admin_headers).json()["can_delete"] is True
    assert client.delete(url, headers=admin_headers).status_code == 200


async def test_deleting_a_row_preserves_files_referenced_by_other_users(
    db_session, test_user, other, stores
):
    source = await create_test_document_source(db_session, source_type="file")
    mine = await create_test_document(db_session, source, title="My copy")
    theirs = await create_test_document(db_session, source, title="Their copy")
    mine.owner_persona_id = await persona_service.owner_id_for_user(
        db_session, test_user.id
    )
    theirs.owner_persona_id = await persona_service.owner_id_for_user(
        db_session, other.id
    )
    mine.file_path = theirs.file_path = "uploads/shared.txt"
    await db_session.commit()

    assert await DocumentService().delete_document(
        mine.id, db_session, user_id=test_user.id
    )
    assert await db_session.get(Document, theirs.id) is not None
    stores.file.assert_not_awaited()
    stores.vectors.assert_awaited_once_with(mine.id)


@pytest.mark.skipif(not TEST_ON_POSTGRES, reason="Requires PostgreSQL row locks")
async def test_delete_rechecks_the_owner_after_waiting_for_a_transfer(
    db_session, test_user, other, stores
):
    source = await create_test_document_source(db_session, source_type="file")
    doc = await create_test_document(db_session, source)
    doc.owner_persona_id = await persona_service.owner_id_for_user(
        db_session, test_user.id
    )
    doc.file_path = "uploads/transferred.txt"
    new_owner = await persona_service.owner_id_for_user(db_session, other.id)
    await db_session.commit()

    # Hold the update open. Another transaction can still see the old owner.
    doc.owner_persona_id = new_owner
    await db_session.flush()
    async with TestSessionLocal() as waiting:
        pid = await waiting.scalar(text("SELECT pg_backend_pid()"))
        pending = asyncio.create_task(
            DocumentService().delete_document(doc.id, waiting, user_id=test_user.id)
        )

        async def wait_for_row_lock():
            while not await db_session.scalar(
                text("SELECT pg_backend_pid() = ANY(pg_blocking_pids(:pid))"),
                {"pid": pid},
            ):
                assert not pending.done()
                await asyncio.sleep(0.01)

        try:
            await asyncio.wait_for(wait_for_row_lock(), timeout=5)
            _nothing_deleted(stores)
            await db_session.commit()
            with pytest.raises(DocumentDeletionError) as denied:
                await asyncio.wait_for(pending, timeout=5)
            assert denied.value.status_code == 403
        finally:
            if not pending.done():
                pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)

    row = await db_session.get(Document, doc.id, populate_existing=True)
    assert row.owner_persona_id == new_owner
    _nothing_deleted(stores)


def test_legacy_repository_names_do_not_override_malformed_ids_or_claim_old_accounts():
    now = datetime.utcnow()
    user = User(
        id=uuid4(), username="colleague", role="user", is_active=True, created_at=now
    )
    source = DocumentSource(
        source_type="github", created_at=now, config={"requestedBy": user.username}
    )
    assert can_delete_source_documents(source, user)
    source.created_at -= timedelta(days=1)
    assert not can_delete_source_documents(source, user)
    source.created_at = now
    source.config["requested_by_user_id"] = ""
    assert not can_delete_source_documents(source, user)
    source.config.update(
        requested_by_user_id=str(user.id), requestedByUserId=str(uuid4())
    )
    assert not can_delete_source_documents(source, user)
    user.username = str(uuid4())
    source.config = {"requested_by": user.username}
    assert not can_delete_source_documents(source, user)
    source.config = {"requested_by": str(user.id)}
    assert can_delete_source_documents(source, user)


async def test_read_only_or_inactive_owners_cannot_delete_via_service(
    db_session, test_user, stores
):
    source = await create_test_document_source(db_session)
    doc = await create_test_document(db_session, source)
    doc.owner_persona_id = await persona_service.owner_id_for_user(
        db_session, test_user.id
    )
    service = DocumentService()
    for role, active in (("viewer", True), ("user", False), ("admin", False)):
        test_user.role, test_user.is_active = role, active
        await db_session.commit()
        with pytest.raises(DocumentDeletionError) as denied:
            await service.delete_document(doc.id, db_session, user_id=test_user.id)
        assert denied.value.status_code == 403
    assert await db_session.get(Document, doc.id) is not None
    _nothing_deleted(stores)


async def test_git_source_id_takes_priority_over_a_stale_username(
    client, db_session, auth_headers, test_user, other, stores
):
    source = await create_test_document_source(
        db_session,
        source_type="gitlab",
        config={
            "requested_by": test_user.username,
            "requested_by_user_id": str(other.id),
        },
    )
    doc = await create_test_document(db_session, source)
    doc.owner_persona = Persona(name="External Author", platform_id="gitlab:123")
    await db_session.commit()
    url = f"{LIBRARY}/sources/{source.id}/documents"
    detail = client.get(f"{LIBRARY}/{doc.id}", headers=auth_headers).json()
    assert detail["can_delete"] is False
    assert detail["source"]["can_delete_documents"] is False
    assert client.delete(f"{LIBRARY}/{doc.id}", headers=auth_headers).status_code == 403
    assert client.delete(url, headers=auth_headers).status_code == 403
    _nothing_deleted(stores)

    owner = _headers(other)
    detail = client.get(f"{LIBRARY}/{doc.id}", headers=owner).json()
    assert detail["can_delete"] is True
    assert detail["source"]["can_delete_documents"] is True
    assert client.delete(url, headers=owner).json()["deleted"] == 1
    stores.vectors.assert_awaited_once_with(doc.id)


async def test_repository_creator_cannot_delete_an_entire_source_by_cascade(
    client, db_session, test_user, auth_headers, other, stores
):
    created = client.post(
        f"{LIBRARY}/sources/git-repo",
        headers=auth_headers,
        json={"repositories": ["example/project"], "auto_sync": False},
    )
    assert created.status_code == 200, created.text
    data = created.json()
    assert data["config"]["requested_by_user_id"] == str(test_user.id)
    assert data["can_delete_documents"] is True
    source = await db_session.get(DocumentSource, UUID(data["id"]))
    doc = await create_test_document(db_session, source)
    doc.owner_persona_id = await persona_service.owner_id_for_user(db_session, other.id)
    await db_session.commit()

    url = f"{LIBRARY}/sources/{source.id}"
    assert client.delete(url, headers=auth_headers).status_code == 403
    with pytest.raises(DocumentDeletionError) as denied:
        await DocumentService().delete_document_source(
            source.id, db_session, user_id=test_user.id
        )
    assert denied.value.status_code == 403
    assert await db_session.get(Document, doc.id) is not None
    _nothing_deleted(stores)


async def test_generated_project_filename_is_never_treated_as_a_storage_key(
    db_session, test_user, other, stores
):
    source = await create_test_document_source(
        db_session,
        source_type="generated",
        config={"requested_by_user_id": str(test_user.id)},
    )
    doc = await create_test_document(db_session, source)
    doc.file_path = f"{other.id}/notes.txt"
    await db_session.commit()
    service = DocumentService()
    with pytest.raises(DocumentDeletionError) as denied:
        await service.delete_document(doc.id, db_session, user_id=other.id)
    assert denied.value.status_code == 403
    _nothing_deleted(stores)
    assert await service.delete_document(doc.id, db_session, user_id=test_user.id)
    stores.file.assert_not_awaited()
    stores.vectors.assert_awaited_once_with(doc.id)


async def test_bulk_delete_checks_every_file_before_removing_any(
    client, db_session, auth_headers, admin_headers, test_user, other, stores
):
    source = await create_test_document_source(
        db_session, source_type="github", config={"requested_by": test_user.username}
    )
    owned = await create_test_document(db_session, source, title="Repository file")
    separate = await create_test_document(
        db_session, source, title="Another account's file"
    )
    separate.owner_persona_id = await persona_service.owner_id_for_user(
        db_session, other.id
    )
    await db_session.commit()
    url = f"{LIBRARY}/sources/{source.id}/documents"
    assert client.delete(url, headers=auth_headers).status_code == 403
    assert (
        client.delete(f"{LIBRARY}/{separate.id}", headers=auth_headers).status_code
        == 403
    )
    assert await db_session.get(Document, owned.id) is not None
    assert await db_session.get(Document, separate.id) is not None
    _nothing_deleted(stores)

    # A legacy repository recorded the requester's username only.
    assert (
        client.delete(f"{LIBRARY}/{owned.id}", headers=auth_headers).status_code == 200
    )
    assert client.delete(url, headers=admin_headers).json()["deleted"] == 1
    assert await db_session.scalar(select(func.count()).select_from(Document)) == 0
    assert (
        client.delete(
            f"{LIBRARY}/sources/{uuid4()}/documents", headers=auth_headers
        ).status_code
        == 404
    )
