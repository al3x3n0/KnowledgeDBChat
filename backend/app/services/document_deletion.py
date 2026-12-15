"""Deletion rights in the shared document library."""

from typing import Iterable, Optional
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload, load_only, selectinload

from app.models.document import Document, DocumentSource
from app.models.user import User
from app.services.auth_service import is_admin
from app.services.config_values import parse_uuid

MAX_BATCH_DELETE = 50


class DocumentDeletionError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code


def _owns_source(source: DocumentSource, user: User) -> bool:
    """Prefer account IDs, even if a saved username still matches."""
    config = source.config if isinstance(source.config, dict) else {}
    keys = ("requested_by_user_id", "requestedByUserId")
    owner_ids = [config[key] for key in keys if key in config]
    if owner_ids:
        return all(str(owner_id) == str(user.id) for owner_id in owner_ids)

    # Older Git jobs wrote a UUID here, while the UI wrote a username.
    # A UUID-shaped username must never claim another account's import.
    if source.source_type not in ("github", "gitlab"):
        return False
    requested_by = config.get("requested_by", config.get("requestedBy"))
    if not isinstance(requested_by, str) or not requested_by:
        return False
    account_id = parse_uuid(requested_by)
    if account_id is not None:
        return account_id == user.id
    # A newly created account may have reused a former user's name.
    return bool(
        requested_by == user.username
        and user.created_at
        and source.created_at
        and user.created_at <= source.created_at
    )


def can_delete_source_documents(source: DocumentSource, user: Optional[User]) -> bool:
    """Permission on the repository itself. Each document is checked as well."""
    return bool(
        user
        and user.is_active
        and source.source_type in ("github", "gitlab")
        and (is_admin(user) or (user.role == "user" and _owns_source(source, user)))
    )


def can_delete_document(document: Document, user: Optional[User]) -> bool:
    """Use the linked account, never an author name, tag, folder or document metadata."""
    if not user or not user.is_active:
        return False
    if is_admin(user):
        return True
    if user.role != "user":
        return False

    owner = document.owner_persona
    if owner:
        # A historical display-name match could have reassigned the account
        # on a user persona. A conflicting pair is unsafe for either account.
        if (owner.platform_id or "").startswith(("user:", "account:")):
            return owner.user_id == user.id and owner.platform_id in (
                f"user:{user.id}",
                f"account:{user.id}",
            )
        if owner.user_id:
            return owner.user_id == user.id

    # An imported file may credit an external author who has no local account.
    # File uploads, agent notes and URL imports use shared sources instead.
    source = document.source
    return bool(
        source
        and source.source_type in ("github", "gitlab", "arxiv", "generated")
        and _owns_source(source, user)
    )


def require_document_deletion(document: Document, user: Optional[User]) -> None:
    if not can_delete_document(document, user):
        raise DocumentDeletionError(
            403, "You do not have permission to delete this document."
        )
    metadata = document.extra_metadata
    if isinstance(metadata, dict) and metadata.get("is_transcoding"):
        raise DocumentDeletionError(
            409, "Document is being converted. Please wait until it finishes."
        )


async def deletion_actor(
    db: AsyncSession, user_id: UUID, *, refresh: bool = True
) -> User:
    """Re-read the authenticated account before a destructive operation."""
    account_id = parse_uuid(user_id)
    user = (
        await db.get(User, account_id, populate_existing=refresh)
        if account_id
        else None
    )
    if not user or not user.is_active:
        raise DocumentDeletionError(403, "An active account is required.")
    return user


async def deletion_candidates(
    db: AsyncSession,
    user: Optional[User],
    *,
    document_ids: Optional[Iterable[UUID]] = None,
    source_id: Optional[UUID] = None,
) -> dict[UUID, str]:
    """Check every existing target before offering a batch or starting a delete."""
    if (document_ids is None) == (source_id is None):
        raise ValueError("Specify either document IDs or one source")
    query = select(Document).options(
        load_only(
            Document.id,
            Document.title,
            Document.source_id,
            Document.owner_persona_id,
            Document.extra_metadata,
        ),
        selectinload(Document.owner_persona),
        selectinload(Document.source),
    )
    if source_id is not None:
        query = query.where(Document.source_id == source_id)
    else:
        query = query.where(Document.id.in_(document_ids))
    result = await db.execute(query.execution_options(populate_existing=True))
    candidates = {}
    for document in result.scalars():
        require_document_deletion(document, user)
        candidates[document.id] = document.title
    return candidates


async def document_for_deletion(
    db: AsyncSession, document_id: UUID, user_id: UUID, *, lock: bool = False
) -> Optional[Document]:
    """Check previews and recheck the current row before touching any storage."""
    query = (
        select(Document)
        .options(joinedload(Document.owner_persona), joinedload(Document.source))
        .where(Document.id == document_id)
        .execution_options(populate_existing=True)
    )
    if lock:
        query = query.with_for_update(of=Document)
    document = (await db.execute(query)).scalar_one_or_none()
    if document is not None:
        user = await deletion_actor(db, user_id, refresh=lock)
        require_document_deletion(document, user)
    return document
