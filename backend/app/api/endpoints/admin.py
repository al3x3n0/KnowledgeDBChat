"""
Admin API endpoints for system management.
"""
import asyncio
import json
import re
from collections import deque
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID, uuid4

from celery.result import AsyncResult
from croniter import croniter
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Query,
    WebSocket,
    WebSocketDisconnect,
)
from loguru import logger
from sqlalchemy import case, delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.cache import cache_service
from app.core.celery import celery_app
from app.core.config import settings
from app.core.database import get_db
from app.core.exceptions import failure_status, internal_error_detail
from app.core.feature_flags import get_flags as get_feature_flags
from app.core.feature_flags import get_str as get_feature_str
from app.core.feature_flags import set_flag as set_feature_flag
from app.core.feature_flags import set_str as set_feature_str
from app.core.logging import log_error
from app.models.ai_hub_recommendation_feedback import AIHubRecommendationFeedback
from app.models.user import User
from app.schemas.admin import (
    HealthCheckResponse,
    IngestionDBStatusResponse,
    IngestionSourceStatusResponse,
    IngestionStatusResponse,
    IngestionVectorStoreStatusResponse,
    ResearchProgramsStatus,
    SystemStatsResponse,
    TaskTriggerResponse,
)
from app.schemas.ai_hub_feedback_admin import (
    AIHubFeedbackBackfillResponse,
    AIHubFeedbackStatsResponse,
    AIHubFeedbackStatsRow,
)
from app.schemas.ai_hub_plugins import (
    CreateAIHubPluginRequest,
    CreateAIHubPluginResponse,
)
from app.schemas.customer_profile import (
    CustomerProfile,
    CustomerProfileGetResponse,
    CustomerProfileSetRequest,
    CustomerProfileSetResponse,
)
from app.schemas.ldap import (
    LdapImportRequest,
    LdapImportResponse,
    LdapImportUserRow,
    LdapStatusResponse,
    LdapSyncRequest,
    LdapSyncResponse,
    LdapTestRequest,
    LdapTestResponse,
    LdapVouchRequest,
    LdapVouchResponse,
)
from app.services import agent_sandbox_runtime
from app.services.auth_service import require_admin
from app.services.config_values import string_list
from app.services.llm_provider_catalog import builtin_providers
from app.services.llm_routing import (
    DEFAULT_ROUTE_FLAG,
    DefaultLLMRoute,
    configured_default_route,
    resolve_default_route_override,
)
from app.services.llm_service import LLMService
from app.services.vector_store import vector_store_service
from app.tasks.ingestion_tasks import dry_run_source as dry_run_task
from app.tasks.monitoring_tasks import (
    _async_generate_stats,
    generate_stats,
    health_check,
)
from app.tasks.sync_tasks import ingest_from_source, sync_all_sources
from app.utils.background import spawn
from app.utils.http_headers import content_disposition
from app.utils.ingestion_state import (
    get_ingestion_task_mapping,
    set_force_full_flag,
    set_ingestion_cancel_flag,
    set_ingestion_task_mapping,
)

router = APIRouter()


async def _set_download_task(task_id: str, payload: dict, ttl: int = 3600) -> None:
    await cache_service.set(f"admin:download-task:{task_id}", payload, ttl=ttl)


async def _get_download_task(task_id: str) -> dict | None:
    value = await cache_service.get(f"admin:download-task:{task_id}")
    return value if isinstance(value, dict) else None


@router.get("/research-programs", response_model=ResearchProgramsStatus)
async def research_programs_status(current_user: User = Depends(require_admin)):
    """Which research programs this process loaded, and why any were not."""
    from app.agent_core import research_programs

    return research_programs.status()


@router.get("/whisper/status")
async def get_whisper_status(current_user: User = Depends(require_admin)):
    """
    Admin: return Whisper model selection + cache download status.
    """
    from app.services.transcription_service import (
        TRANSCRIPTION_AVAILABLE,
        get_transcription_runtime_config,
        get_transcription_service,
    )

    allowed_sizes = ["tiny", "base", "small", "medium", "large"]
    allowed_devices = ["auto", "cpu", "cuda"]

    selected_model_size = (await get_feature_str("whisper_model_size")) or getattr(
        settings, "WHISPER_MODEL_SIZE", "small"
    )
    selected_device = (await get_feature_str("whisper_device")) or getattr(
        settings, "WHISPER_DEVICE", "auto"
    )
    selected_model_size = str(selected_model_size or "small").strip().lower()
    selected_device = str(selected_device or "auto").strip().lower()
    if selected_model_size not in allowed_sizes:
        selected_model_size = "small"
    if selected_device not in allowed_devices:
        selected_device = "auto"

    cache_dir = Path.home() / ".cache" / "knowledge_db_transcriber" / "whisper"
    models = []
    for name in allowed_sizes:
        # Whisper caches as e.g. base.pt, small.pt (or occasionally variants).
        files = sorted(cache_dir.glob(f"{name}*.pt")) if cache_dir.exists() else []
        total_bytes = 0
        for f in files:
            try:
                total_bytes += int(f.stat().st_size)
            except Exception:
                pass
        models.append(
            {
                "name": name,
                "downloaded": bool(files),
                "files": [f.name for f in files][:10],
                "total_bytes": total_bytes,
            }
        )

    runtime_cfg = get_transcription_runtime_config()
    svc = get_transcription_service() if TRANSCRIPTION_AVAILABLE else None
    initialized = (
        bool(getattr(svc, "_initialized", False)) if svc is not None else False
    )
    loaded_model_size = getattr(svc, "model_size", None) if svc is not None else None
    loaded_device = getattr(svc, "device", None) if svc is not None else None

    return {
        "transcription_available": bool(TRANSCRIPTION_AVAILABLE),
        "selected_model_size": selected_model_size,
        "selected_device": selected_device,
        "available_model_sizes": allowed_sizes,
        "available_devices": allowed_devices,
        "cache_dir": str(cache_dir),
        "models": models,
        "runtime_override": runtime_cfg,
        "service_initialized": initialized,
        "loaded_model_size": loaded_model_size,
        "loaded_device": loaded_device,
    }


@router.get("/ldap/status", response_model=LdapStatusResponse)
async def ldap_status(current_user: User = Depends(require_admin)):
    from app.modules.identity.application import sync_status
    from app.services.ldap_service import ldap_service

    last = await asyncio.to_thread(sync_status.last_report)
    try:
        last_sync = LdapSyncResponse(**last) if last else None
    except Exception:  # noqa: BLE001 - a report from an older shape
        last_sync = None
    return LdapStatusResponse(
        enabled=bool(ldap_service.enabled),
        configured=bool(ldap_service.is_configured()),
        uri=getattr(settings, "LDAP_URI", None),
        base_dn=getattr(settings, "LDAP_BASE_DN", None),
        start_tls=bool(getattr(settings, "LDAP_START_TLS", False)),
        insecure_skip_tls_verify=bool(
            getattr(settings, "LDAP_INSECURE_SKIP_TLS_VERIFY", False)
        ),
        transport=ldap_service.transport(),
        verifies_certificates=ldap_service.verifies_certificates(),
        has_service_account=bool(getattr(settings, "LDAP_BIND_DN", None)),
        role_mapping_configured=ldap_service.role_mapping_configured(),
        group_search_configured=bool(getattr(settings, "LDAP_GROUP_SEARCH_BASE", None)),
        create_user_on_login=bool(getattr(settings, "LDAP_CREATE_USER_ON_LOGIN", True)),
        local_fallback_when_unavailable=bool(
            getattr(settings, "LDAP_LOCAL_FALLBACK_WHEN_UNAVAILABLE", False)
        ),
        problems=ldap_service.problems(),
        unique_id_attribute=getattr(settings, "LDAP_UNIQUE_ID_ATTRIBUTE", None) or None,
        sync_interval_minutes=sync_status.interval_minutes(),
        last_sync=last_sync,
    )


@router.post("/ldap/test", response_model=LdapTestResponse)
async def ldap_test(
    payload: LdapTestRequest,
    current_user: User = Depends(require_admin),
):
    """
    Admin: walk the LDAP configuration the way a login would and say where it
    stops -- settings, transport, the service account, and optionally what the
    directory holds for one login name. Takes no password and changes nothing.
    """
    from app.services.ldap_service import ldap_service

    report = await ldap_service.diagnose_async((payload.username or "").strip() or None)
    return LdapTestResponse(**report)


@router.post("/ldap/import", response_model=LdapImportResponse)
async def ldap_import_users(
    payload: LdapImportRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    """
    Admin: import (or sync) users from LDAP directory into the local DB.

    This does not import passwords. LDAP users must still authenticate via LDAP
    login. Existing accounts are matched and linked by the rules login uses.
    """
    from app.modules.identity.application import directory_import

    entries = await _directory_entries(payload.search_filter, int(payload.limit))
    result = await directory_import.import_entries(
        db,
        entries,
        dry_run=payload.dry_run,
        default_role=payload.default_role,
        overwrite_role=payload.overwrite_role,
    )
    return LdapImportResponse(
        created=result.created,
        updated=result.updated,
        refused=result.refused,
        skipped=max(
            0,
            len(entries)
            - result.created
            - result.updated
            - result.refused
            - result.errors,
        ),
        errors=result.errors,
        rows=[LdapImportUserRow(**vars(row)) for row in result.rows],
    )


@router.post("/ldap/sync", response_model=LdapSyncResponse)
async def ldap_sync_accounts(
    payload: LdapSyncRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    """
    Admin: reconcile directory-managed accounts with the directory now.

    A dry run (the default) says who would be updated, deactivated or
    reactivated, and changes nothing.
    """
    from app.modules.identity.application import directory_sync, sync_status

    entries = await _directory_entries(
        None, int(getattr(settings, "LDAP_SYNC_MAX_ENTRIES", 50000) or 50000)
    )
    report = (
        await directory_sync.sync(db, dry_run=payload.dry_run, entries=entries)
    ).as_dict()
    if not payload.dry_run:
        await asyncio.to_thread(sync_status.save_report, report)
    return LdapSyncResponse(**report)


@router.post("/ldap/vouch", response_model=LdapVouchResponse)
async def ldap_vouch_for_account(
    payload: LdapVouchRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    """
    Admin: vouch for a local account's email, or withdraw the vouch.

    Nothing sends mail, so no address a person typed at sign-up is checked.
    The directory links a self-registered account only by an email an admin
    has vouched for here; the vouch names the address, so a later change of
    email is not covered by it.
    """
    from app.modules.identity.application import directory_accounts

    try:
        user = await directory_accounts.vouch(
            db, payload.username, by=current_user, verified=payload.verified
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except directory_accounts.AccountRefused as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return LdapVouchResponse(
        username=user.username,
        email=user.email,
        is_verified=bool(user.is_verified),
        self_registered=directory_accounts.self_registered(user),
    )


async def _directory_entries(search_filter: Optional[str], limit: int):
    """The directory's entries for a filter (LDAP_IMPORT_FILTER by default),
    or the HTTP error saying why they could not be read."""
    from app.services.ldap_service import LdapError, LdapUnavailable, ldap_service

    if not ldap_service.enabled or not ldap_service.is_configured():
        raise HTTPException(status_code=400, detail="LDAP is not enabled/configured")
    problems = ldap_service.problems()
    if problems:
        raise HTTPException(status_code=400, detail=" ".join(problems))
    search_filter = (
        search_filter or getattr(settings, "LDAP_IMPORT_FILTER", "") or ""
    ).strip()
    if not search_filter:
        raise HTTPException(
            status_code=400,
            detail="search_filter is required (LDAP_IMPORT_FILTER is empty)",
        )
    try:
        return await ldap_service.search_users_async(
            search_filter=search_filter, limit=limit
        )
    except LdapUnavailable as exc:
        raise HTTPException(
            status_code=502, detail=f"The directory could not be searched: {exc}"
        )
    except LdapError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/whisper/config")
async def set_whisper_config(
    payload: dict, current_user: User = Depends(require_admin)
):
    """
    Admin: set Whisper runtime config (model size / device).
    Stored in feature flags and applied as runtime override immediately.
    """
    from app.services.transcription_service import set_transcription_runtime_config

    allowed_sizes = {"tiny", "base", "small", "medium", "large"}
    allowed_devices = {"auto", "cpu", "cuda"}

    model_size = (
        str(payload.get("model_size") or "").strip().lower()
        if isinstance(payload, dict)
        else ""
    )
    device = (
        str(payload.get("device") or "").strip().lower()
        if isinstance(payload, dict)
        else ""
    )
    reinitialize = (
        bool(payload.get("reinitialize", True)) if isinstance(payload, dict) else True
    )

    if not model_size:
        model_size = (
            str(
                (await get_feature_str("whisper_model_size"))
                or getattr(settings, "WHISPER_MODEL_SIZE", "small")
            )
            .strip()
            .lower()
        )
    if not device:
        device = (
            str(
                (await get_feature_str("whisper_device"))
                or getattr(settings, "WHISPER_DEVICE", "auto")
            )
            .strip()
            .lower()
        )

    if model_size not in allowed_sizes:
        raise HTTPException(status_code=400, detail="Invalid whisper model_size")
    if device not in allowed_devices:
        raise HTTPException(status_code=400, detail="Invalid whisper device")

    ok1 = await set_feature_str("whisper_model_size", model_size)
    ok2 = await set_feature_str("whisper_device", device)

    set_transcription_runtime_config(
        model_size=model_size, device=device, reinitialize=reinitialize
    )
    return {
        "updated": {"model_size": bool(ok1), "device": bool(ok2)},
        "effective": {"model_size": model_size, "device": device},
        "reinitialized": bool(reinitialize),
    }


@router.post("/whisper/download")
async def download_whisper_model(
    payload: dict, current_user: User = Depends(require_admin)
):
    """
    Admin: force download/init for selected Whisper model now.
    """
    from app.services.transcription_service import (
        TRANSCRIPTION_AVAILABLE,
        TranscriptionService,
    )

    if not TRANSCRIPTION_AVAILABLE:
        raise HTTPException(
            status_code=400, detail="Transcription module not available on server"
        )

    model_size = (
        str(payload.get("model_size") or "").strip().lower()
        if isinstance(payload, dict)
        else ""
    )
    device = (
        str(payload.get("device") or "").strip().lower()
        if isinstance(payload, dict)
        else ""
    )

    if not model_size:
        model_size = (
            str(
                (await get_feature_str("whisper_model_size"))
                or getattr(settings, "WHISPER_MODEL_SIZE", "small")
            )
            .strip()
            .lower()
        )
    if not device:
        device = (
            str(
                (await get_feature_str("whisper_device"))
                or getattr(settings, "WHISPER_DEVICE", "auto")
            )
            .strip()
            .lower()
        )

    if model_size not in {"tiny", "base", "small", "medium", "large"}:
        raise HTTPException(status_code=400, detail="Invalid whisper model_size")
    if device not in {"auto", "cpu", "cuda"}:
        raise HTTPException(status_code=400, detail="Invalid whisper device")

    try:
        svc = TranscriptionService(model_size=model_size, device=device)
        # Force model load/download.
        svc._ensure_initialized()
        return {
            "status": "ok",
            "model_size": model_size,
            "device": device,
            "message": "Whisper model is ready",
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=internal_error_detail(
                e, "Failed to download/initialize Whisper model"
            ),
        )


@router.post("/whisper/download/start")
async def start_whisper_download(
    payload: dict, current_user: User = Depends(require_admin)
):
    """
    Admin: start Whisper download/init in background and return a task id for progress polling.
    """
    import asyncio
    import threading

    from app.services.transcription_service import (
        TRANSCRIPTION_AVAILABLE,
        TranscriptionService,
    )

    if not TRANSCRIPTION_AVAILABLE:
        raise HTTPException(
            status_code=400, detail="Transcription module not available on server"
        )

    model_size = (
        str(payload.get("model_size") or "").strip().lower()
        if isinstance(payload, dict)
        else ""
    )
    device = (
        str(payload.get("device") or "").strip().lower()
        if isinstance(payload, dict)
        else ""
    )
    if not model_size:
        model_size = (
            str(
                (await get_feature_str("whisper_model_size"))
                or getattr(settings, "WHISPER_MODEL_SIZE", "small")
            )
            .strip()
            .lower()
        )
    if not device:
        device = (
            str(
                (await get_feature_str("whisper_device"))
                or getattr(settings, "WHISPER_DEVICE", "auto")
            )
            .strip()
            .lower()
        )
    if model_size not in {"tiny", "base", "small", "medium", "large"}:
        raise HTTPException(status_code=400, detail="Invalid whisper model_size")
    if device not in {"auto", "cpu", "cuda"}:
        raise HTTPException(status_code=400, detail="Invalid whisper device")

    task_id = uuid4().hex
    await _set_download_task(
        task_id,
        {
            "task_id": task_id,
            "kind": "whisper",
            "status": "queued",
            "progress": 0,
            "model_size": model_size,
            "device": device,
            "message": "Queued",
            "updated_at": datetime.utcnow().isoformat(),
        },
    )

    async def _worker():
        expected_mb = {
            "tiny": 39,
            "base": 74,
            "small": 244,
            "medium": 769,
            "large": 1550,
        }
        cache_dir = Path.home() / ".cache" / "knowledge_db_transcriber" / "whisper"
        cache_dir.mkdir(parents=True, exist_ok=True)

        result: dict[str, Any] = {}
        done = threading.Event()

        def _run():
            try:
                svc = TranscriptionService(model_size=model_size, device=device)
                svc._ensure_initialized()
                result["ok"] = True
            except Exception as e:
                result["error"] = str(e)
            finally:
                done.set()

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()

        await _set_download_task(
            task_id,
            {
                "task_id": task_id,
                "kind": "whisper",
                "status": "running",
                "progress": 5,
                "model_size": model_size,
                "device": device,
                "message": "Initializing Whisper model...",
                "updated_at": datetime.utcnow().isoformat(),
            },
        )

        expected_bytes = int(expected_mb.get(model_size, 100) * 1024 * 1024)
        while not done.is_set():
            files = list(cache_dir.glob(f"{model_size}*.pt"))
            current_bytes = 0
            for f in files:
                try:
                    current_bytes += int(f.stat().st_size)
                except Exception:
                    pass
            if current_bytes > 0:
                pct = min(
                    95, max(10, int((current_bytes / max(expected_bytes, 1)) * 100))
                )
                msg = f"Downloading Whisper {model_size}..."
            else:
                pct = 15
                msg = "Preparing download..."

            await _set_download_task(
                task_id,
                {
                    "task_id": task_id,
                    "kind": "whisper",
                    "status": "running",
                    "progress": pct,
                    "model_size": model_size,
                    "device": device,
                    "message": msg,
                    "updated_at": datetime.utcnow().isoformat(),
                },
            )
            await asyncio.sleep(1.0)

        if result.get("ok"):
            await _set_download_task(
                task_id,
                {
                    "task_id": task_id,
                    "kind": "whisper",
                    "status": "done",
                    "progress": 100,
                    "model_size": model_size,
                    "device": device,
                    "message": "Whisper model is ready",
                    "updated_at": datetime.utcnow().isoformat(),
                },
            )
        else:
            await _set_download_task(
                task_id,
                {
                    "task_id": task_id,
                    "kind": "whisper",
                    "status": "error",
                    "progress": 100,
                    "model_size": model_size,
                    "device": device,
                    "message": result.get("error", "Unknown error"),
                    "updated_at": datetime.utcnow().isoformat(),
                },
            )

    # Kept until it ends: a download the loop alone refers to can be collected
    # half way through, and its status would say "downloading" for ever.
    spawn(_worker(), name=f"whisper-download:{task_id}")
    return {"task_id": task_id, "status": "queued"}


@router.get("/whisper/download/{task_id}")
async def get_whisper_download_status(
    task_id: str, current_user: User = Depends(require_admin)
):
    data = await _get_download_task(task_id)
    if not data or data.get("kind") != "whisper":
        raise HTTPException(status_code=404, detail="Task not found")
    return data


@router.get("/ingestion/status", response_model=IngestionStatusResponse)
async def get_ingestion_status(
    current_user: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    """
    Admin: high-level ingestion/indexing status.

    Designed to answer "are documents actually indexed into the vector store?"
    without requiring embedding models to be loaded.
    """
    from datetime import datetime

    from sqlalchemy import and_

    from app.models.document import (
        Document,
        DocumentChunk,
        DocumentSource,
        DocumentSourceSyncLog,
    )

    ts = datetime.utcnow().isoformat()

    # DB aggregates
    docs_total = int((await db.execute(select(func.count(Document.id)))).scalar() or 0)
    docs_processed = int(
        (
            await db.execute(
                select(func.count(Document.id)).where(Document.is_processed.is_(True))
            )
        ).scalar()
        or 0
    )
    docs_failed = int(
        (
            await db.execute(
                select(func.count(Document.id)).where(
                    Document.processing_error.isnot(None)
                )
            )
        ).scalar()
        or 0
    )
    docs_pending = int(
        (
            await db.execute(
                select(func.count(Document.id)).where(
                    and_(
                        Document.is_processed.is_(False),
                        Document.processing_error.is_(None),
                    )
                )
            )
        ).scalar()
        or 0
    )

    chunks_total = int(
        (await db.execute(select(func.count(DocumentChunk.id)))).scalar() or 0
    )
    chunks_embedded = int(
        (
            await db.execute(
                select(func.count(DocumentChunk.id)).where(
                    DocumentChunk.embedding_id.isnot(None)
                )
            )
        ).scalar()
        or 0
    )
    chunks_missing = int(
        (
            await db.execute(
                select(func.count(DocumentChunk.id)).where(
                    DocumentChunk.embedding_id.is_(None)
                )
            )
        ).scalar()
        or 0
    )

    # Docs with no chunks: left join chunks, count where none
    docs_without_chunks = int(
        (
            await db.execute(
                select(func.count(Document.id))
                .outerjoin(DocumentChunk, DocumentChunk.document_id == Document.id)
                .where(DocumentChunk.id.is_(None))
            )
        ).scalar()
        or 0
    )

    db_status = IngestionDBStatusResponse(
        documents_total=docs_total,
        documents_processed=docs_processed,
        documents_pending=docs_pending,
        documents_failed=docs_failed,
        documents_without_chunks=docs_without_chunks,
        chunks_total=chunks_total,
        chunks_embedded=chunks_embedded,
        chunks_missing_embedding=chunks_missing,
    )

    # Recent doc processing errors (sample)
    recent_errors_rows = (
        await db.execute(
            select(
                Document.id,
                Document.title,
                Document.source_id,
                Document.updated_at,
                Document.processing_error,
            )
            .where(Document.processing_error.isnot(None))
            .order_by(Document.updated_at.desc())
            .limit(25)
        )
    ).all()
    recent_errors = [
        {
            "document_id": str(r[0]),
            "title": r[1],
            "source_id": str(r[2]),
            "updated_at": (r[3].isoformat() if r[3] else None),
            "error": (str(r[4])[:500] if r[4] else None),
        }
        for r in recent_errors_rows
    ]

    # Vector store view (best-effort, no embedding model load)
    provider = (
        str(getattr(settings, "VECTOR_STORE_PROVIDER", "chroma") or "chroma")
        .strip()
        .lower()
    )
    vs = IngestionVectorStoreStatusResponse(provider=provider)
    if provider == "qdrant":
        try:
            from qdrant_client import QdrantClient  # type: ignore

            client = QdrantClient(
                url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY
            )
            collection = settings.QDRANT_COLLECTION_NAME
            vs.collection_name = collection

            try:
                client.get_collection(collection_name=collection)
                vs.collection_exists = True
            except Exception:
                vs.collection_exists = False

            if vs.collection_exists:
                cnt = client.count(collection_name=collection, exact=True)
                vs.points_total = int(getattr(cnt, "count", 0) or 0)
        except Exception as e:
            vs.error = str(e)
    elif provider == "chroma":
        # Avoid initializing Chroma client here; report collection name only.
        vs.collection_name = getattr(settings, "CHROMA_COLLECTION_NAME", None)
        vs.collection_exists = None
        vs.points_total = None

    # Per-source aggregates
    sources = (await db.execute(select(DocumentSource))).scalars().all()

    # Docs per source
    docs_by_source_rows = (
        await db.execute(
            select(
                Document.source_id,
                func.count(Document.id).label("total"),
                func.count(Document.id)
                .filter(Document.is_processed.is_(True))
                .label("processed"),
                func.count(Document.id)
                .filter(
                    and_(
                        Document.is_processed.is_(False),
                        Document.processing_error.is_(None),
                    )
                )
                .label("pending"),
                func.count(Document.id)
                .filter(Document.processing_error.isnot(None))
                .label("failed"),
            ).group_by(Document.source_id)
        )
    ).all()
    docs_by_source = {
        str(r[0]): {
            "total": int(r[1] or 0),
            "processed": int(r[2] or 0),
            "pending": int(r[3] or 0),
            "failed": int(r[4] or 0),
        }
        for r in docs_by_source_rows
    }

    chunks_by_source_rows = (
        await db.execute(
            select(
                Document.source_id,
                func.count(DocumentChunk.id).label("chunks_total"),
                func.count(DocumentChunk.id)
                .filter(DocumentChunk.embedding_id.isnot(None))
                .label("chunks_embedded"),
                func.count(DocumentChunk.id)
                .filter(DocumentChunk.embedding_id.is_(None))
                .label("chunks_missing"),
            )
            .join(DocumentChunk, DocumentChunk.document_id == Document.id)
            .group_by(Document.source_id)
        )
    ).all()
    chunks_by_source = {
        str(r[0]): {
            "chunks_total": int(r[1] or 0),
            "chunks_embedded": int(r[2] or 0),
            "chunks_missing": int(r[3] or 0),
        }
        for r in chunks_by_source_rows
    }

    # Latest sync log per source (Postgres DISTINCT ON)
    last_logs = (
        (
            await db.execute(
                select(DocumentSourceSyncLog)
                .distinct(DocumentSourceSyncLog.source_id)
                .order_by(
                    DocumentSourceSyncLog.source_id,
                    DocumentSourceSyncLog.started_at.desc(),
                )
            )
        )
        .scalars()
        .all()
    )
    last_log_by_source = {str(sync_log.source_id): sync_log for sync_log in last_logs}

    source_statuses: list[IngestionSourceStatusResponse] = []
    for s in sources:
        sid = str(s.id)
        d = docs_by_source.get(
            sid, {"total": 0, "processed": 0, "pending": 0, "failed": 0}
        )
        c = chunks_by_source.get(
            sid, {"chunks_total": 0, "chunks_embedded": 0, "chunks_missing": 0}
        )
        sync_log = last_log_by_source.get(sid)

        last_sync_log = None
        if sync_log is not None:
            last_sync_log = {
                "status": getattr(sync_log, "status", None),
                "started_at": (
                    getattr(sync_log, "started_at", None).isoformat()
                    if getattr(sync_log, "started_at", None)
                    else None
                ),
                "finished_at": (
                    getattr(sync_log, "finished_at", None).isoformat()
                    if getattr(sync_log, "finished_at", None)
                    else None
                ),
                "total_documents": getattr(sync_log, "total_documents", None),
                "processed": getattr(sync_log, "processed", None),
                "created": getattr(sync_log, "created", None),
                "updated": getattr(sync_log, "updated", None),
                "errors": getattr(sync_log, "errors", None),
                "error_message": (
                    str(getattr(sync_log, "error_message", None) or "")[:500] or None
                ),
            }

        source_statuses.append(
            IngestionSourceStatusResponse(
                source_id=sid,
                name=str(getattr(s, "name", "") or ""),
                source_type=str(getattr(s, "source_type", "") or ""),
                is_active=bool(getattr(s, "is_active", False)),
                is_syncing=bool(getattr(s, "is_syncing", False)),
                last_sync=(
                    getattr(s, "last_sync", None).isoformat()
                    if getattr(s, "last_sync", None)
                    else None
                ),
                last_error=(str(getattr(s, "last_error", None) or "")[:500] or None),
                docs_total=d["total"],
                docs_processed=d["processed"],
                docs_pending=d["pending"],
                docs_failed=d["failed"],
                chunks_total=c["chunks_total"],
                chunks_embedded=c["chunks_embedded"],
                chunks_missing_embedding=c["chunks_missing"],
                last_sync_log=last_sync_log,
            )
        )

    # Sort: most problematic first
    source_statuses.sort(
        key=lambda x: (
            -(x.docs_failed or 0),
            -(x.docs_pending or 0),
            -(x.docs_total or 0),
        )
    )

    return IngestionStatusResponse(
        timestamp=ts,
        db=db_status,
        vector_store=vs,
        sources=source_statuses,
        recent_document_errors=recent_errors,
    )


@router.get("/health", response_model=HealthCheckResponse)
async def get_system_health(current_user: User = Depends(require_admin)):
    """
    Get comprehensive system health status.

    Checks the health of all system components:
    - Database connectivity
    - Celery worker status
    - Vector store status
    - LLM service availability

    Args:
        current_user: Current authenticated admin user

    Returns:
        HealthCheckResponse with status of all services

    Raises:
        HTTPException: 500 if health check fails
    """
    try:
        # Trigger health check task
        task = health_check.delay()

        # Wait for result with timeout
        try:
            # Keep this very short; UI should load even if Celery/LLM are still warming up.
            # In a thread: waiting for a Celery result is a blocking read,
            # and on the event loop it held every other request for as long.
            result = await asyncio.to_thread(task.get, timeout=2)
            return HealthCheckResponse(**result)
        except Exception as task_error:
            # If task fails or times out, return basic health check
            logger.warning(f"Health check task failed or timed out: {task_error}")

            # Perform basic health checks directly
            from datetime import datetime

            basic_health = {
                "timestamp": datetime.utcnow().isoformat(),
                "overall_status": "degraded",
                "services": {
                    "celery": {
                        "status": "unhealthy",
                        "error": "Health check task failed or timed out",
                        "task_id": getattr(task, "id", None),
                    }
                },
            }

            # Try to check database directly
            try:
                from sqlalchemy import func, select

                from app.core.database import AsyncSessionLocal
                from app.models.document import DocumentSource

                async with AsyncSessionLocal() as db:
                    result = await db.execute(select(func.count(DocumentSource.id)))
                    source_count = result.scalar()
                    basic_health["services"]["database"] = {
                        "status": "healthy",
                        "message": f"Connected successfully, {source_count} sources configured",
                    }
            except Exception as db_error:
                basic_health["services"]["database"] = {
                    "status": "unhealthy",
                    "error": str(db_error),
                }
                basic_health["overall_status"] = "unhealthy"

            return HealthCheckResponse(**basic_health)

    except Exception as e:
        log_error(e, context={"endpoint": "health_check"})
        raise HTTPException(status_code=500, detail="Failed to get system health")


@router.get("/stats", response_model=SystemStatsResponse)
async def get_system_stats(current_user: User = Depends(require_admin)):
    """
    Get comprehensive system statistics.

    Returns statistics about:
    - Total documents and sources
    - User counts
    - Chat session statistics
    - Vector store statistics

    Args:
        current_user: Current authenticated admin user

    Returns:
        SystemStatsResponse with system statistics

    Raises:
        HTTPException: 500 if stats generation fails
    """
    try:
        # Trigger stats generation task
        task = generate_stats.delay()
        try:
            # Keep this very short; fallback computes quickly without relying on Celery.
            result = await asyncio.to_thread(task.get, timeout=2)
            return SystemStatsResponse(**result)
        except Exception as task_error:
            logger.warning(
                f"Stat task failed or timed out, falling back to direct computation: {task_error}"
            )
            # Fallback: compute stats directly to avoid total failure when Celery unavailable
            try:
                fallback_result = await _async_generate_stats()
                return SystemStatsResponse(**fallback_result)
            except Exception as fallback_error:
                log_error(fallback_error, context={"endpoint": "system_stats_fallback"})
                raise HTTPException(
                    status_code=500, detail="Failed to generate system statistics"
                )

    except HTTPException:
        raise
    except Exception as e:
        log_error(e, context={"endpoint": "system_stats"})
        raise HTTPException(status_code=500, detail="Failed to get system statistics")


@router.get("/flags")
async def get_flags(current_user: User = Depends(require_admin)):
    """Get runtime feature flags (admin)."""
    try:
        return await get_feature_flags()
    except Exception as e:
        logger.error(f"Error getting flags: {e}")
        raise HTTPException(status_code=500, detail="Failed to get flags")


@router.post("/flags")
async def update_flags(flags: dict, current_user: User = Depends(require_admin)):
    """Update runtime feature flags (admin)."""
    try:
        updated = {}
        for name, val in flags.items():
            if name in {
                "knowledge_graph_enabled",
                "summarization_enabled",
                "auto_summarize_on_process",
                "unsafe_code_execution_enabled",
                "repo_symbol_retrieval_enabled",
            }:
                ok = await set_feature_flag(name, bool(val))
                updated[name] = ok
        return {"updated": updated}
    except Exception as e:
        logger.error(f"Error updating flags: {e}")
        raise HTTPException(status_code=500, detail="Failed to update flags")


@router.get("/unsafe-exec/status")
async def get_unsafe_exec_status(current_user: User = Depends(require_admin)):
    """
    Admin: return effective unsafe-code-execution settings + Docker availability checks.

    Uses Redis-backed feature flag overrides when present.
    """
    import asyncio
    import subprocess

    from app.core.config import settings

    flags = await get_feature_flags()
    enabled = bool(flags.get("unsafe_code_execution_enabled", False))
    backend = (await get_feature_str("unsafe_code_exec_backend")) or getattr(
        settings, "UNSAFE_CODE_EXEC_BACKEND", "subprocess"
    )
    backend = str(backend or "subprocess").strip().lower()
    if backend not in {"subprocess", "docker"}:
        backend = "subprocess"
    docker_image = (await get_feature_str("unsafe_code_exec_docker_image")) or getattr(
        settings, "UNSAFE_CODE_EXEC_DOCKER_IMAGE", "python:3.11-slim"
    )
    docker_image = str(docker_image or "python:3.11-slim").strip()

    docker_available = False
    docker_version = None
    docker_image_present = None

    async def _run(cmd: list[str], timeout: float = 2.0) -> tuple[int, str, str]:
        def _do():
            # The limit belongs to the child, not to the wait. wait_for alone
            # stops waiting and leaves the thread blocked on a process nobody
            # will kill: with the daemon hung, every call to this route kept
            # one of the default executor's threads for ever.
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            return p.returncode, p.stdout or "", p.stderr or ""

        return await asyncio.to_thread(_do)

    try:
        code, out, err = await _run(
            ["docker", "version", "--format", "{{.Server.Version}}"], timeout=2.0
        )
        docker_available = code == 0
        docker_version = (
            (out.strip() or err.strip() or None) if docker_available else None
        )
    except Exception:
        docker_available = False
        docker_version = None

    if docker_available:
        try:
            code, _out, _err = await _run(
                ["docker", "image", "inspect", docker_image], timeout=2.0
            )
            docker_image_present = code == 0
        except Exception:
            docker_image_present = None

    return {
        "enabled": bool(enabled),
        "backend": backend,
        "docker": {
            "available": docker_available,
            "server_version": docker_version,
            "image": docker_image,
            "image_present": docker_image_present,
        },
        "limits": {
            "timeout_seconds": int(
                getattr(settings, "UNSAFE_CODE_EXEC_TIMEOUT_SECONDS", 10)
            ),
            "max_memory_mb": int(
                getattr(settings, "UNSAFE_CODE_EXEC_MAX_MEMORY_MB", 512)
            ),
            "docker_cpus": float(
                getattr(settings, "UNSAFE_CODE_EXEC_DOCKER_CPUS", 1.0)
            ),
            "docker_pids_limit": int(
                getattr(settings, "UNSAFE_CODE_EXEC_DOCKER_PIDS_LIMIT", 128)
            ),
        },
        "notes": [
            "Unsafe execution is disabled by default.",
            "Use Docker backend for safer isolation where possible.",
        ],
    }


@router.post("/unsafe-exec/config")
async def set_unsafe_exec_config(
    payload: dict, current_user: User = Depends(require_admin)
):
    """
    Admin: set Redis-backed runtime overrides for unsafe execution.

    Supported keys:
      - enabled (bool) -> unsafe_code_execution_enabled flag
      - backend ('subprocess'|'docker') -> unsafe_code_exec_backend str
      - docker_image (str) -> unsafe_code_exec_docker_image str
    """
    try:
        updated: dict[str, bool] = {}
        if "enabled" in payload:
            ok = await set_feature_flag(
                "unsafe_code_execution_enabled", bool(payload.get("enabled"))
            )
            updated["enabled"] = bool(ok)
        if "backend" in payload:
            backend = str(payload.get("backend") or "").strip().lower()
            if backend not in {"subprocess", "docker"}:
                raise HTTPException(status_code=400, detail="Invalid backend")
            ok = await set_feature_str("unsafe_code_exec_backend", backend)
            updated["backend"] = bool(ok)
        if "docker_image" in payload:
            image = str(payload.get("docker_image") or "").strip()
            if not image:
                raise HTTPException(
                    status_code=400, detail="docker_image cannot be empty"
                )
            ok = await set_feature_str("unsafe_code_exec_docker_image", image)
            updated["docker_image"] = bool(ok)
        return {"updated": updated}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating unsafe exec config: {e}")
        raise HTTPException(
            status_code=500, detail="Failed to update unsafe exec config"
        )


@router.post("/unsafe-exec/docker-pull")
async def pull_unsafe_exec_docker_image(
    payload: dict, current_user: User = Depends(require_admin)
):
    """
    Admin: pull the configured Docker image used for unsafe demo runs.

    Payload:
      - image (optional str): overrides effective image for this pull only.
    """
    import asyncio
    import subprocess

    from app.core.config import settings

    try:
        backend = (await get_feature_str("unsafe_code_exec_backend")) or getattr(
            settings, "UNSAFE_CODE_EXEC_BACKEND", "subprocess"
        )
        backend = str(backend or "subprocess").strip().lower()
        if backend != "docker":
            raise HTTPException(
                status_code=400, detail="Unsafe exec backend is not set to docker"
            )

        image = (
            str(payload.get("image") or "").strip() if isinstance(payload, dict) else ""
        )
        if not image:
            image = (await get_feature_str("unsafe_code_exec_docker_image")) or getattr(
                settings, "UNSAFE_CODE_EXEC_DOCKER_IMAGE", "python:3.11-slim"
            )
            image = str(image or "python:3.11-slim").strip()
        if not image:
            raise HTTPException(status_code=400, detail="Docker image cannot be empty")

        def _pull():
            # Its own limit, so the pull is killed and not left running in
            # a thread nobody is waiting on.
            return subprocess.run(
                ["docker", "pull", image],
                capture_output=True,
                text=True,
                timeout=180.0,
            )

        try:
            proc = await asyncio.to_thread(_pull)
        except subprocess.TimeoutExpired:
            return {
                "image": image,
                "status": "timeout",
                "stdout": "",
                "stderr": "",
                "exit_code": None,
            }
        except FileNotFoundError:
            raise HTTPException(
                status_code=400, detail="Docker is not available on this server"
            )

        stdout = (proc.stdout or "")[-20000:]
        stderr = (proc.stderr or "")[-20000:]
        return {
            "image": image,
            "status": "ok" if proc.returncode == 0 else "error",
            "exit_code": int(proc.returncode),
            "stdout": stdout,
            "stderr": stderr,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error pulling docker image: {e}")
        raise HTTPException(status_code=500, detail="Failed to pull docker image")


@router.post("/unsafe-exec/docker-check")
async def check_unsafe_exec_docker_sandbox(
    payload: dict, current_user: User = Depends(require_admin)
):
    """
    Admin: run a short sandboxed docker command to validate the configured image can execute python.

    Payload:
      - image (optional str): overrides effective image for this check only.
    """
    import asyncio
    import subprocess
    import tempfile
    from pathlib import Path

    from app.core.config import settings

    try:
        backend = (await get_feature_str("unsafe_code_exec_backend")) or getattr(
            settings, "UNSAFE_CODE_EXEC_BACKEND", "subprocess"
        )
        backend = str(backend or "subprocess").strip().lower()
        if backend != "docker":
            raise HTTPException(
                status_code=400, detail="Unsafe exec backend is not set to docker"
            )

        image = (
            str(payload.get("image") or "").strip() if isinstance(payload, dict) else ""
        )
        if not image:
            image = (await get_feature_str("unsafe_code_exec_docker_image")) or getattr(
                settings, "UNSAFE_CODE_EXEC_DOCKER_IMAGE", "python:3.11-slim"
            )
            image = str(image or "python:3.11-slim").strip()
        if not image:
            raise HTTPException(status_code=400, detail="Docker image cannot be empty")

        mem_mb = int(getattr(settings, "UNSAFE_CODE_EXEC_MAX_MEMORY_MB", 512))
        cpus = float(getattr(settings, "UNSAFE_CODE_EXEC_DOCKER_CPUS", 1.0) or 1.0)
        pids = int(getattr(settings, "UNSAFE_CODE_EXEC_DOCKER_PIDS_LIMIT", 128))

        with tempfile.TemporaryDirectory(prefix="unsafe_docker_check_") as tmp:
            Path(tmp, "demo.py").write_text("print('OK')\n", encoding="utf-8")

            container_name = agent_sandbox_runtime.new_container_name()
            cmd = agent_sandbox_runtime.docker_command(
                image=image,
                workdir=str(tmp),
                argv=["python", "-I", "-S", "demo.py"],
                memory=f"{max(64, min(mem_mb, 4096))}m",
                cpus=str(max(0.25, min(cpus, 4.0))),
                pids_limit=str(max(32, min(pids, 1024))),
                name=container_name,
                read_only=True,
            )

            def _run():
                return subprocess.run(cmd, capture_output=True, text=True, timeout=20.0)

            try:
                proc = await asyncio.to_thread(_run)
            except subprocess.TimeoutExpired:
                # The client was killed, and with it the only handle on the
                # container -- except the name.
                await agent_sandbox_runtime.remove_container(container_name)
                return {
                    "image": image,
                    "status": "timeout",
                    "stdout": "",
                    "stderr": "",
                    "exit_code": None,
                }
            except FileNotFoundError:
                raise HTTPException(
                    status_code=400, detail="Docker is not available on this server"
                )

        stdout = (proc.stdout or "")[-5000:]
        stderr = (proc.stderr or "")[-5000:]
        ok = proc.returncode == 0 and "OK" in stdout
        return {
            "image": image,
            "status": "ok" if ok else "error",
            "exit_code": int(proc.returncode),
            "stdout": stdout,
            "stderr": stderr,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error checking docker sandbox: {e}")
        raise HTTPException(status_code=500, detail="Failed to check docker sandbox")


@router.get("/llm/models")
async def list_llm_models(current_user: User = Depends(require_admin)):
    """Models the configured provider offers.

    `list_available_models` asks Ollama specifically -- it fetches
    `{OLLAMA_BASE_URL}/api/tags` -- and this route used to call it whatever
    LLM_PROVIDER said. The stack no longer bundles Ollama, so OLLAMA_BASE_URL
    points at a service name that does not resolve, and every request spent
    ~6s waiting out the DNS failure before returning an empty list and logging
    an ERROR. Measured on a DeepSeek-configured stack: 5.8s for `{"models":
    []}`.

    Ollama remains supported against an instance the operator runs themselves,
    so the query is kept -- just asked only when Ollama is the provider.
    """
    try:
        svc = LLMService()
        provider = str(getattr(settings, "LLM_PROVIDER", "") or "").strip().lower()
        if provider != "ollama":
            # Every other provider serves a fixed catalogue rather than an
            # enumerable one; the configured model is the honest answer.
            return {
                "models": [svc.default_model] if svc.default_model else [],
                "default_model": svc.default_model,
                "provider": provider,
                "enumerable": False,
            }

        models = await svc.list_available_models()
        # Extract names for brevity
        names = [m.get("name") for m in models if isinstance(m, dict)]
        return {
            "models": names,
            "default_model": svc.default_model,
            "provider": provider,
            "enumerable": True,
        }
    except Exception as e:
        logger.error(f"Error listing LLM models: {e}")
        raise HTTPException(status_code=500, detail="Failed to list LLM models")


@router.post("/llm/switch-model")
async def switch_llm_model(
    model_name: str, current_user: User = Depends(require_admin)
):
    """Switch the default LLM model (runtime flag)."""
    try:
        # Save to feature flags; LLMService reads this at call time
        ok = await set_feature_str("llm_default_model", model_name)
        if not ok:
            raise HTTPException(status_code=400, detail="Invalid model name")
        return {"message": "LLM model updated", "model": model_name}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error switching LLM model: {e}")
        raise HTTPException(status_code=500, detail="Failed to switch LLM model")


@router.post("/llm/ollama-pull/start")
async def start_ollama_pull(payload: dict, current_user: User = Depends(require_admin)):
    """
    Admin: start `ollama pull <model>` and return task id for progress polling.
    """
    import asyncio

    model_name = (
        str(payload.get("model_name") or "").strip()
        if isinstance(payload, dict)
        else ""
    )
    if not model_name:
        raise HTTPException(status_code=400, detail="model_name is required")

    task_id = uuid4().hex
    await _set_download_task(
        task_id,
        {
            "task_id": task_id,
            "kind": "ollama_pull",
            "status": "queued",
            "progress": 0,
            "model_name": model_name,
            "message": "Queued",
            "updated_at": datetime.utcnow().isoformat(),
            "logs": [],
        },
    )

    async def _worker():
        import re as _re

        try:
            proc = await asyncio.create_subprocess_exec(
                "ollama",
                "pull",
                model_name,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        except FileNotFoundError:
            await _set_download_task(
                task_id,
                {
                    "task_id": task_id,
                    "kind": "ollama_pull",
                    "status": "error",
                    "progress": 100,
                    "model_name": model_name,
                    "message": "Ollama is not available on this server",
                    "updated_at": datetime.utcnow().isoformat(),
                    "logs": [],
                },
            )
            return
        except Exception as e:
            await _set_download_task(
                task_id,
                {
                    "task_id": task_id,
                    "kind": "ollama_pull",
                    "status": "error",
                    "progress": 100,
                    "model_name": model_name,
                    "message": str(e),
                    "updated_at": datetime.utcnow().isoformat(),
                    "logs": [],
                },
            )
            return

        progress = 2
        logs: list[str] = []
        await _set_download_task(
            task_id,
            {
                "task_id": task_id,
                "kind": "ollama_pull",
                "status": "running",
                "progress": progress,
                "model_name": model_name,
                "message": "Starting ollama pull...",
                "updated_at": datetime.utcnow().isoformat(),
                "logs": logs,
            },
        )

        if proc.stdout is not None:
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                txt = line.decode("utf-8", errors="ignore").strip()
                if not txt:
                    continue
                logs.append(txt)
                logs = logs[-80:]
                # Extract percentage if present.
                ms = _re.findall(r"(\d{1,3})%", txt)
                if ms:
                    try:
                        p = max(min(100, int(x)) for x in ms)
                        progress = max(progress, p)
                    except Exception:
                        pass
                else:
                    progress = min(95, progress + 1)

                await _set_download_task(
                    task_id,
                    {
                        "task_id": task_id,
                        "kind": "ollama_pull",
                        "status": "running",
                        "progress": progress,
                        "model_name": model_name,
                        "message": txt,
                        "updated_at": datetime.utcnow().isoformat(),
                        "logs": logs,
                    },
                )

        rc = await proc.wait()
        if rc == 0:
            await _set_download_task(
                task_id,
                {
                    "task_id": task_id,
                    "kind": "ollama_pull",
                    "status": "done",
                    "progress": 100,
                    "model_name": model_name,
                    "message": "Model downloaded",
                    "updated_at": datetime.utcnow().isoformat(),
                    "logs": logs[-80:],
                },
            )
        else:
            await _set_download_task(
                task_id,
                {
                    "task_id": task_id,
                    "kind": "ollama_pull",
                    "status": "error",
                    "progress": 100,
                    "model_name": model_name,
                    "message": f"ollama pull failed (exit {rc})",
                    "updated_at": datetime.utcnow().isoformat(),
                    "logs": logs[-80:],
                },
            )

    spawn(_worker(), name=f"ollama-pull:{task_id}")
    return {"task_id": task_id, "status": "queued"}


@router.get("/llm/ollama-pull/{task_id}")
async def get_ollama_pull_status(
    task_id: str, current_user: User = Depends(require_admin)
):
    data = await _get_download_task(task_id)
    if not data or data.get("kind") != "ollama_pull":
        raise HTTPException(status_code=404, detail="Task not found")
    return data


@router.get("/llm/routing")
async def get_llm_routing_settings(current_user: User = Depends(require_admin)):
    """Get the deployment fallback and per-tier routing settings."""
    keys = [
        "llm_default_model",
        "llm_provider_fast",
        "llm_model_fast",
        "llm_provider_balanced",
        "llm_model_balanced",
        "llm_provider_deep",
        "llm_model_deep",
    ]
    out = {}
    for k in keys:
        try:
            out[k] = await get_feature_str(k)
        except Exception:
            out[k] = None
    route = await resolve_default_route_override(get_feature_str)
    out["default_route"] = asdict(route) if route else None
    configured = configured_default_route()
    out["configured_default_route"] = asdict(configured) if configured else None
    out["default_route_providers"] = [
        {"id": item["id"], "label": item["label"]} for item in builtin_providers()
    ]
    return out


@router.post("/llm/routing")
async def set_llm_routing_settings(
    payload: dict, current_user: User = Depends(require_admin)
):
    """Set the deployment fallback and per-tier routing settings."""
    allowed = {
        "llm_default_model",
        "llm_provider_fast",
        "llm_model_fast",
        "llm_provider_balanced",
        "llm_model_balanced",
        "llm_provider_deep",
        "llm_model_deep",
    }
    updated = {}
    if "default_route" in payload:
        try:
            route = DefaultLLMRoute.parse(payload["default_route"])
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        updated["default_route"] = await set_feature_str(
            DEFAULT_ROUTE_FLAG, json.dumps(asdict(route) if route else None)
        )
    for k, v in (payload or {}).items():
        if k not in allowed:
            continue
        try:
            ok = await set_feature_str(k, str(v or "").strip())
            updated[k] = bool(ok)
        except Exception:
            updated[k] = False
    return {"updated": updated}


async def _enabled_ids(flag: str) -> dict:
    """An admin-curated id list, stored in a string feature flag as CSV."""
    raw = await get_feature_str(flag)
    return {"enabled": string_list(raw), "raw": raw}


async def _set_enabled_ids(flag: str, payload: dict) -> dict:
    """Store `{"enabled": [...]}` or `{"raw": "a,b"}` under `flag` as CSV.

    The eval-template and dataset-preset routes were two copies of this.
    """
    enabled = payload.get("enabled")
    raw = payload.get("raw")
    if isinstance(enabled, list) or isinstance(raw, str):
        raw = ",".join(string_list(enabled if isinstance(enabled, list) else raw))
    elif enabled is None and raw is None:
        raise HTTPException(status_code=400, detail="Missing 'enabled' or 'raw'")
    else:
        raise HTTPException(status_code=400, detail="Invalid payload")

    if not await set_feature_str(flag, raw):
        raise HTTPException(status_code=400, detail="Failed to update setting")
    return {"ok": True, "enabled": string_list(raw)}


@router.get("/ai-hub/evals/enabled")
async def get_enabled_ai_hub_eval_templates(
    current_user: User = Depends(require_admin),
):
    """
    Get the enabled AI Hub eval template IDs (admin).
    Stored in Redis feature flag key `ai_hub_enabled_eval_templates` as CSV.
    """
    return await _enabled_ids("ai_hub_enabled_eval_templates")


@router.post("/ai-hub/evals/enabled")
async def set_enabled_ai_hub_eval_templates(
    payload: dict,
    current_user: User = Depends(require_admin),
):
    """
    Set enabled AI Hub eval template IDs (admin).
    Payload supports either:
      - {"enabled": ["id1", "id2"]}
      - {"raw": "id1,id2"}
    """
    return await _set_enabled_ids("ai_hub_enabled_eval_templates", payload)


@router.get("/ai-hub/datasets/presets/enabled")
async def get_enabled_ai_hub_dataset_presets(
    current_user: User = Depends(require_admin),
):
    """
    Get the enabled AI Hub dataset preset IDs (admin).
    Stored in Redis feature flag key `ai_hub_enabled_dataset_presets` as CSV.
    """
    return await _enabled_ids("ai_hub_enabled_dataset_presets")


@router.post("/ai-hub/datasets/presets/enabled")
async def set_enabled_ai_hub_dataset_presets(
    payload: dict,
    current_user: User = Depends(require_admin),
):
    """
    Set enabled AI Hub dataset preset IDs (admin).
    Payload supports either:
      - {"enabled": ["id1", "id2"]}
      - {"raw": "id1,id2"}
    """
    return await _set_enabled_ids("ai_hub_enabled_dataset_presets", payload)


def _normalize_profile_keywords(keywords: list[str]) -> list[str]:
    out: list[str] = []
    for k in keywords or []:
        s = str(k).strip()
        if not s:
            continue
        out.append(s.lower())
    # Preserve order but remove duplicates
    seen = set()
    uniq: list[str] = []
    for k in out:
        if k in seen:
            continue
        seen.add(k)
        uniq.append(k)
    return uniq[:100]


@router.get("/ai-hub/customer-profile", response_model=CustomerProfileGetResponse)
async def get_ai_hub_customer_profile(current_user: User = Depends(require_admin)):
    """
    Get the deployment-level customer profile used by AI Scientist.
    Stored in Redis feature flag key `ai_hub_customer_profile` as JSON.
    """
    raw = await get_feature_str("ai_hub_customer_profile")
    if not raw:
        return CustomerProfileGetResponse(profile=None, raw=raw)
    try:
        data = json.loads(raw)
        profile = CustomerProfile.model_validate(data)
        # Normalize keywords for consistency
        profile.keywords = _normalize_profile_keywords(profile.keywords)
        return CustomerProfileGetResponse(profile=profile, raw=raw)
    except Exception:
        # Keep raw for debugging even if schema changed
        return CustomerProfileGetResponse(profile=None, raw=raw)


@router.post("/ai-hub/customer-profile", response_model=CustomerProfileSetResponse)
async def set_ai_hub_customer_profile(
    payload: CustomerProfileSetRequest,
    current_user: User = Depends(require_admin),
):
    """
    Set the deployment-level customer profile used by AI Scientist (admin).
    """
    from uuid import uuid4

    profile = payload.profile
    if profile.id is None:
        profile.id = uuid4()
    profile.keywords = _normalize_profile_keywords(profile.keywords)
    # mode="json": the profile carries a UUID, which json.dumps cannot write.
    # This always assigns one above, so saving a profile always raised and
    # no customer profile was ever stored.
    raw = json.dumps(profile.model_dump(mode="json"), ensure_ascii=False)
    ok = await set_feature_str("ai_hub_customer_profile", raw)
    if not ok:
        raise HTTPException(status_code=400, detail="Failed to update setting")
    return CustomerProfileSetResponse(ok=True, profile=profile, raw=raw)


@router.delete("/ai-hub/recommendation-feedback")
async def clear_ai_hub_recommendation_feedback(
    profile_id: UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    """
    Clear stored AI Scientist learning feedback for a given customer profile (admin).
    This is useful during pilots/experiments when you want to reset the learning loop.
    """
    res = await db.execute(
        delete(AIHubRecommendationFeedback).where(
            AIHubRecommendationFeedback.customer_profile_id == profile_id
        )
    )
    await db.commit()
    deleted = int(getattr(res, "rowcount", 0) or 0)
    return {"ok": True, "deleted": deleted}


@router.get(
    "/ai-hub/recommendation-feedback/stats", response_model=AIHubFeedbackStatsResponse
)
async def get_ai_hub_recommendation_feedback_stats(
    profile_id: UUID,
    limit: int = 50,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    """
    Aggregate accept/reject counts by (item_type, item_id) for a given customer profile (admin).
    """
    limit = max(1, min(int(limit or 50), 200))
    res = await db.execute(
        select(
            AIHubRecommendationFeedback.item_type,
            AIHubRecommendationFeedback.item_id,
            func.sum(
                case((AIHubRecommendationFeedback.decision == "accept", 1), else_=0)
            ).label("accepts"),
            func.sum(
                case((AIHubRecommendationFeedback.decision == "reject", 1), else_=0)
            ).label("rejects"),
        )
        .where(AIHubRecommendationFeedback.customer_profile_id == profile_id)
        .group_by(
            AIHubRecommendationFeedback.item_type, AIHubRecommendationFeedback.item_id
        )
        .order_by(
            (
                func.sum(
                    case((AIHubRecommendationFeedback.decision == "accept", 1), else_=0)
                )
                - func.sum(
                    case((AIHubRecommendationFeedback.decision == "reject", 1), else_=0)
                )
            ).desc()
        )
        .limit(limit)
    )
    rows = []
    for item_type, item_id, accepts, rejects in res.all():
        a = int(accepts or 0)
        r = int(rejects or 0)
        rows.append(
            AIHubFeedbackStatsRow(
                item_type=item_type, item_id=item_id, accepts=a, rejects=r, net=a - r
            )
        )
    return AIHubFeedbackStatsResponse(profile_id=profile_id, rows=rows)


@router.post(
    "/ai-hub/recommendation-feedback/backfill-profile-id",
    response_model=AIHubFeedbackBackfillResponse,
)
async def backfill_ai_hub_feedback_profile_id(
    profile_id: UUID,
    profile_name: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    """
    Backfill `customer_profile_id` on legacy feedback rows using `customer_profile_name`.

    This is safe to run multiple times. Only updates rows where customer_profile_id IS NULL.
    """
    name = (profile_name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="profile_name required")
    res = await db.execute(
        update(AIHubRecommendationFeedback)
        .where(
            AIHubRecommendationFeedback.customer_profile_id.is_(None),
            AIHubRecommendationFeedback.customer_profile_name == name,
        )
        .values(customer_profile_id=profile_id)
    )
    await db.commit()
    return AIHubFeedbackBackfillResponse(
        ok=True, profile_id=profile_id, updated=int(getattr(res, "rowcount", 0) or 0)
    )


def _safe_plugin_id(raw: str) -> str:
    val = (raw or "").strip()
    if not val:
        raise HTTPException(status_code=400, detail="Plugin id is required")
    # Conservative: lowercase letters, digits, underscores, dashes, dots.
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{1,127}", val):
        raise HTTPException(status_code=400, detail="Invalid plugin id format")
    return val


@router.post("/ai-hub/plugins/create", response_model=CreateAIHubPluginResponse)
async def create_ai_hub_plugin(
    payload: CreateAIHubPluginRequest,
    current_user: User = Depends(require_admin),
):
    """
    Create (persist) an AI Hub plugin JSON file on disk (admin).

    This makes AI Scientist recommendations actionable:
    - dataset presets: backend/app/plugins/ai_hub/dataset_presets/<id>.json
    - eval templates: backend/app/plugins/ai_hub/eval_templates/<id>.json
    """
    plugin = payload.plugin or {}
    plugin_id = _safe_plugin_id(str(plugin.get("id") or ""))

    warnings: list[str] = []

    if payload.plugin_type == "dataset_preset":
        required = ["id", "name", "description", "dataset_type", "generation_prompt"]
        missing = [k for k in required if not plugin.get(k)]
        if missing:
            raise HTTPException(
                status_code=400, detail=f"Missing required fields: {', '.join(missing)}"
            )
        base_dir = (
            Path(settings.AI_HUB_DATASET_PRESETS_DIR)
            if getattr(settings, "AI_HUB_DATASET_PRESETS_DIR", None)
            else Path(__file__).resolve().parents[2]
            / "plugins"
            / "ai_hub"
            / "dataset_presets"
        )
    else:
        required = ["id", "name", "description", "version", "rubric", "cases"]
        missing = [k for k in required if plugin.get(k) is None]
        if missing:
            raise HTTPException(
                status_code=400, detail=f"Missing required fields: {', '.join(missing)}"
            )
        if (
            not isinstance(plugin.get("cases"), list)
            or len(plugin.get("cases") or []) == 0
        ):
            warnings.append(
                "Eval template has no cases; add at least 1 case for useful scoring."
            )
        base_dir = (
            Path(settings.AI_HUB_EVAL_TEMPLATES_DIR)
            if getattr(settings, "AI_HUB_EVAL_TEMPLATES_DIR", None)
            else Path(__file__).resolve().parents[2]
            / "plugins"
            / "ai_hub"
            / "eval_templates"
        )

    base_dir.mkdir(parents=True, exist_ok=True)
    path = base_dir / f"{plugin_id}.json"

    overwritten = False
    if path.exists():
        if not payload.overwrite:
            raise HTTPException(
                status_code=409,
                detail="Plugin already exists (set overwrite=true to replace)",
            )
        overwritten = True

    # Enforce that the filename is derived from the plugin id to prevent path traversal.
    try:
        serialized = json.dumps(plugin, ensure_ascii=False, indent=2)
    except Exception:
        raise HTTPException(status_code=400, detail="Plugin JSON is not serializable")

    path.write_text(serialized.strip() + "\n", encoding="utf-8")

    return CreateAIHubPluginResponse(
        ok=True,
        plugin_type=payload.plugin_type,
        plugin_id=plugin_id,
        path=str(path),
        overwritten=overwritten,
        warnings=warnings or None,
    )


@router.post("/sync/all", response_model=TaskTriggerResponse)
async def trigger_full_sync(
    background_tasks: BackgroundTasks, current_user: User = Depends(require_admin)
):
    """Trigger synchronization of all data sources."""
    try:
        # Trigger sync task
        task = sync_all_sources.delay()

        return TaskTriggerResponse(
            task_id=task.id, message="Full synchronization started", status="triggered"
        )

    except Exception as e:
        logger.error(f"Error triggering full sync: {e}")
        raise HTTPException(status_code=500, detail="Failed to trigger synchronization")


@router.post("/sync/source/{source_id}", response_model=TaskTriggerResponse)
async def trigger_source_sync(
    source_id: UUID,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(require_admin),
    force_full: bool = False,
):
    """Trigger synchronization of a specific data source."""
    try:
        # Optionally set force_full flag for ingestion
        if force_full:
            await set_force_full_flag(str(source_id), ttl=600)
        # Trigger source-specific sync task
        task = ingest_from_source.delay(str(source_id))
        # Map source->task for cancellation
        await set_ingestion_task_mapping(str(source_id), task.id, ttl=3600)

        return TaskTriggerResponse(
            task_id=task.id,
            message=f"Source synchronization started for {source_id}",
            status="triggered",
        )

    except Exception as e:
        logger.error(f"Error triggering source sync: {e}")
        raise HTTPException(
            status_code=500, detail="Failed to trigger source synchronization"
        )


@router.websocket("/sources/{source_id}/ingestion-progress")
async def ingestion_progress_websocket(websocket: WebSocket, source_id: UUID):
    """WebSocket endpoint for real-time ingestion progress updates (admin only)."""
    from app.utils.websocket_auth import require_websocket_auth
    from app.utils.websocket_manager import websocket_manager

    try:
        user = await require_websocket_auth(websocket)
        if not user.is_admin():
            await websocket.close(code=1008, reason="Admin required")
            return
    except WebSocketDisconnect:
        return
    except Exception:
        await websocket.close(code=1008, reason="Authentication failed")
        return
    await websocket_manager.connect(websocket, str(source_id))
    try:
        while True:
            try:
                data = await websocket.receive_text()
                if data == "ping":
                    await websocket.send_text("pong")
            except WebSocketDisconnect:
                break
    finally:
        websocket_manager.disconnect(websocket, str(source_id))


@router.post("/sources/{source_id}/clear-error")
async def clear_source_error(
    source_id: UUID,
    current_user: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    """Clear last_error for a document source (admin)."""
    try:
        from sqlalchemy import select

        from app.models.document import DocumentSource as _DS

        result = await db.execute(select(_DS).where(_DS.id == source_id))
        src = result.scalar_one_or_none()
        if not src:
            raise HTTPException(status_code=404, detail="Source not found")
        src.last_error = None
        await db.commit()
        return {"message": "Cleared last error"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error clearing source error: {e}")
        raise HTTPException(status_code=500, detail="Failed to clear error")


@router.post("/sources/{source_id}/dry-run")
async def dry_run_source(
    source_id: UUID,
    current_user: User = Depends(require_admin),
    overrides: Dict[str, Any] | None = None,
):
    """Run a dry-run ingestion; returns counts and a small sample inline."""
    try:
        task = dry_run_task.delay(str(source_id), overrides or {})
        # In a thread. This waited up to a minute for the worker with a
        # blocking read on the event loop: for that minute the API process
        # served nobody else.
        result = await asyncio.to_thread(task.get, timeout=60)
        return result
    except Exception as e:
        logger.error(f"Dry-run failed: {e}")
        raise HTTPException(status_code=500, detail="Dry-run failed")


@router.post("/sources/{source_id}/cancel")
async def cancel_source_sync(
    source_id: UUID, current_user: User = Depends(require_admin)
):
    """Cancel an active ingestion task for a source (best-effort)."""
    try:
        task_id = None
        task_id = await get_ingestion_task_mapping(str(source_id))
        # Set cancel flag so task loop can exit gracefully
        await set_ingestion_cancel_flag(str(source_id), ttl=600)
        if task_id:
            try:
                AsyncResult(task_id, app=celery_app).revoke(terminate=True)
            except Exception:
                pass
        return {"message": "Cancellation requested", "task_id": task_id}
    except Exception as e:
        logger.error(f"Cancel sync failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to request cancellation")


@router.get("/sources/next-run")
async def get_sources_next_run(
    current_user: User = Depends(require_admin), db: AsyncSession = Depends(get_db)
):
    """Return next scheduled run time for all active sources based on config (cron or interval)."""
    try:
        from sqlalchemy import select

        from app.models.document import DocumentSource as _DS

        res = await db.execute(select(_DS).where(_DS.is_active.is_(True)))
        sources = res.scalars().all()
        # Aware UTC. `last_sync` comes back aware from Postgres, and against
        # a naive now the interval branch raised (next_run came back None).
        # A naive ISO string is also read by the browser as local time.
        now = datetime.now(timezone.utc)
        items = []
        for s in sources:
            cfg = s.config or {}
            if not cfg.get("auto_sync"):
                items.append({"source_id": str(s.id), "next_run": None})
                continue
            next_run = None
            cron_expr = cfg.get("cron")
            interval_min = int(cfg.get("sync_interval_minutes", 0) or 0)
            try:
                if cron_expr:
                    it = croniter(cron_expr, now)
                    nr = it.get_next(datetime)
                    next_run = nr.isoformat()
                elif interval_min > 0:
                    last = s.last_sync
                    if last is not None and last.tzinfo is None:
                        last = last.replace(tzinfo=timezone.utc)
                    base = last or now
                    nr = base + timedelta(minutes=interval_min)
                    if nr < now:
                        nr = now + timedelta(minutes=interval_min)
                    next_run = nr.isoformat()
            except Exception:
                next_run = None
            items.append({"source_id": str(s.id), "next_run": next_run})
        return {"items": items, "count": len(items)}
    except Exception as e:
        logger.error(f"Get next-run failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to compute next run")


@router.post("/validate-cron")
async def validate_cron(cron: str, current_user: User = Depends(require_admin)):
    """Validate a cron expression and return the next run timestamp if valid."""
    try:
        now = datetime.now(timezone.utc)
        it = croniter(cron, now)
        nr = it.get_next(datetime)
        return {"valid": True, "next_run": nr.isoformat()}
    except Exception as e:
        return {"valid": False, "error": str(e)}


@router.get("/sources/{source_id}/sync-logs")
async def get_source_sync_logs(
    source_id: UUID,
    limit: int = 20,
    offset: int = 0,
    current_user: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    """Return recent sync logs for a source."""
    try:
        from sqlalchemy import desc, select

        from app.models.document import DocumentSourceSyncLog as _Log

        limit = max(1, min(200, limit))
        offset = max(0, offset)
        res = await db.execute(
            select(_Log)
            .where(_Log.source_id == source_id)
            .order_by(desc(_Log.started_at))
            .offset(offset)
            .limit(limit)
        )
        logs = res.scalars().all()
        items = []
        for sync_log in logs:
            items.append(
                {
                    "id": str(sync_log.id),
                    "status": sync_log.status,
                    "task_id": sync_log.task_id,
                    "started_at": (
                        sync_log.started_at.isoformat() if sync_log.started_at else None
                    ),
                    "finished_at": (
                        sync_log.finished_at.isoformat()
                        if sync_log.finished_at
                        else None
                    ),
                    "total_documents": sync_log.total_documents,
                    "processed": sync_log.processed,
                    "created": sync_log.created,
                    "updated": sync_log.updated,
                    "errors": sync_log.errors,
                    "error_message": sync_log.error_message,
                }
            )
        return {"items": items}
    except Exception as e:
        logger.error(f"Get sync logs failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to get sync logs")


@router.get("/sources/{source_id}/sync-logs.csv")
async def export_source_sync_logs_csv(
    source_id: UUID,
    limit: int = 1000,
    offset: int = 0,
    current_user: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    """Export sync logs as CSV for a source."""
    try:
        from sqlalchemy import desc, select

        from app.models.document import DocumentSourceSyncLog as _Log

        limit = max(1, min(5000, limit))
        offset = max(0, offset)
        res = await db.execute(
            select(_Log)
            .where(_Log.source_id == source_id)
            .order_by(desc(_Log.started_at))
            .offset(offset)
            .limit(limit)
        )
        logs = res.scalars().all()
        import csv
        import io

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id",
                "task_id",
                "status",
                "started_at",
                "finished_at",
                "total_documents",
                "processed",
                "created",
                "updated",
                "errors",
                "error_message",
            ]
        )
        for sync_log in logs:
            writer.writerow(
                [
                    str(sync_log.id),
                    sync_log.task_id or "",
                    sync_log.status or "",
                    (sync_log.started_at.isoformat() if sync_log.started_at else ""),
                    (sync_log.finished_at.isoformat() if sync_log.finished_at else ""),
                    sync_log.total_documents or 0,
                    sync_log.processed or 0,
                    sync_log.created or 0,
                    sync_log.updated or 0,
                    sync_log.errors or 0,
                    (sync_log.error_message or "")
                    .replace("\n", " ")
                    .replace("\r", " "),
                ]
            )
        from fastapi import Response

        csv_data = buf.getvalue()
        headers = {
            "Content-Disposition": content_disposition(f"sync_logs_{source_id}.csv")
        }
        return Response(content=csv_data, media_type="text/csv", headers=headers)
    except Exception as e:
        logger.error(f"Export sync logs CSV failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to export CSV")


@router.post("/vector-store/reset")
async def reset_vector_store(
    current_user: User = Depends(require_admin), db: AsyncSession = Depends(get_db)
):
    """Reset the vector store (delete all embeddings)."""
    try:
        await vector_store_service.initialize()

        await vector_store_service.reset_collection()

        # Reset processing status for all documents
        from sqlalchemy import update

        from app.models.document import Document

        await db.execute(
            update(Document).values(is_processed=False, processing_error=None)
        )
        await db.commit()

        logger.warning("Vector store reset by admin user")

        return {"message": "Vector store reset successfully"}

    except Exception as e:
        logger.error(f"Error resetting vector store: {e}")
        raise HTTPException(
            status_code=failure_status(e), detail="Failed to reset vector store"
        )


@router.get("/vector-store/stats")
async def get_vector_store_stats(current_user: User = Depends(require_admin)):
    """
    Get vector store statistics.

    Returns:
        Dictionary with vector store statistics including:
        - total_chunks: Number of chunks in the collection
        - collection_name: Name of the ChromaDB collection
        - embedding_model: Currently active embedding model
        - available_models: List of available embedding models
    """
    try:
        await vector_store_service.initialize()

        stats = await vector_store_service.get_collection_stats()
        return stats

    except Exception as e:
        log_error(e, context={"endpoint": "vector_store_stats"})
        # The store is somewhere else and did not answer: unavailable, not
        # a fault in this server.
        raise HTTPException(
            status_code=503, detail="Failed to get vector store statistics"
        )


@router.post("/vector-store/switch-model")
async def switch_embedding_model(
    model_name: str, current_user: User = Depends(require_admin)
):
    """
    Switch the embedding model (admin only).

    Args:
        model_name: Name of the embedding model to switch to
        current_user: Current authenticated admin user

    Returns:
        Success message with model information

    Note:
        Changing models requires reprocessing all documents for best results.
    """
    try:
        await vector_store_service.initialize()

        success = await vector_store_service.switch_embedding_model(model_name)

        if success:
            return {
                "message": f"Switched to embedding model: {model_name}",
                "current_model": vector_store_service.get_current_model(),
                "warning": "Existing documents should be reprocessed for consistency",
            }
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to switch model. Available models: {settings.EMBEDDING_MODEL_OPTIONS}",
            )

    except HTTPException:
        raise
    except Exception as e:
        log_error(
            e, context={"endpoint": "switch_embedding_model", "model": model_name}
        )
        raise HTTPException(status_code=500, detail="Failed to switch embedding model")


@router.get("/tasks/status")
async def get_task_status(
    current_user: User = Depends(require_admin), db: AsyncSession = Depends(get_db)
):
    """Get status of background tasks including ingestion tasks."""
    try:
        from sqlalchemy import select

        from app.core.celery import celery_app
        from app.models.document import DocumentSource as _DocumentSource

        # Each of these broadcasts to the workers and waits for replies (None
        # when no worker answers). Three blocking waits, so they go to a
        # thread together and not onto the event loop.
        def _inspect():
            inspector = celery_app.control.inspect()
            return (
                inspector.active() or {},
                inspector.scheduled() or {},
                inspector.reserved() or {},
            )

        active_tasks, scheduled_tasks, reserved_tasks = await asyncio.to_thread(
            _inspect
        )

        # Also get active ingestion tasks from sources
        ingestion_tasks = []
        try:
            stmt = select(_DocumentSource).where(_DocumentSource.is_syncing.is_(True))
            result = await db.execute(stmt)
            syncing_sources = result.scalars().all()

            for source in syncing_sources:
                task_id = None
                try:
                    task_id = await get_ingestion_task_mapping(str(source.id))
                except Exception:
                    pass

                ingestion_tasks.append(
                    {
                        "source_id": str(source.id),
                        "source_name": source.name,
                        "source_type": source.source_type,
                        "task_id": task_id,
                        "status": "syncing",
                    }
                )

            # Also check for pending tasks (have task_id but not syncing yet)
            all_sources_stmt = select(_DocumentSource)
            all_result = await db.execute(all_sources_stmt)
            all_sources = all_result.scalars().all()

            for source in all_sources:
                if source.is_syncing:
                    continue  # Already included above
                try:
                    task_id = await get_ingestion_task_mapping(str(source.id))
                    if task_id:
                        ingestion_tasks.append(
                            {
                                "source_id": str(source.id),
                                "source_name": source.name,
                                "source_type": source.source_type,
                                "task_id": task_id,
                                "status": "pending",
                            }
                        )
                except Exception:
                    pass
        except Exception as ing_err:
            logger.warning(f"Error getting ingestion tasks: {ing_err}")

        return {
            "active_tasks": active_tasks,
            "scheduled_tasks": scheduled_tasks,
            "reserved_tasks": reserved_tasks,
            "ingestion_tasks": ingestion_tasks,
        }

    except Exception as e:
        logger.error(f"Error getting task status: {e}")
        # Return empty dicts on error instead of raising exception
        return {
            "active_tasks": {},
            "scheduled_tasks": {},
            "reserved_tasks": {},
            "ingestion_tasks": [],
        }


@router.post("/tasks/purge")
async def purge_tasks(current_user: User = Depends(require_admin)):
    """Purge all pending tasks."""
    try:
        from app.core.celery import celery_app

        # Purge all tasks
        await asyncio.to_thread(celery_app.control.purge)

        logger.warning("All pending tasks purged by admin user")

        return {"message": "All pending tasks purged"}

    except Exception as e:
        logger.error(f"Error purging tasks: {e}")
        raise HTTPException(status_code=500, detail="Failed to purge tasks")


MAX_LOG_LINES = 5000


def _tail_of_file(path: str, lines: int) -> Tuple[List[str], int]:
    """The last `lines` lines of a text file, and how many it has."""
    tail: deque = deque(maxlen=lines)
    total = 0
    with open(path, "r", errors="replace") as f:
        for line in f:
            tail.append(line)
            total += 1
    return list(tail), total


@router.get("/logs")
async def get_system_logs(
    # Bounded: 0 was a slice from the start (the whole file) and a negative
    # number dropped lines from the wrong end.
    lines: int = Query(100, ge=1, le=MAX_LOG_LINES),
    current_user: User = Depends(require_admin),
):
    """Get recent system logs."""
    try:
        import os

        from app.core.config import settings

        log_file = settings.LOG_FILE

        if not os.path.exists(log_file):
            return {"logs": [], "message": "Log file not found"}

        # In a thread, keeping only the tail: the file was read whole, on the
        # event loop, into a list of every line it has.
        recent_logs, total_lines = await asyncio.to_thread(
            _tail_of_file, log_file, lines
        )

        return {
            "logs": [line.strip() for line in recent_logs],
            "total_lines": total_lines,
            "returned_lines": len(recent_logs),
        }

    except Exception as e:
        logger.error(f"Error getting system logs: {e}")
        raise HTTPException(status_code=500, detail="Failed to get system logs")
