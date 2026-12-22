"""
Pytest configuration and fixtures for backend tests.
"""

import asyncio
import importlib.machinery
import importlib.util
import os
import sys
import tempfile
import types
from pathlib import Path
from typing import AsyncGenerator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import NullPool, StaticPool

# Importing the app configures loguru with settings.LOG_FILE, so this has to be
# set before that import happens. Without it every test run appends to
# backend/data/logs/app.log with 10MB rotation and 30-day retention: hundreds of
# megabytes of test noise, and concurrent runs racing each other on rotation
# (which produces failures that look like real ones and are not).
os.environ.setdefault(
    "LOG_FILE", str(Path(tempfile.gettempdir()) / "kdbchat-tests" / "test.log")
)

# Tests read the exception text out of 500 responses. A deployment hides it
# (EXPOSE_ERROR_DETAILS defaults to off); tests/test_error_details_are_hidden.py
# covers that mode.
os.environ.setdefault("EXPOSE_ERROR_DETAILS", "true")
# Object storage: an address that refuses at once. Settings read backend/.env
# from the working directory, so on a developer's machine the suite talked to
# the dev stack's MinIO -- and when that was half-alive (a hung Docker Desktop:
# the port accepts, nothing answers) a test that uploads waited on it for ever.
# CI has no MinIO and gets "connection refused"; this makes every machine CI.
# Tests that need storage install a fake.
os.environ.setdefault("MINIO_ENDPOINT", "127.0.0.1:1")
os.environ.setdefault("MINIO_MAX_RETRIES", "0")
os.environ.setdefault("MINIO_CONNECT_TIMEOUT_SECONDS", "2")
os.environ.setdefault("MINIO_READ_TIMEOUT_SECONDS", "5")

# Celery's broker, before app.core.celery reads settings to build the app.
#
# The suite needs no Redis -- it runs on in-memory SQLite and stubs the heavy
# optional dependencies -- but an endpoint that queues a job calls .delay(),
# and kombu then opens a real socket. On a developer's machine the dev stack's
# Redis is listening, so this passed; in CI, where no service is started,
# six tests failed with "Connection refused" against whatever port
# CELERY_BROKER_URL happened to name. The port in that message was a red
# herring: the tests need a broker, not a particular one.
#
# kombu's in-memory transport makes .delay() succeed and enqueue nowhere, which
# is what a test asserting "the endpoint queued the job" actually wants. Tests
# that need to SEE the dispatch still monkeypatch .delay themselves, and that
# keeps working.
os.environ.setdefault("CELERY_BROKER_URL", "memory://")
# Tests drive the platform's own loop with scripted models. The harness
# default would, inside an image that has it and a DeepSeek key, start the
# real runtime against the real API.
os.environ.setdefault("AGENT_DEFAULT_BACKBONE", "loop")
# Rate limits are counted in Redis in a deployment; tests have none.
os.environ.setdefault("RATE_LIMIT_STORAGE_URL", "memory://")
# No Redis in tests: the shared model-call cap would probe it on each call.
os.environ.setdefault("LLM_GLOBAL_MAX_CONCURRENCY", "0")
os.environ.setdefault("SANDBOX_MAX_CONCURRENT_RUNS", "0")
os.environ.setdefault("CELERY_RESULT_BACKEND", "cache+memory://")

from app.core.database import Base, get_db  # noqa: E402
from app.models.user import User  # noqa: E402
from app.services.auth_service import AuthService  # noqa: E402
from tests.ldap_fixtures import directory, ldap  # noqa: E402, F401

# Stubbed only where the library is absent. It used to be stubbed whenever
# nothing had imported it yet -- that is, always -- so no test ever built a
# real presentation, installed or not.
try:
    import pptx as _real_pptx  # noqa: F401
except ImportError:
    _real_pptx = None

if _real_pptx is None and "pptx" not in sys.modules:
    pptx_stub = types.ModuleType("pptx")
    pptx_stub.Presentation = object
    sys.modules["pptx"] = pptx_stub
    pptx_enum_stub = types.ModuleType("pptx.enum")
    pptx_shapes_stub = types.ModuleType("pptx.enum.shapes")
    pptx_shapes_stub.PP_PLACEHOLDER = object()
    pptx_shapes_stub.MSO_SHAPE = object()
    pptx_text_stub = types.ModuleType("pptx.enum.text")
    pptx_text_stub.PP_ALIGN = object()
    pptx_text_stub.MSO_ANCHOR = object()

    def _pptx_dimension(*args, **kwargs):
        return 0

    pptx_util_stub = types.ModuleType("pptx.util")
    pptx_util_stub.Inches = _pptx_dimension
    pptx_util_stub.Pt = _pptx_dimension
    pptx_util_stub.Emu = _pptx_dimension
    pptx_dml_stub = types.ModuleType("pptx.dml")
    pptx_dml_color_stub = types.ModuleType("pptx.dml.color")

    class _RGBColor:
        def __init__(self, *args, **kwargs):
            pass

    pptx_dml_color_stub.RGBColor = _RGBColor
    sys.modules["pptx.enum"] = pptx_enum_stub
    sys.modules["pptx.enum.shapes"] = pptx_shapes_stub
    sys.modules["pptx.enum.text"] = pptx_text_stub
    sys.modules["pptx.util"] = pptx_util_stub
    sys.modules["pptx.dml"] = pptx_dml_stub
    sys.modules["pptx.dml.color"] = pptx_dml_color_stub

if "sentence_transformers" not in sys.modules:
    sentence_transformers_stub = types.ModuleType("sentence_transformers")

    class _DummySentenceTransformer:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def encode(self, texts, *args, **kwargs):
            if isinstance(texts, list):
                return [[0.0] * 4 for _ in texts]
            return [0.0] * 4

    sentence_transformers_stub.SentenceTransformer = _DummySentenceTransformer
    sys.modules["sentence_transformers"] = sentence_transformers_stub


def _real_module_available(name: str) -> bool:
    """True if the real (non-stubbed) package is importable."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


if "bs4" not in sys.modules and not _real_module_available("bs4"):
    bs4_stub = types.ModuleType("bs4")
    bs4_stub.__spec__ = importlib.machinery.ModuleSpec("bs4", loader=None)

    class _DummyBeautifulSoup:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def find_all(self, *args, **kwargs):
            return []

        def __str__(self):
            return ""

    class _DummyNavigableString(str):
        pass

    bs4_stub.BeautifulSoup = _DummyBeautifulSoup
    bs4_stub.NavigableString = _DummyNavigableString
    sys.modules["bs4"] = bs4_stub

if "croniter" not in sys.modules and not _real_module_available("croniter"):
    croniter_stub = types.ModuleType("croniter")

    class _DummyCronIter:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def get_next(self, *args, **kwargs):
            return 0

    croniter_stub.croniter = _DummyCronIter
    sys.modules["croniter"] = croniter_stub

if "mammoth" not in sys.modules:
    mammoth_stub = types.ModuleType("mammoth")

    class _DummyMammothResult:
        def __init__(self, value: str = "", messages=None):
            self.value = value
            self.messages = messages or []

    def _convert_to_html(*args, **kwargs):
        return _DummyMammothResult()

    mammoth_stub.convert_to_html = _convert_to_html
    sys.modules["mammoth"] = mammoth_stub

if "jsonpath_ng" not in sys.modules:
    jsonpath_ng_stub = types.ModuleType("jsonpath_ng")

    class _DummyJsonPathMatch:
        def __init__(self, value=None):
            self.value = value

    class _DummyJsonPath:
        def __init__(self, expression: str):
            self.expression = expression

        def find(self, data):
            return [_DummyJsonPathMatch(data)]

    def _parse_jsonpath(expression: str):
        return _DummyJsonPath(expression)

    jsonpath_ng_stub.parse = _parse_jsonpath
    sys.modules["jsonpath_ng"] = jsonpath_ng_stub


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(_element, _compiler, **_kwargs):
    return "JSON"


@compiles(UUID, "sqlite")
def _compile_uuid_sqlite(_element, _compiler, **_kwargs):
    return "CHAR(36)"


# In-memory SQLite by default. TEST_DATABASE_URL points a run at Postgres,
# which production uses and SQLite only resembles: three bugs passed here and
# failed there -- TIMESTAMP WITH TIME ZONE coming back aware against a naive
# utcnow(), `.overlap()` on a plain JSON column, and JSON mutated in place.
# CI runs a slice of the suite this way (the `backend-postgres` job).
TEST_DATABASE_URL = (
    os.environ.get("TEST_DATABASE_URL") or "sqlite+aiosqlite:///:memory:"
)
TEST_ON_POSTGRES = TEST_DATABASE_URL.startswith("postgresql")

# Create test engine
if TEST_ON_POSTGRES:
    # A connection per use: tests run on more than one event loop, and a pooled
    # asyncpg connection belongs to the loop that opened it.
    test_engine = create_async_engine(TEST_DATABASE_URL, poolclass=NullPool)
else:
    test_engine = create_async_engine(
        TEST_DATABASE_URL,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

# Create test session factory
TestSessionLocal = async_sessionmaker(
    test_engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(autouse=True)
def _restore_current_event_loop(event_loop):
    """Keep Python 3.11 sync tests attached to pytest-asyncio's session loop."""
    asyncio.set_event_loop(event_loop)
    yield
    if not event_loop.is_closed():
        asyncio.set_event_loop(event_loop)


@pytest.fixture(autouse=True)
def _no_live_llm_calls(monkeypatch: pytest.MonkeyPatch):
    """Keep the suite off real providers, whatever the developer has configured.

    Tests stub the LLM by patching one entry point, usually generate_response.
    `llm_structured.ask_for_json` tries generate_structured first and only falls
    back to the prompted path when it fails, so on a machine with a provider key
    the unpatched call succeeds against the live API: the stub is bypassed, the
    test spends real credits and its result changes run to run. CI has no keys,
    so this only ever bit developers who had one.

    Clearing the credentials makes every machine behave like CI. A test that
    wants a model must stub it.
    """
    from app.core.config import settings

    for name in (
        "DEEPSEEK_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "QWEN_API_KEY",
        "KIMI_API_KEY",
        "GLM_API_KEY",
        "EGRESS_CLASSIFIER_API_KEY",
    ):
        if hasattr(settings, name):
            monkeypatch.setattr(settings, name, None, raising=False)
    # Ollama needs no key, so point it at an address nothing answers on.
    monkeypatch.setattr(
        settings, "OLLAMA_BASE_URL", "http://127.0.0.1:1", raising=False
    )
    monkeypatch.setattr(settings, "EGRESS_CLASSIFIER_BASE_URL", "")
    monkeypatch.setattr(settings, "EGRESS_CLASSIFIER_MODEL", "")
    monkeypatch.setattr(settings, "EGRESS_CLASSIFIER_TIMEOUT_SECONDS", 20.0)
    monkeypatch.setattr(settings, "EGRESS_CONFIDENTIAL_TERMS", "")
    yield


@pytest.fixture
def public_egress(monkeypatch):
    """Script the corporate model for tests with a simulated internet."""
    from unittest.mock import AsyncMock

    from app.services import confidential_data

    model = AsyncMock(return_value='{"classification":"public"}')
    monkeypatch.setattr(confidential_data, "_model_reply", model)
    return model


@pytest.fixture(autouse=True)
def _no_leftover_singleton_patches():
    """Lift methods earlier tests left on the shared service singletons.

    `monkeypatch.setattr(instance, "method", fake)` is undone by setting the
    original *bound method* back on the instance, so after the test the
    instance carries an attribute it did not have. That attribute shadows any
    later class-level patch: twice, a new test's fake storage or vector store
    was bypassed in the full run (and the real MinIO client or embedding
    model was called) while the file passed on its own. The leftover is the
    original method, so removing it changes nothing but the shadowing.
    """
    from app.services.storage_service import storage_service
    from app.services.vector_store import vector_store_service

    for singleton in (storage_service, vector_store_service):
        cls = type(singleton)
        for name, value in list(vars(singleton).items()):
            original = getattr(cls, name, None)
            if (
                callable(original)
                and getattr(value, "__self__", None) is singleton
                and getattr(value, "__func__", None) is original
            ):
                delattr(singleton, name)
    yield


@pytest.fixture(scope="function")
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    """Create a test database session."""
    if TEST_ON_POSTGRES:
        async for session in _postgres_session():
            yield session
        return

    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with TestSessionLocal() as session:
        yield session

    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


_postgres_schema_ready = False


async def _postgres_session() -> AsyncGenerator[AsyncSession, None]:
    """The schema once per run, emptied between tests.

    Creating and dropping ~150 tables per test cost about ten seconds each; a
    TRUNCATE of every table is what isolation actually needs. The first use
    resets the schema, so a run never inherits a previous one's leftovers.
    """
    global _postgres_schema_ready
    if not _postgres_schema_ready:
        async with test_engine.begin() as conn:
            await conn.exec_driver_sql("DROP SCHEMA public CASCADE")
            await conn.exec_driver_sql("CREATE SCHEMA public")
            await conn.run_sync(Base.metadata.create_all)
        _postgres_schema_ready = True

    async with TestSessionLocal() as session:
        yield session

    async with test_engine.begin() as conn:
        await conn.exec_driver_sql(_EMPTY_WHAT_WAS_WRITTEN)


# One round trip: empty only the tables that hold rows. Most tests touch a
# handful of ~150 tables. TRUNCATE ... CASCADE was no cheaper than truncating
# everything, because `users` always has a row and nearly every table
# references it; DELETE with foreign-key triggers suspended for the
# transaction touches exactly what was written. (Needs a superuser, which the
# CI service and a local compose Postgres both run as.)
_EMPTY_WHAT_WAS_WRITTEN = """
DO $$
DECLARE
    t text;
    has_rows boolean;
BEGIN
    SET LOCAL session_replication_role = replica;
    FOR t IN SELECT tablename FROM pg_tables WHERE schemaname = 'public' LOOP
        EXECUTE format('SELECT EXISTS (SELECT 1 FROM public.%I)', t) INTO has_rows;
        IF has_rows THEN
            EXECUTE format('DELETE FROM public.%I', t);
        END IF;
    END LOOP;
END $$;
"""


@pytest.fixture(scope="function")
def client(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> TestClient:
    """Create a test client without contacting production infrastructure."""
    if TEST_ON_POSTGRES:
        # TestClient runs the app on its own event loop, and the session it is
        # handed was opened on pytest's. aiosqlite does not mind; an asyncpg
        # connection belongs to one loop and fails at close.
        pytest.skip("the HTTP client cannot share a Postgres session across loops")
    from app.services.storage_service import storage_service
    from app.services.vector_store import vector_store_service
    from app.utils.redis_subscriber import redis_subscriber
    from main import app

    async def _noop(*args, **kwargs):
        return None

    # On the classes, not the singleton instances: undoing an instance-level
    # monkeypatch leaves the original bound method behind as an instance
    # attribute, which then shadows every later class-level patch -- a test's
    # fake storage or vector store was silently bypassed for the rest of the
    # run (see _no_leftover_singleton_patches).
    monkeypatch.setattr(type(vector_store_service), "initialize", _noop)
    monkeypatch.setattr(type(storage_service), "initialize", _noop)
    monkeypatch.setattr(type(redis_subscriber), "start", _noop)
    monkeypatch.setattr(type(redis_subscriber), "stop", _noop)

    def override_get_db():
        return db_session

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


@pytest.fixture
async def test_user(db_session: AsyncSession) -> User:
    """Create a test user."""
    auth_service = AuthService()

    user = await auth_service.create_user(
        username="testuser",
        email="test@example.com",
        password="testpassword123",
        full_name="Test User",
        db=db_session,
    )

    return user


@pytest.fixture
async def admin_user(db_session: AsyncSession) -> User:
    """Create an admin test user."""
    auth_service = AuthService()

    user = await auth_service.create_user(
        username="admin",
        email="admin@example.com",
        password="adminpassword123",
        full_name="Admin User",
        db=db_session,
    )

    # Set admin role
    user.role = "admin"
    await db_session.commit()
    await db_session.refresh(user)

    return user


@pytest.fixture
def auth_headers(client: TestClient, test_user: User) -> dict:
    """Get authentication headers for test user."""
    token = AuthService().create_access_token(test_user.id)
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def admin_headers(client: TestClient, admin_user: User) -> dict:
    """Get authentication headers for admin user."""
    token = AuthService().create_access_token(admin_user.id)
    return {"Authorization": f"Bearer {token}"}
