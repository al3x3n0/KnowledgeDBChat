"""
Application configuration settings.
"""

import os
from typing import List, Optional

from loguru import logger
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

#: The placeholder a development checkout runs with. Refused when DEBUG is off.
DEFAULT_SECRET_KEY = "your-secret-key-change-in-production"

#: Keys published in this repository: the default above, and the one in
#: env.example and the development compose file. Refused when DEBUG is off.
PLACEHOLDER_SECRET_KEYS = frozenset({DEFAULT_SECRET_KEY, "your-secret-key-here"})


def parse_llm_extra_headers(raw: Optional[str]) -> dict:
    """Parse ``LLM_EXTRA_HEADERS`` (a JSON object string) into a header dict.

    Returns an empty dict when unset, empty, or not a JSON object, so a
    misconfigured value degrades to "no extra headers" rather than raising at
    request time. Values are coerced to strings; a header that is not a
    string there is sent as its ``str()``.
    """
    if not raw:
        return {}
    try:
        import json

        parsed = json.loads(raw)
    except Exception:
        logger.warning(f"LLM_EXTRA_HEADERS is not valid JSON; ignoring: {raw[:120]!r}")
        return {}
    if not isinstance(parsed, dict):
        logger.warning("LLM_EXTRA_HEADERS must be a JSON object; ignoring")
        return {}
    return {str(k): str(v) for k, v in parsed.items()}


class Settings(BaseSettings):
    """Application settings."""

    # Database
    DATABASE_URL: str = "postgresql://user:password@localhost:25432/knowledge_db"
    REDIS_URL: str = "redis://localhost:26379/0"

    # Database pool tuning (async engine). PER PROCESS: every gunicorn worker
    # of every API replica has its own pool, so the connections the API may
    # open are (DB_POOL_SIZE + DB_MAX_OVERFLOW) x processes. At the old 20 + 40
    # the chart's default of 2 replicas x 4 workers could ask Postgres for 480
    # against its default max_connections of 100. See core/db_budget.py, which
    # checks the sum against the server at startup.
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20
    # How many API processes share the database (replicas x workers). Only
    # used to check the connection budget; the deployments set it.
    DB_EXPECTED_API_PROCESSES: int = 1
    DB_POOL_TIMEOUT_SECONDS: int = 10
    DB_POOL_RECYCLE_SECONDS: int = 300
    # Backpressure: limit concurrent DB sessions per API instance
    DB_SESSION_CONCURRENCY_LIMIT: Optional[
        int
    ] = None  # default: pool_size + max_overflow
    DB_SESSION_ACQUIRE_TIMEOUT_SECONDS: int = 2

    # Where request rate limits are counted. Unset means REDIS_URL, so every
    # API process counts against the same numbers. With the limiter's default
    # of in-process memory each of N processes kept its own count -- a
    # "5/minute" login limit was really 5 x N, and reset on every restart.
    # "memory://" restores the per-process behaviour (tests use it).
    RATE_LIMIT_STORAGE_URL: Optional[str] = None

    # Celery task DB pool tuning (fresh engine per task invocation)
    CELERY_DB_USE_NULLPOOL: bool = True
    CELERY_DB_POOL_SIZE: int = 2
    CELERY_DB_MAX_OVERFLOW: int = 5
    CELERY_DB_POOL_TIMEOUT_SECONDS: int = 10

    # LLM Configuration
    # Provider: 'deepseek', 'openai', 'anthropic', 'qwen' (DashScope),
    # 'kimi' (Moonshot AI), 'glm' (Zhipu AI), or 'ollama' (local).
    #
    # Defaults to deepseek because the stack no longer bundles Ollama. The
    # previous default named a service nothing starts, so a stack brought up
    # without a .env pointed at a dead host and failed with a connection
    # refused that said nothing about configuration. Failing on a missing
    # DEEPSEEK_API_KEY at least names what is missing.
    LLM_PROVIDER: str = "deepseek"
    # Internet tool classification is pinned to a deployment endpoint. A
    # user's choice of chat provider must never receive a candidate payload.
    # Empty uses the deployment's native Ollama only when LLM_PROVIDER=ollama.
    EGRESS_CLASSIFIER_BASE_URL: str = ""
    EGRESS_CLASSIFIER_MODEL: str = ""
    EGRESS_CLASSIFIER_API_KEY: Optional[str] = Field(None, repr=False, exclude=True)
    EGRESS_CLASSIFIER_TIMEOUT_SECONDS: float = 20.0
    EGRESS_CONFIDENTIAL_TERMS: str = Field("", repr=False, exclude=True)
    # Only used when LLM_PROVIDER is 'ollama'. Point it at an instance you run
    # yourself; nothing in the compose stacks serves this.
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    # The model for Ollama, and for a bare custom API URL with no model.
    # Every other provider falls back to its own <PROVIDER>_MODEL on both
    # call paths: this used to reach the prompted-text path whatever the
    # provider, so LLM_PROVIDER=openai sent deepseek-v4-pro to OpenAI.
    DEFAULT_MODEL: str = "deepseek-v4-pro"
    # For Ollama, models sized for a Mac: "llama3.2:1b" (~1GB, best for 8GB),
    # "llama3.2:3b" (~2GB), "phi3:mini" (~2GB), "gemma:2b" (~1.5GB); on more
    # memory, "llama2" (~4GB), "mistral:7b" (~4GB), "llama3.2" (~4GB).
    # Which runtime executes the embedding and reranking models.
    #
    # "onnx" (default) runs them under ONNX Runtime, 53 MB, loading each
    # model's own `onnx/model.onnx` from the same Hugging Face repo
    # sentence-transformers would have used. It replaced 578 MB of torch,
    # transformers, scipy and scikit-learn, and it runs the cross-encoder that
    # torch cannot on this platform. Measured agreement with the torch
    # pipeline: per-vector cosine 1.000000, identical top-5 rankings.
    #
    # "sentence-transformers" restores the old path for anyone who wants it:
    # `pip install sentence-transformers` first, it is no longer installed.
    EMBEDDING_BACKEND: str = "onnx"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    # Alternative embedding models: "all-mpnet-base-v2" (better quality), "multilingual-mpnet-base-v2" (multilingual)
    EMBEDDING_MODEL_OPTIONS: List[str] = [
        "all-MiniLM-L6-v2",
        "all-mpnet-base-v2",
        "multilingual-mpnet-base-v2",
    ]
    # External (OpenAI-compatible) embedding API. When EMBEDDING_API_BASE is
    # set, embeddings are produced by POSTing {model, input} to
    # {EMBEDDING_API_BASE}/embeddings instead of running a local ONNX model.
    # The base URL is the path up to (and including) the version segment,
    # e.g. "http://<embedding-service>:10999/api/v1"; the embedder
    # appends "/embeddings" to it. EMBEDDING_MODEL still names the model the
    # API must serve. Leave EMBEDDING_API_BASE empty to keep the local model.
    EMBEDDING_API_BASE: Optional[str] = None
    # API key for the external embedding endpoint (optional). Sent as a
    # Bearer token when set.
    EMBEDDING_API_KEY: Optional[str] = None
    # Seconds a single embedding request may wait for a reply.
    EMBEDDING_API_TIMEOUT_SECONDS: int = 60

    # DeepSeek (external) — optional
    DEEPSEEK_API_BASE: str = "https://api.deepseek.com/v1"
    DEEPSEEK_API_KEY: Optional[str] = None
    # deepseek-chat was retired; the API now accepts deepseek-v4-pro,
    # deepseek-v4-flash and deepseek-v4-flash-vision-exp, and rejects
    # anything else with a 400 naming the three.
    DEEPSEEK_MODEL: str = "deepseek-v4-pro"
    DEEPSEEK_TIMEOUT_SECONDS: int = 120
    # These models reason before answering and charge it to max_tokens, so
    # this has to fit the thinking as well as the answer. At 2000 an agent
    # decision came back empty once the prompt grew. At 8000 the same thing
    # happened again on a research job: six calls in one run came back with
    # finish_reason='length' and completion_tokens exactly 8000, having spent
    # the whole budget reasoning and emitted no answer at all -- the thinking
    # phase, the decision, and the memory ranker each failed that way, so the
    # job could not advance past iteration zero.
    DEEPSEEK_MAX_RESPONSE_TOKENS: int = 16000
    # A floor under whatever a caller asks for. Call sites across this
    # codebase name budgets between 200 and 4096, all written when a model
    # emitted its answer directly. These models reason first and charge it
    # to the same budget, so a number that sizes the answer truncates the
    # thinking and the call returns empty. The caller's number stays the
    # intent; this is the headroom it did not know it needed.
    DEEPSEEK_MIN_COMPLETION_TOKENS: int = 4000

    # Where reproducibility bundles are written. Hardcoded to the container
    # path until a run outside it failed every record_entry with "Read-only
    # file system: '/app'" -- a warning, so the run continued and simply
    # produced no bundle. That is the quietest possible version of the gap
    # this machinery exists to close.
    AGENT_BUNDLE_ROOT: str = "/app/data/agent-bundles"

    # OpenAI (external, official SDK) — optional
    OPENAI_API_BASE: str = "https://api.openai.com/v1"
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_MODEL: str = "gpt-4o"

    # Extra HTTP headers sent with every OpenAI-compatible LLM request
    # (the openai provider, the per-call custom endpoint, and the DeepSeek
    # chat path). A JSON object of header name -> value, e.g.
    # `{"x-portkey-config": "{...}"}` for a Portkey gateway that needs a
    # config header per request. Empty sends no extra headers. The values are
    # merged under the caller's own headers, so an explicit Authorization set
    # by the SDK wins over anything put here.
    LLM_EXTRA_HEADERS: str = ""

    # Anthropic (external, official SDK) — optional
    ANTHROPIC_API_KEY: Optional[str] = None
    ANTHROPIC_MODEL: str = "claude-opus-4-8"
    ANTHROPIC_MAX_TOKENS: int = 16000
    # Add cache_control breakpoints (system + newest message) so stable
    # prompt prefixes are served from Anthropic's prompt cache (~0.1x cost).
    ANTHROPIC_PROMPT_CACHE_ENABLED: bool = True

    # Qwen via DashScope OpenAI-compatible mode (external) — optional
    QWEN_API_BASE: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    QWEN_API_KEY: Optional[str] = None
    QWEN_MODEL: str = "qwen-plus"

    # Kimi / Moonshot AI (external, OpenAI-compatible) — optional
    KIMI_API_BASE: str = "https://api.moonshot.cn/v1"
    KIMI_API_KEY: Optional[str] = None
    KIMI_MODEL: str = "kimi-latest"

    # GLM / Zhipu AI (external, OpenAI-compatible) — optional. The
    # international endpoint is https://api.z.ai/api/paas/v4.
    GLM_API_BASE: str = "https://open.bigmodel.cn/api/paas/v4"
    GLM_API_KEY: Optional[str] = None
    GLM_MODEL: str = "glm-4.6"

    # LLM call snapshots (replay/debug observability). Opt-in: snapshots
    # store full prompt and response text in the llm_call_snapshots table.
    LLM_CALL_SNAPSHOT_ENABLED: bool = False
    LLM_CALL_SNAPSHOT_MAX_CHARS: int = 20000

    # ChromaDB
    CHROMA_PERSIST_DIRECTORY: str = "./data/chroma_db"
    CHROMA_COLLECTION_NAME: str = "knowledge_base"

    # Vector store provider
    # Supported: "qdrant" (service, the default) and "chroma" (embedded).
    #
    # chromadb is NOT installed by default. It brings 173 MB -- kubernetes,
    # onnxruntime, pulsar-client and the rest -- for a backend this project
    # does not use, so it was dropped from requirements.txt. The code still
    # supports it: `pip install chromadb==0.4.18` and set this to "chroma".
    # Selecting it without installing it raises with the import error rather
    # than failing obscurely later.
    VECTOR_STORE_PROVIDER: str = "qdrant"

    # Qdrant (when VECTOR_STORE_PROVIDER="qdrant")
    QDRANT_URL: str = "http://localhost:26333"
    QDRANT_API_KEY: Optional[str] = None
    QDRANT_COLLECTION_NAME: str = "knowledge_base"

    # Security
    SECRET_KEY: str = DEFAULT_SECRET_KEY
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    # Ed25519 seed is base64/base64url-encoded raw 32-byte private key material.
    # When omitted, a stable development seed is domain-derived from SECRET_KEY.
    AUTONOMOUS_RND_AUDIT_SIGNING_KEY_ID: str = "knowledgeops-ed25519-v1"
    AUTONOMOUS_RND_AUDIT_SIGNING_PRIVATE_KEY: Optional[str] = None
    # Launching an evaluation suite fans out into many unattended agent jobs,
    # so it stays opt-in and hard-capped on total trial jobs per launch.
    AUTONOMOUS_RND_EVAL_LAUNCH_ENABLED: bool = False
    AUTONOMOUS_RND_EVAL_MAX_TRIAL_JOBS: int = 30
    AUTONOMOUS_RND_EVAL_TRIAL_MAX_ITERATIONS: int = 25
    AUTONOMOUS_RND_EVAL_TRIAL_MAX_RUNTIME_MINUTES: int = 30
    # Exact hostnames permitted to resolve to private/loopback addresses through
    # the external-system gateway (for example a Docker-internal CompOps API).
    EXTERNAL_GATEWAY_PRIVATE_HOST_ALLOWLIST: str = ""

    # Application
    DEBUG: bool = True
    # Whether a 500 response carries the exception's own text. Off by default:
    # that text is a SQL statement, a file path or an upstream's reply as
    # often as not, and it was being returned to whoever made the request.
    # With it off the client gets a short reference and the exception is
    # logged under it (core/exceptions.internal_error_detail). The development
    # stack turns it on.
    EXPOSE_ERROR_DETAILS: bool = False
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    WORKERS: int = 1

    # Data Sources
    GITLAB_URL: Optional[str] = None
    GITLAB_TOKEN: Optional[str] = None
    # NOT READ: a Confluence source carries its own URL and credentials in its
    # config row. Kept because env.example sets them, and removing a field a
    # deployed .env still names makes Settings refuse to load.
    CONFLUENCE_URL: Optional[str] = None
    CONFLUENCE_USER: Optional[str] = None
    CONFLUENCE_API_TOKEN: Optional[str] = None

    # Vision
    #
    # OLLAMA ONLY. The image-analysis tool posts Ollama's payload shape to
    # {OLLAMA_BASE_URL}/api/generate, so this names an Ollama model whatever
    # LLM_PROVIDER says, and the tool needs an Ollama instance to reach.
    VISION_MODEL: str = (
        "llava"  # Vision-capable model for image analysis (e.g. llava, llava:13b)
    )

    # Transcription
    WHISPER_MODEL_SIZE: str = "base"  # Options: tiny, base, small, medium, large
    WHISPER_DEVICE: str = "auto"  # Options: cpu, cuda, auto
    TRANSCRIPTION_LANGUAGE: str = "auto"  # Default language for transcription ("auto" enables Whisper language detection)
    TRANSCRIPTION_SPEAKER_DIARIZATION: bool = (
        False  # Enable speaker labels in transcripts
    )
    TRANSCRIPTION_DIARIZATION_MODEL: str = (
        "pyannote/speaker-diarization-3.1"  # Pyannote diarization model
    )
    HUGGINGFACE_TOKEN: Optional[
        str
    ] = None  # HF token required to download some pyannote models
    # Transcription runs on its own worker and its own queue. The audio stack
    # (Whisper, librosa, speechbrain, resemblyzer, and the numba/llvmlite pair
    # under them) is ~250 MB that every API and Celery container used to carry
    # to run a feature one worker performs; it now lives only in
    # Dockerfile.transcription-worker. Nothing consumes this queue unless that
    # worker is running, so transcription jobs wait rather than fail -- the
    # same contract the LaTeX queue has.
    TRANSCRIPTION_CELERY_QUEUE: str = "transcription"
    # Autonomous agent jobs run on their own queue and worker (celery_agents).
    # They may run for hours and spend most of it waiting on a model, while
    # everything else on the default queue finishes in seconds to minutes; on
    # one shared pool of four processes, four agent runs held every slot and
    # uploads, summaries and workflows waited behind them -- including the
    # ingestion an agent's own tool was waiting for. Nothing consumes this
    # queue unless a worker names it with -Q, so every deployment that runs
    # the general worker runs this one too (or lets the general worker take
    # the queue, as the Helm chart does when celeryAgents is disabled).
    AGENT_JOB_CELERY_QUEUE: str = "agents"
    # How many agent jobs one user may have running at once. A running job
    # holds a worker process for hours, so without this one user's campaign or
    # swarm can hold the whole agents queue. Applied when a worker claims a
    # job, never at creation: further jobs stay pending and are tried again
    # every AGENT_JOBS_USER_CAP_RETRY_SECONDS. 0 turns it off. The default is
    # the chart's agents-worker concurrency, so it changes nothing on one
    # replica and starts to matter when there are more.
    AGENT_JOBS_MAX_RUNNING_PER_USER: int = 4
    AGENT_JOBS_USER_CAP_RETRY_SECONDS: int = 60
    TRANSCRIPTION_FILTER_INTRO_JUNK: bool = True
    TRANSCRIPTION_INTRO_MAX_SECONDS: float = 12.0
    TRANSCRIPTION_INTRO_NO_SPEECH_PROB: float = 0.30
    TRANSCRIPTION_SKIP_INITIAL_SECONDS: float = 0.0

    # LDAP (optional)
    LDAP_ENABLED: bool = False
    LDAP_URI: Optional[
        str
    ] = None  # e.g. "ldap://ldap.example.com:389" or "ldaps://ldap.example.com:636"
    LDAP_START_TLS: bool = False
    # The server's certificate is verified unless this is set. (It used to be
    # verified never: ldap3 checks nothing unless told to, and was not told.)
    LDAP_INSECURE_SKIP_TLS_VERIFY: bool = False
    # A CA bundle for a directory whose certificate the system store does not
    # know -- the usual case for an internal CA. Unset means the system store.
    LDAP_CA_CERT_FILE: Optional[str] = None
    # Plain ldap:// without StartTLS sends every password in the clear, so it
    # is refused unless this says otherwise.
    LDAP_ALLOW_PLAINTEXT: bool = False
    LDAP_CONNECT_TIMEOUT_SECONDS: int = 8
    # How long to wait for an answer once connected. There was no limit, so a
    # directory that accepted the connection and stalled held the login.
    LDAP_RECEIVE_TIMEOUT_SECONDS: int = 10

    # Service account used to search for user DN (recommended). If not set, DN template is used.
    LDAP_BIND_DN: Optional[str] = None
    LDAP_BIND_PASSWORD: Optional[str] = None

    # User search
    LDAP_BASE_DN: Optional[str] = None  # e.g. "dc=example,dc=com"
    LDAP_USER_DN_TEMPLATE: Optional[
        str
    ] = None  # e.g. "uid={username},ou=People,dc=example,dc=com"
    LDAP_USER_SEARCH_FILTER: str = (
        "(|(uid={username})(sAMAccountName={username})(userPrincipalName={username}))"
    )
    LDAP_IMPORT_FILTER: str = (
        "(|(objectClass=person)(objectClass=inetOrgPerson)(objectClass=user))"
    )
    LDAP_SEARCH_PAGE_SIZE: int = 200

    # Attribute mapping
    LDAP_USERNAME_ATTRIBUTE: str = "uid"
    LDAP_EMAIL_ATTRIBUTE: str = "mail"
    LDAP_FULL_NAME_ATTRIBUTE: str = "displayName"
    LDAP_GROUPS_ATTRIBUTE: str = "memberOf"
    LDAP_DEFAULT_EMAIL_DOMAIN: Optional[
        str
    ] = None  # if LDAP has no email, we can synthesize `${username}@domain`
    LDAP_USER_ATTRIBUTES: str = (
        "uid,sAMAccountName,userPrincipalName,mail,cn,displayName,memberOf"
    )

    # Role mapping (comma-separated group DNs)
    LDAP_ADMIN_GROUP_DNS: Optional[str] = None
    LDAP_VIEWER_GROUP_DNS: Optional[str] = None
    LDAP_SYNC_ON_LOGIN: bool = True
    LDAP_CREATE_USER_ON_LOGIN: bool = True
    # Groups found by searching for the user as a member, for directories
    # where the user entry carries no memberOf (OpenLDAP without the overlay).
    # Off unless a base is given. For Active Directory's nested groups use
    # "(member:1.2.840.113556.1.4.1941:={user_dn})".
    LDAP_GROUP_SEARCH_BASE: Optional[str] = None
    LDAP_GROUP_SEARCH_FILTER: str = (
        "(|(member={user_dn})(uniqueMember={user_dn})(memberUid={username}))"
    )
    # May an LDAP-managed user sign in with the password stored here when the
    # directory cannot be reached? Off: that password is whatever the account
    # had before it became LDAP-managed, and nobody in the directory can
    # revoke it. It is never tried when the directory answered "no".
    LDAP_LOCAL_FALLBACK_WHEN_UNAVAILABLE: bool = False
    # May a directory login take over a local account that merely has the
    # same username? Off: the accounts are linked only when their emails
    # match (or by an admin's import).
    LDAP_LINK_LOCAL_USERS_BY_USERNAME: bool = False
    # The attribute that names a directory entry for good. A DN changes when
    # someone is moved or renamed, and matching by DN then fell back to the
    # username and the email. "entryUUID" on OpenLDAP and 389, "objectGUID"
    # on Active Directory; empty to match by DN alone.
    # May anyone create a local account from the sign-in page? Unset means
    # yes, unless LDAP is on: a deployment whose people come from a directory
    # should not let a stranger make a second, unchecked kind of account --
    # nor register a directory person's name and email before they first
    # sign in, which the link-by-email rule would then hand them.
    AUTH_SELF_REGISTRATION: Optional[bool] = None
    LDAP_UNIQUE_ID_ATTRIBUTE: str = "entryUUID"
    # Reconcile directory-managed accounts with the directory every this many
    # minutes (0: never; unset: hourly when LDAP is on). Between logins
    # nothing else notices that someone left, was disabled, or lost the admin
    # group, so a deployment that turns LDAP on gets it without asking; the
    # sync's own safeguards keep a broken query from deactivating anyone. The people who should have
    # access are those LDAP_IMPORT_FILTER finds: on Active Directory, exclude
    # disabled accounts there with
    # "(!(userAccountControl:1.2.840.113556.1.4.803:=2))".
    LDAP_SYNC_INTERVAL_MINUTES: Optional[int] = None
    # A sync that would deactivate more than this share of directory-managed
    # accounts deactivates none and says so: a wrong base DN or filter looks
    # exactly like everybody leaving at once.
    LDAP_SYNC_MAX_DEACTIVATE_FRACTION: float = 0.2
    # The most entries a sync reads from the directory.
    LDAP_SYNC_MAX_ENTRIES: int = 50000

    # File Upload Limits
    MAX_FILE_SIZE: int = 500 * 1024 * 1024  # 500MB default (videos can be large)
    MAX_VIDEO_SIZE: int = 2000 * 1024 * 1024  # 2GB for videos specifically

    # Celery
    CELERY_BROKER_URL: str = "redis://localhost:26379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:26379/0"

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "./data/logs/app.log"

    # Chat Configuration
    MAX_CONTEXT_LENGTH: int = 4000
    MAX_RESPONSE_LENGTH: int = 1000
    TEMPERATURE: float = 0.7
    TOP_P: float = 0.9

    # Backpressure (global concurrency caps)
    # LLM_MAX_CONCURRENCY is per process. The global cap is shared by every
    # API and worker process through Redis (services/llm_concurrency.py);
    # 0 turns it off. It is soft: Redis being down, or a wait longer than the
    # acquire timeout, lets the call through rather than failing it.
    LLM_MAX_CONCURRENCY: int = 4
    LLM_GLOBAL_MAX_CONCURRENCY: int = 16
    LLM_GLOBAL_ACQUIRE_TIMEOUT_SECONDS: float = 60.0
    LLM_GLOBAL_SLOT_TTL_SECONDS: float = 900.0

    # Document Processing
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    MAX_SEARCH_RESULTS: int = 5

    # Summarization
    SUMMARIZATION_HEAVY_THRESHOLD_CHARS: int = (
        30000  # Above this, treat as heavy and prefer external provider
    )
    SUMMARIZATION_CHUNK_SIZE_CHARS: int = (
        12000  # Per-chunk size for document summarization
    )
    SUMMARIZATION_CHUNK_OVERLAP_CHARS: int = (
        800  # Overlap between chunks to preserve continuity
    )
    KNOWLEDGE_GRAPH_ENABLED: bool = True
    SUMMARIZATION_ENABLED: bool = True
    AUTO_SUMMARIZE_ON_PROCESS: bool = False

    # Knowledge Graph Extraction
    KG_LLM_EXTRACTION_ENABLED: bool = (
        True  # Use LLM for better entity/relationship extraction
    )
    KG_EXTRACTION_MODEL: Optional[
        str
    ] = None  # Model for KG extraction (None = use default)
    # NOT READ: extraction runs one chunk per call. Changing this does nothing.
    KG_EXTRACTION_BATCH_SIZE: int = 3
    KG_EXTRACTION_MAX_TEXT_LENGTH: int = 3000  # Max chars per extraction call

    # Unsafe code execution (disabled by default)
    # Enables running generated demo scripts for "paper algorithm" projects.
    # WARNING: This executes untrusted code. Only enable in an isolated sandbox environment.
    ENABLE_UNSAFE_CODE_EXECUTION: bool = False
    UNSAFE_CODE_EXEC_TIMEOUT_SECONDS: int = 10
    UNSAFE_CODE_EXEC_MAX_STDOUT_CHARS: int = 20000
    UNSAFE_CODE_EXEC_MAX_STDERR_CHARS: int = 20000
    UNSAFE_CODE_EXEC_MAX_MEMORY_MB: int = 512
    # Execution backend: 'subprocess' (best-effort local) or 'docker' (recommended).
    # Sandbox runs at once on one Docker daemon, counted in Redis across every
    # process that uses it (agent_sandbox_runtime.run_in_sandbox). Each run
    # may use 2 CPUs, and a run timed beside too many others measures the
    # others. 0 turns it off. Soft: after the wait a run proceeds anyway.
    SANDBOX_MAX_CONCURRENT_RUNS: int = 4
    SANDBOX_SLOT_WAIT_SECONDS: float = 900.0
    # The common compiler/skill/Python-tool sandbox can run each step as an
    # independent Kubernetes Job. Direct Docker integrations keep their own
    # backend. Kubernetes requires shared RWX storage and the chart's RBAC.
    SANDBOX_EXECUTION_BACKEND: str = "docker"
    KUBERNETES_SANDBOX_NAMESPACE: str = ""
    KUBERNETES_SANDBOX_PVC: str = ""
    KUBERNETES_SANDBOX_ROOT: str = "/app/data/kubernetes-sandbox"
    KUBERNETES_SANDBOX_PVC_SUBPATH: str = "kubernetes-sandbox"
    KUBERNETES_SANDBOX_OWNER: str = "kdbc"
    KUBERNETES_SANDBOX_SERVICE_ACCOUNT: str = "default"
    KUBERNETES_SANDBOX_PROFILES: str = "{}"
    KUBERNETES_SANDBOX_IMAGE_PROFILES: str = "{}"
    KUBERNETES_SANDBOX_POLL_SECONDS: float = 5.0
    KUBERNETES_SANDBOX_TTL_SECONDS: int = 86400
    KUBERNETES_SANDBOX_MAX_TIMEOUT_SECONDS: int = 21600
    KUBERNETES_SANDBOX_MAX_INPUT_MB: int = 512
    KUBERNETES_SANDBOX_MAX_OUTPUT_MB: int = 1024
    KUBERNETES_SANDBOX_LOG_BYTES: int = 2097152
    KUBERNETES_SANDBOX_DEFER_ENABLED: bool = False
    KUBERNETES_SANDBOX_POLL_BATCH_SIZE: int = 20
    KUBERNETES_SANDBOX_DEFER_TOOLS: str = ""
    # Deterministic sandbox runs (gem5 simulations) replayed from disk when
    # the image, script, limits and every input file are the same
    # (services/sandbox_result_cache.py). Never wall-clock benchmarks. Unset
    # directory: under the temp directory, the shared work volume on the stack.
    SANDBOX_RESULT_CACHE_ENABLED: bool = True
    SANDBOX_RESULT_CACHE_DIR: Optional[str] = None
    SANDBOX_RESULT_CACHE_MAX_MB: int = 2048
    UNSAFE_CODE_EXEC_BACKEND: str = "subprocess"
    # Docker backend settings (only used when UNSAFE_CODE_EXEC_BACKEND='docker')
    UNSAFE_CODE_EXEC_DOCKER_IMAGE: str = "python:3.11-slim"
    UNSAFE_CODE_EXEC_DOCKER_CPUS: float = 1.0
    UNSAFE_CODE_EXEC_DOCKER_PIDS_LIMIT: int = 128
    # A paper's abstract is not a paper. Implementing an algorithm from one is
    # not possible, and a specification produced from one is the model's recall
    # dressed as reading -- which no contract counting `algorithm_spec` can
    # tell from the real thing. Fetching the PDF is what makes the difference
    # checkable.
    #
    # On by default, unlike the code-execution flags, because it is an outbound
    # GET to a URL derived from an arXiv id on a fixed host: no user-supplied
    # URL, nothing executed. The bounds below are the real protection.
    # How much of a paper `extract_algorithm_spec` reads. Sized at 12,000 when
    # an ingested "paper" was its abstract, which made the cap generous; a real
    # paper is several times that, and the window silently kept the first
    # third. Measured: 12,000 of 36,886 characters, so the claims came from the
    # abstract and introduction while the algorithm listings and benchmark
    # tables -- the parts a specification and its worked examples live in --
    # were never read.
    SPEC_EXTRACTION_MAX_CHARS: int = 60000

    ARXIV_FULL_TEXT_ENABLED: bool = True
    ARXIV_FULL_TEXT_MAX_BYTES: int = 25_000_000
    ARXIV_FULL_TEXT_MAX_CHARS: int = 400_000
    ARXIV_FULL_TEXT_TIMEOUT_SECONDS: int = 90

    # A run blocked by a tool that cannot do what it was asked files a coding
    # backlog item (see services/agent_blocked_to_backlog.py). With this on,
    # that item is also picked up immediately by the backlog orchestrator, so
    # a platform gap becomes a proposed patch without a person in the middle.
    #
    # Off by default, and the filing happens either way. What this flag buys is
    # the run *starting*, which spends model budget per blocked job; what it
    # does not buy is anything landing unattended, because auto-filed items
    # carry auto_apply_enabled=False and the runner resolves those to
    # proposal_only.
    AGENT_BLOCKER_AUTO_CODING_ENABLED: bool = False

    CODING_WORKSPACE_SANDBOX_IMAGE: str = "ghcr.io/al3x3n0/kdbc-coding-workspace:latest"
    SCIENTIFIC_VALIDATION_ALLOWED_DOCKER_IMAGES: str = (
        "ghcr.io/al3x3n0/kdbc-compiler-research:latest,"
        "ghcr.io/al3x3n0/kdbc-polyglot-slim:latest,"
        "ghcr.io/al3x3n0/kdbc-coding-workspace:latest,"
        "ghcr.io/al3x3n0/kdbc-microarch-research:latest,"
        "python:3.11-slim"
    )
    SCIENTIFIC_VALIDATION_ALLOWED_CAPABILITIES: str = (
        "repo_reconstruction,perf_counters"
    )
    SCIENTIFIC_VALIDATION_ALLOWED_BENCHMARK_FAMILIES: str = (
        "compiler_regression,codegen_quality,kernel_compile,"
        "perf_counter_regression,cache_branch_analysis,throughput_latency,generic_validation"
    )
    SCIENTIFIC_VALIDATION_ALLOWED_PERF_COLLECTORS: str = (
        "benchmark_output,compile_time,artifact_diff,perf_stat,cache_miss,branch_miss"
    )
    SCIENTIFIC_VALIDATION_MAX_TIMEOUT_SECONDS: int = 1800
    SCIENTIFIC_VALIDATION_MAX_MEMORY_MB: int = 8192
    SCIENTIFIC_VALIDATION_MAX_CPUS: float = 8.0
    SCIENTIFIC_VALIDATION_MAX_PIDS_LIMIT: int = 1024
    SCIENTIFIC_VALIDATION_MAX_BUDGET_PER_RUN: float = 10000.0

    # RAG Knowledge Graph Integration
    RAG_KG_CONTEXT_ENABLED: bool = True  # Inject KG context into chat responses
    RAG_KG_MAX_ENTITIES: int = 10  # Max entities to include in context
    RAG_KG_MAX_RELATIONSHIPS: int = 15  # Max relationships to include

    # RAG Configuration
    RAG_HYBRID_SEARCH_ENABLED: bool = True
    RAG_HYBRID_SEARCH_ALPHA: float = (
        0.7  # Semantic weight (0.0 = keyword only, 1.0 = semantic only)
    )
    RAG_RERANKING_ENABLED: bool = True
    RAG_RERANKING_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RAG_RERANKING_TOP_K: int = 5
    RAG_MAX_CONTEXT_TOKENS: int = 4000
    RAG_MIN_RELEVANCE_SCORE: float = 0.3
    RAG_CHUNKING_STRATEGY: str = "semantic"  # semantic or fixed
    RAG_QUERY_EXPANSION_ENABLED: bool = True
    RAG_MMR_ENABLED: bool = True
    RAG_MMR_LAMBDA: float = 0.5  # Balance between relevance (1.0) and diversity (0.0)
    RAG_DEDUPLICATION_ENABLED: bool = True
    RAG_DEDUPLICATION_THRESHOLD: float = (
        0.95  # Similarity threshold for considering duplicates
    )

    # Kroki (local diagram rendering)
    KROKI_URL: str = "http://localhost:28001"  # Local Kroki Docker container
    KROKI_FALLBACK_URL: str = "https://kroki.io"  # External fallback
    KROKI_USE_FALLBACK: bool = True  # Fall back to external if local fails
    # Whether KROKI_URL points at a Kroki *companion* (one renderer, raw POST
    # to /svg) rather than the full gateway. The gateway bundles every diagram
    # backend at 3.76 GB; the only caller here renders Mermaid, so the stack
    # runs the companion alone. Set False when pointing at a real gateway.
    KROKI_LOCAL_IS_COMPANION: bool = True

    # LaTeX Studio
    # Security note: compiling arbitrary TeX on the server can be dangerous (file reads, resource usage).
    # Keep disabled by default; enable only in trusted environments.
    LATEX_COMPILER_ENABLED: bool = False
    LATEX_COMPILER_ADMIN_ONLY: bool = True
    LATEX_COMPILER_TIMEOUT_SECONDS: int = 20
    LATEX_COMPILER_MAX_SOURCE_CHARS: int = 200000
    LATEX_PROJECT_MAX_FILE_SIZE: int = 25 * 1024 * 1024  # 25MB per asset
    LATEX_COMPILER_RUN_BIBTEX: bool = True
    LATEX_COMPILER_USE_CELERY: bool = False
    LATEX_COMPILER_CELERY_QUEUE: str = "latex"
    LATEX_COMPILER_JOB_QUEUED_STALE_SECONDS: int = 10 * 60
    LATEX_COMPILER_JOB_RUNNING_STALE_SECONDS: int = 5 * 60

    # MinIO Object Storage
    MINIO_ENDPOINT: str = "localhost:29000"
    MINIO_ACCESS_KEY: str = "minioadmin"
    MINIO_SECRET_KEY: str = "minioadmin"
    MINIO_BUCKET_NAME: str = "documents"
    MINIO_USE_SSL: bool = False
    # How long one MinIO request may wait. The SDK's own default is five
    # minutes per attempt with five retries, so a MinIO that accepted the
    # connection and then said nothing held its caller for most of half an
    # hour. Uploads of large files are multipart, so the read limit bounds a
    # part, not a file.
    MINIO_CONNECT_TIMEOUT_SECONDS: float = 5.0
    MINIO_READ_TIMEOUT_SECONDS: float = 60.0
    MINIO_MAX_RETRIES: int = 2
    MINIO_PRESIGNED_URL_EXPIRY: int = 3600  # 1 hour in seconds
    MINIO_PROXY_BASE_URL: Optional[
        str
    ] = None  # Base URL for nginx proxy (e.g., "http://localhost:23000/minio")

    # Secrets vault
    SECRETS_ENCRYPTION_KEY: Optional[
        str
    ] = None  # Optional Fernet key (urlsafe base64, 32 bytes)

    #: Wall-clock measurement runs one at a time per host. A swarm fans its
    #: roles out in parallel and two of them then time each other's CPU
    #: contention: measured, both roles of one swarm started benchmarking in
    #: the same second and each reported 130-142% trial spread on a host they
    #: had themselves saturated. Only timing takes the lock; compiles and
    #: correctness checks stay parallel.
    AGENT_MEASUREMENT_LOCK_ENABLED: bool = True
    #: How long a measurement waits for the one ahead of it before going ahead
    #: unserialised. It never fails the work -- a timing with a caveat beats no
    #: timing -- and the result records `serialized: false` when it happens.
    AGENT_MEASUREMENT_LOCK_WAIT_SECONDS: int = 180

    # Agent governance
    #: When a swarm's merged verdict stops for a person: `never`,
    #: `on_dispute` (roles disagreed, could not resolve, did not all finish,
    #: or cross-checked nothing), or `always`. Per-job override via the job
    #: config key `swarm_review_gate`.
    #:
    #: Default is not `always` on purpose: a gate met on every clean run is one
    #: people learn to approve without reading, which costs attention and
    #: protects nothing.
    AGENT_SWARM_REVIEW_GATE: str = "on_dispute"
    AGENT_REQUIRE_TOOL_APPROVAL: bool = True
    AGENT_DANGEROUS_TOOLS: List[str] = [
        "delete_document",
        "batch_delete_documents",
        "delete_entity",
        "merge_entities",
        "run_custom_tool",
    ]
    # Native tool-calling loop in the agent think phase (opt-in globally;
    # per-job override via job config key `native_tool_loop`). Requires a
    # provider with native tool calling (all providers in llm_providers).
    AGENT_NATIVE_TOOL_LOOP_ENABLED: bool = False
    AGENT_NATIVE_TOOL_LOOP_MAX_TOOL_CALLS: int = 5
    AGENT_NATIVE_TOOL_LOOP_MAX_LLM_CALLS: int = 6
    # DeepSeek's own agent runtime as a job's backbone (job config
    # `backbone: deepseek_harness`; services/agent_harness_backbone.py), in
    # its own virtualenv in the image (WITH_DEEPSEEK_HARNESS, on by default).
    # Its session-log upload and telemetry are always off; the base URL is
    # DeepSeek's Anthropic-style endpoint unless set here.
    AGENT_DEEPSEEK_HARNESS_ENABLED: bool = True
    # What a job that names no backbone runs on: `deepseek_harness`, or
    # `loop` for this platform's own observe/think/act loop. Decided
    # 2026-10-30 on a paired eval (harness 14/15, loop 11/15, at about a
    # third of the model calls). A job whose owner chose another provider,
    # or a worker that cannot run the harness, falls back to the loop and
    # logs why; `config.backbone` on a job chooses either explicitly.
    AGENT_DEFAULT_BACKBONE: str = "deepseek_harness"
    AGENT_DEEPSEEK_HARNESS_PYTHON: str = "/opt/deepseek-harness/bin/python"
    AGENT_DEEPSEEK_HARNESS_MODEL: str = ""
    AGENT_DEEPSEEK_HARNESS_REASONING_EFFORT: str = ""
    AGENT_DEEPSEEK_HARNESS_BASE_URL: str = ""
    # Automatic context compaction: when serialized iteration state exceeds
    # the threshold, older actions are summarized into compressed_history
    # (same contract as the agent-invoked compress_history tool). Per-job
    # override via job config key `auto_compaction`.
    AGENT_AUTO_COMPACTION_ENABLED: bool = True
    AGENT_AUTO_COMPACTION_THRESHOLD_CHARS: int = 60000
    AGENT_AUTO_COMPACTION_KEEP_RECENT_ACTIONS: int = 5
    AGENT_AUTO_COMPACTION_MIN_ITERATIONS_BETWEEN: int = 3
    REPO_SYMBOL_RETRIEVAL_ENABLED: bool = False
    # If enabled, autonomous agent jobs may directly apply code patches to the KB (writes).
    # Strongly recommended to keep disabled and use PatchPR review/merge instead.
    #: Where coding workspaces live. On the shared data volume rather than a
    #: temp directory, because the API and the celery workers are different
    #: containers: a workspace under /tmp exists only in the process that made
    #: it, so nothing can inspect the environment a measurement was taken in
    #: once the job ends. Both mount ./data at /app/data already.
    CODING_WORKSPACE_ROOT: str = "/app/data/workspaces"

    #: How long a workspace's files are kept after the job that made it ends.
    #: The environment a measurement was taken in is part of the evidence, and
    #: a benchmark whose workspace has been deleted is a number nobody can
    #: re-derive -- but a workspace is up to 100 MB, so keeping every one for
    #: ever is not an option either. Expired ones are swept as later jobs
    #: finish. Set to 0 to delete immediately, which is what this did before
    #: workspaces were addressable at all.
    CODING_WORKSPACE_RETENTION_HOURS: int = 72

    #: A ceiling on what retained workspaces may occupy, in megabytes.
    #:
    #: Age alone does not bound disk: "keep everything for three days" costs
    #: however many jobs run in three days, times up to 100 MB each, and that
    #: number is not knowable in advance. A byte budget is the guarantee an
    #: operator actually wants, so when the total exceeds it the OLDEST
    #: retained workspaces are released early -- before their window expires.
    #: 0 disables the ceiling and leaves only the age rule.
    CODING_WORKSPACE_MAX_TOTAL_MB: int = 4096

    AGENT_KB_PATCH_APPLY_ENABLED: bool = False

    # Chat tool loop
    # How many times a chat turn may plan tool calls, each time seeing the
    # results of the calls before. 1 restores the old single-shot behaviour,
    # where every call of a turn was planned before any result existed.
    AGENT_CHAT_MAX_TOOL_ROUNDS: int = 4
    # Ceiling on tool calls in one chat turn, across all rounds.
    AGENT_CHAT_MAX_TOOL_CALLS: int = 12

    # Custom tools
    # Docker-based tools run in whatever daemon DOCKER_HOST names: the compose
    # stack's private `sandbox-docker`, or the host's with the docker-tools overlay.
    # Keep disabled by default for safety.
    CUSTOM_TOOL_DOCKER_ENABLED: bool = False

    # A run may propose a pipeline to follow it (the propose_pipeline tool).
    # The plan is checked and priced like a person's, attached behind an
    # approval, and started by nobody but the person who approves it. These
    # bound what one may propose.
    AGENT_SELF_PLANNED_PIPELINES_ENABLED: bool = True
    AGENT_SELF_PLANNED_PIPELINE_MAX_STAGES: int = 6
    AGENT_SELF_PLANNED_PIPELINE_MAX_SECONDS: int = 14400
    # Automatic attempts a pipeline stage gets after ending short of its
    # contract, before the plan behind it stops (agent_stage_auto_retry). Each
    # spends the stage's budget again; 0 turns it off. A stage's own
    # `auto_retries` overrides it.
    AGENT_STAGE_AUTO_RETRIES: int = 1
    # The most a campaign may approve of a plan its own job proposed, without a
    # person: the ceiling on any campaign's plan_approval. A campaign with no
    # plan_approval stops for a person at every plan.
    CAMPAIGN_PLAN_APPROVAL_MAX_STAGES: int = 4
    CAMPAIGN_PLAN_APPROVAL_MAX_MINUTES: int = 120

    # The image a custom Python tool's code runs in. It needs `python3` and
    # must be one of SCIENTIFIC_VALIDATION_ALLOWED_DOCKER_IMAGES.
    CUSTOM_TOOL_PYTHON_IMAGE: str = "ghcr.io/al3x3n0/kdbc-compiler-research:latest"

    # Hosts on a private network that a webhook tool may call, comma-separated
    # ("jira.lab.internal, build.lab"; a name covers its subdomains). Empty
    # means none: a webhook tool
    # reaches public addresses only, and never loopback or link-local. The
    # hosts of active web sources are allowed as well.
    CUSTOM_TOOL_WEBHOOK_PRIVATE_HOSTS: str = ""

    # Plugins
    # Where bundles shipped with this repository are read from, relative to the
    # backend root unless absolute. A plugin contributes tools that a model is
    # offered by name, so the directory is deployment state, not user state.
    # Installed research programs to leave out, comma-separated by name
    # (app/agent_core/research_programs.py). Empty loads every one installed.
    RESEARCH_PROGRAMS_DISABLED: str = ""
    PLUGIN_BUILTIN_DIR: str = "plugins"
    # Whether a user may author and install their own plugins. Contributed
    # tools run under the same policy engine and approval gates as any other
    # custom tool, so this is on by default -- but it is the switch to reach
    # for if a deployment wants extension to be an operator decision.
    PLUGINS_USER_AUTHORING_ENABLED: bool = True

    # Sandbox skills
    # Whether a user may author sandbox skills. A skill only ever runs inside
    # the confined sandbox, in an image that is already allowed, and only once
    # its control run has passed -- so authoring is on by default. Running one
    # still needs ENABLE_UNSAFE_CODE_EXECUTION.
    SANDBOX_SKILLS_AUTHORING_ENABLED: bool = True
    # Whether an administrator may BUILD an image proposed for a skill. Off by
    # default: a build runs a Dockerfile on the host daemon with the network
    # available, which is a far larger grant than running a confined command.
    SANDBOX_SKILL_IMAGE_BUILD_ENABLED: bool = False
    SANDBOX_SKILL_IMAGE_BUILD_TIMEOUT_SECONDS: int = 1800

    # AI Hub Training Configuration
    TRAINING_ENABLED: bool = True
    TRAINING_MAX_CONCURRENT_JOBS: int = 2
    # NOT READ: a job names its own backend (default "local" in the schema).
    TRAINING_DEFAULT_BACKEND: str = "local"  # local, modal, runpod
    TRAINING_LOCAL_DEVICE: str = "auto"  # cuda, cpu, mps, auto
    # NOT READ: the local trainer does not cap GPU memory.
    TRAINING_LOCAL_MAX_GPU_MEMORY_GB: float = 24.0
    TRAINING_CHECKPOINT_INTERVAL_STEPS: int = 100
    TRAINING_OUTPUT_DIR: str = "./data/training_outputs"
    AI_HUB_EVAL_TEMPLATES_DIR: Optional[
        str
    ] = None  # Optional override for eval template "plugins"
    AI_HUB_EVAL_ENABLED_TEMPLATE_IDS: Optional[
        str
    ] = None  # Comma-separated template IDs allowed for non-admin users
    AI_HUB_DATASET_PRESETS_DIR: Optional[
        str
    ] = None  # Optional override for dataset preset "plugins"
    AI_HUB_DATASET_ENABLED_PRESET_IDS: Optional[
        str
    ] = None  # Comma-separated preset IDs allowed for non-admin users

    # Cloud Training (future - optional)
    # NOT READ: no cloud trainer exists yet.
    MODAL_API_KEY: Optional[str] = None
    RUNPOD_API_KEY: Optional[str] = None

    # Dataset Limits
    DATASET_MAX_SIZE_MB: int = 500
    DATASET_MAX_SAMPLES: int = 100000
    DATASET_MAX_TOKEN_COUNT: int = 50000000  # 50M tokens

    #: Browser origins allowed to call the API cross-origin. The UI is served
    #: same-origin through nginx, so this matters only for a browser pointed
    #: straight at the API port (and for a frontend dev server run outside
    #: Docker). Host ports are configurable -- see KDBC_UI_PORT in the compose
    #: files -- so this list has to be configurable with them rather than
    #: hardcoded, which is what pinned it to :3000 through the port move.
    #: Comma-separated, and a plain str rather than List[str] on purpose:
    #: pydantic-settings JSON-decodes complex types straight from the
    #: environment *before* any validator runs, so a List[str] here could not
    #: be set from an ordinary env var at all -- "a,b" raises SettingsError at
    #: startup instead of parsing. Read it through `cors_allowed_origins`.
    CORS_ALLOWED_ORIGINS: str = (
        "http://localhost:23000,http://127.0.0.1:23000,"
        "http://localhost:3000,http://127.0.0.1:3000"
    )

    @property
    def cors_allowed_origins(self) -> List[str]:
        return [o.strip() for o in self.CORS_ALLOWED_ORIGINS.split(",") if o.strip()]

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def validate_database_url(cls, v):
        if not v or v == "":
            raise ValueError("DATABASE_URL must be set")
        return v

    @model_validator(mode="after")
    def validate_secret_key(self):
        """Refuse a signing key that anyone could know.

        SECRET_KEY signs every access token and derives the key for the
        encrypted secrets store. It only ever produced a warning, and only for
        the placeholder: docker-compose.prod.yml passes ``SECRET_KEY=${SECRET_KEY}``,
        so an unset variable arrived as an *empty* key without a word -- and a
        token signed with a known key is an admin login for whoever signs it.
        """
        key = (self.SECRET_KEY or "").strip()
        if not key:
            raise ValueError(
                "SECRET_KEY is empty. Set it to a long random value "
                '(python -c "import secrets; print(secrets.token_urlsafe(48))").'
            )
        if key in PLACEHOLDER_SECRET_KEYS:
            if not self.DEBUG:
                raise ValueError(
                    "SECRET_KEY is still a placeholder published in the source "
                    "tree and DEBUG is off. Set SECRET_KEY to a long random value; anyone "
                    "can sign an access token with the placeholder."
                )
            logger.warning("Using default SECRET_KEY. Change this in production!")
        elif not self.DEBUG and len(key) < 32:
            logger.warning(
                f"SECRET_KEY is only {len(key)} characters; use at least 32 "
                "random characters for HS256."
            )
        return self

    model_config = SettingsConfigDict(env_file=".env", case_sensitive=True)

    # Validators
    @field_validator("OLLAMA_BASE_URL", mode="before")
    @classmethod
    def default_ollama_base_url_for_docker(cls, v):
        # Prefer explicit env var (including docker-compose `environment:` entries).
        env_val = os.getenv("OLLAMA_BASE_URL")
        if env_val:
            return env_val

        # If value is localhost but we're running inside Docker, localhost points at the container.
        # Default to the docker-compose service name `ollama`.
        try:
            in_docker = os.path.exists("/.dockerenv") or os.path.exists(
                "/run/.containerenv"
            )
        except Exception:
            in_docker = False

        if (
            in_docker
            and isinstance(v, str)
            and ("localhost:11434" in v or "127.0.0.1:11434" in v)
        ):
            return "http://ollama:11434"

        return v

    @field_validator("CELERY_BROKER_URL", mode="before")
    @classmethod
    def default_celery_broker_from_redis(cls, v):
        # If not explicitly set, default to REDIS_URL to avoid localhost in containers
        env_val = os.getenv("CELERY_BROKER_URL")
        if env_val:
            return env_val
        return os.getenv("REDIS_URL", v or "redis://localhost:26379/0")

    @field_validator("CELERY_RESULT_BACKEND", mode="before")
    @classmethod
    def default_celery_backend_from_redis(cls, v):
        env_val = os.getenv("CELERY_RESULT_BACKEND")
        if env_val:
            return env_val
        return os.getenv("REDIS_URL", v or "redis://localhost:26379/0")


# Global settings instance
settings = Settings()

# Configure logging
logger.remove()  # Remove default handler
logger.add(
    settings.LOG_FILE,
    level=settings.LOG_LEVEL,
    rotation="10 MB",
    retention="30 days",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}",
)
logger.add(
    lambda msg: print(msg, end=""),
    level=settings.LOG_LEVEL,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | {message}",
)
