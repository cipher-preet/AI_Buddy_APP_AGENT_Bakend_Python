from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    APP_NAME: str = "Buddy Conversation Processing API"
    APP_VERSION: str = "1.0.0"
    APP_ENV: str = "local"
    SERVICE_ROLE: str = "api"
    DEBUG: bool = True

    REDIS_URL: str = "redis://127.0.0.1:6379"
    REMINDER_REDIS_URL: str = ""
    # Cloud Redis for mindmap/document jobs. Falls back to REMINDER_REDIS_URL when empty.
    MINDMAP_REDIS_URL: str = ""
    # Redis Cloud Essentials connection quota is small — share one tight pool.
    # Stream consumers multiplex onto one non-blocking reader per Redis URL.
    MINDMAP_REDIS_MAX_CONNECTIONS: int = Field(default=8, ge=4, le=24)
    # Dedicated Redis Cloud DB for Achieve Goal only (never share conversation Redis).
    GOAL_REDIS_URL: str = ""
    GOAL_REDIS_MAX_CONNECTIONS: int = Field(default=4, ge=2, le=16)
    REDIS_MAX_RETRIES: int | None = None
    REDIS_EVENT_RETENTION: int = Field(default=86400, ge=60)
    MONGODB_URI: str = ""
    MONGODB_URL: str = "mongodb://localhost:27017"
    MONGODB_DATABASE: str = "buddy"

    SARVAM_API_KEY: SecretStr | str = ""
    SARVAM_BASE_URL: str = "https://api.sarvam.ai/v1"
    SARVAM_SPEECH_BASE_URL: str = "https://api.sarvam.ai"
    SARVAM_DEFAULT_MODEL: str = "sarvam-105b"
    SARVAM_FAST_MODEL: str = "sarvam-105b"
    SARVAM_TIMEOUT_SECONDS: float = 60
    SARVAM_MAX_RETRIES: int = 3
    SARVAM_MAX_CONCURRENCY: int = 8
    SARVAM_MAX_TOKENS: int = 4096
    SARVAM_STT_MAX_DURATION_MS: int = Field(default=30000, ge=1000, le=600000)

    STT_PROVIDER_ORDER: str = "deepgram,sarvam"
    STT_ALLOW_SARVAM_FALLBACK: bool = True
    STT_TIMEOUT_SECONDS: float = 60
    STT_MAX_RETRIES: int = 2

    DEEPGRAM_API_KEY: SecretStr | str = ""
    DEEPGRAM_MODEL: str = "nova-3"
    DEEPGRAM_LANGUAGE: str = "multi"
    DEEPGRAM_SMART_FORMAT: bool = True
    DEEPGRAM_DETECT_LANGUAGE: bool = False
    DEEPGRAM_TTS_MODEL: str = "aura-asteria-en"
    DEEPGRAM_TTS_TIMEOUT_SECONDS: float = 12
    SARVAM_TTS_MODEL: str = "bulbul:v2"
    SARVAM_TTS_SPEAKER: str = "meera"

    OPENAI_API_KEY: SecretStr | str = ""
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"

    # OpenRouter (OpenAI-compatible). Kept for optional shared routes.
    OPENROUTER_API_KEY: SecretStr | str = ""
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    OPENROUTER_DEFAULT_MODEL: str = "nvidia/nemotron-3-ultra-550b-a55b:free"
    OPENROUTER_SITE_URL: str = ""
    OPENROUTER_SITE_NAME: str = "KukuNotes"
    OPENROUTER_MAX_RPM: int = 20
    OPENROUTER_MAX_RPD: int = 200

    # NVIDIA NIM cloud (OpenAI-compatible). Docs: https://docs.api.nvidia.com/
    # Nemotron 3 Super (nvidia/nemotron-3-super-120b-a12b) was retired on 2026-10-20
    # and chat completions return HTTP 404. Replacement:
    # https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b
    NVIDIA_API_KEY: SecretStr | str = ""
    NVIDIA_BASE_URL: str = "https://integrate.api.nvidia.com/v1"
    NVIDIA_DEFAULT_MODEL: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    NVIDIA_MAX_RPM: int = 20
    NVIDIA_MAX_RPD: int = 200

    GEMINI_API_KEY: SecretStr | str = ""
    GEMINI_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    GEMINI_FREE_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_MAX_RPM: int = 12
    GEMINI_MAX_RPD: int = 900

    # Groq Cloud (https://api.groq.com). This is not xAI Grok.
    GROQ_API_KEY: SecretStr | str = ""
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
    GROQ_FREE_MODEL: str = "openai/gpt-oss-20b"
    GROQ_MAX_RPM: int = 24
    GROQ_MAX_RPD: int = 900
    GROQ_MAX_TPM: int = 7000
    GROQ_MAX_TPD: int = 180000

    MISTRAL_API_KEY: SecretStr | str = ""
    MISTRAL_BASE_URL: str = "https://api.mistral.ai/v1"
    MISTRAL_CHEAP_MODEL: str = "ministral-3b-2512"

    # Krutrim Cloud OpenAI-compatible inference (https://cloud.olakrutrim.com/v1).
    KRUTRIM_API_KEY: SecretStr | str = ""
    KRUTRIM_BASE_URL: str = "https://cloud.olakrutrim.com/v1"

    # Buddy desktop/web chat answer + planner models (no OpenAI/ChatGPT).
    CHAT_KRUTRIM_MODEL: str = "gemma-4-31b-it"
    CHAT_MISTRAL_MODEL: str = "ministral-14b-latest"

    # Node Buddy API used by chat write tools (create task/note/space/reminder/event).
    NODE_API_BASE_URL: str = "http://127.0.0.1:5000"
    # Same secret Node uses for custom HMAC bearer tokens (AUTH_TOKEN_SECRET, else SESSION_SECRET).
    AUTH_TOKEN_SECRET: SecretStr | str = ""
    SESSION_SECRET: SecretStr | str = ""

    # Default Krutrim model for callers that do not pick one (chat, planner, reminders).
    KRUTRIM_DEFAULT_MODEL: str = "gemma-4-31b-it"
    # Task/note extraction (window extraction, meeting extractor, task eligibility).
    CONVERSATION_SEMANTIC_PROVIDER: str = "mistral"
    CONVERSATION_SEMANTIC_MODEL: str = "zai-glm-5-3-flash"
    CONVERSATION_SEMANTIC_FALLBACK_PROVIDER: str = "krutrim"
    CONVERSATION_SEMANTIC_FALLBACK_MODEL: str = "gemma-4-31b-it"
    # Buddy chat "create/update task or note" argument extraction; empty = chat route.
    CHAT_WRITE_PROVIDER: str = "mistral"
    CHAT_WRITE_MODEL: str = "zai-glm-5-3-flash"
    CHAT_WRITE_FALLBACK_PROVIDER: str = "krutrim"
    CHAT_WRITE_FALLBACK_MODEL: str = "gemma-4-31b-it"
    CHAT_WRITE_REASONING_EFFORT: str = "low"
    # Voice reminder turns need a fast, non-reasoning model (256-token budget).
    REMINDER_EXTRACTION_MODEL: str = "gemma-4-31b-it"
    CONVERSATION_SYNTHESIS_PROVIDER: str = "mistral"
    CONVERSATION_SYNTHESIS_MODEL: str = "zai-glm-5-3-flash"
    CONVERSATION_SYNTHESIS_FALLBACK_PROVIDER: str = "krutrim"
    CONVERSATION_SYNTHESIS_FALLBACK_MODEL: str = "gemma-4-31b-it"
    # Verify and repair meeting artifacts on Mistral before trying Krutrim.
    CONVERSATION_VALIDATION_PROVIDER: str = "mistral"
    CONVERSATION_VALIDATION_MODEL: str = "ministral-14b-latest"
    CONVERSATION_VALIDATION_FALLBACK_PROVIDER: str = "krutrim"
    CONVERSATION_VALIDATION_FALLBACK_MODEL: str = "gemma-4-31b-it"

    QDRANT_API_KEY: SecretStr | str = ""
    QDRANT_URL: str = "http://localhost:6333"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    VECTOR_SIZE: int = Field(default=1536, gt=0)
    QDRANT_COLLECTION: str = "speech_chunks"
    MEETING_CHAT_QDRANT_COLLECTION: str = "meeting_transcript_chunks"
    MEETING_CHAT_CHUNK_CHARS: int = Field(default=900, ge=200, le=4000)
    MEETING_CHAT_FULL_CONTEXT_CHARS: int = Field(default=24000, ge=0, le=200000)
    MEETING_CHAT_TOP_K: int = Field(default=10, ge=1, le=50)

    REDIS_AUDIO_STREAM: str = "buddy:audio:ingestion"
    REDIS_STT_STREAM: str = "buddy:stt:jobs"
    REDIS_TRANSCRIPT_READY_STREAM: str = "buddy:transcript:ready"
    REDIS_WINDOW_EXTRACTION_STREAM: str = "buddy:conversation:window-extraction"
    REDIS_FINALIZATION_STREAM: str = "buddy:conversation:finalization"
    REDIS_PROCESSING_STREAM: str = "buddy:conversation:processing"
    REDIS_RETRY_STREAM: str = "buddy:conversation:retry"
    REDIS_DEAD_LETTER_STREAM: str = "buddy:dead-letter"
    REDIS_DAILY_BRIEFING_STREAM: str = "buddy:daily-briefing:jobs"
    REDIS_MEETING_VIDEO_STREAM: str = "buddy:stt:jobs"
    REDIS_MEETING_MERGE_STREAM: str = "buddy:meeting:video-merge"
    REDIS_MINDMAP_STREAM: str = "buddy:mindmap:jobs"
    REDIS_DOCUMENT_STREAM: str = "buddy:document:jobs"
    # Listening and meeting activity mail. The Node API drains this stream.
    REDIS_EMAIL_STREAM: str = "buddy:email:delivery"
    # Speech transcription and the completed-speech vector stage. No MAXLEN:
    # trimming can delete a pending entry that has not been acknowledged.
    REDIS_SPEECH_STREAM: str = "buddy:speech:jobs"
    REDIS_SPEECH_GROUP: str = "speech-workers"
    REDIS_VECTOR_STREAM: str = "buddy:vector:jobs"
    REDIS_VECTOR_GROUP: str = "vector-workers"
    # list = legacy LPUSH/BRPOP. stream = Phase 2A consumer. Default stays list
    # so a deploy does not change production until the cutover flag is set.
    SPEECH_VECTOR_QUEUE_TRANSPORT: str = "list"
    # Older deploys set these caps. They are not applied. Redis 7 MAXLEN deletes
    # entries that are still pending or not yet delivered.
    REDIS_MINDMAP_STREAM_MAXLEN: int = Field(default=200, ge=20, le=100000)
    REDIS_DOCUMENT_STREAM_MAXLEN: int = Field(default=200, ge=20, le=100000)
    # Kept so older environment files still load. Dead-letter writes are not trimmed.
    REDIS_CLOUD_DEAD_LETTER_MAXLEN: int = Field(default=50, ge=10, le=1000)

    REDIS_AUDIO_GROUP: str = "audio-workers"
    REDIS_STT_GROUP: str = "stt-workers"
    REDIS_TRANSCRIPT_GROUP: str = "transcript-workers"
    REDIS_WINDOW_EXTRACTION_GROUP: str = "window-extraction-workers"
    REDIS_FINALIZATION_GROUP: str = "finalization-workers"
    REDIS_PROCESSING_GROUP: str = "conversation-processing-workers"
    REDIS_DAILY_BRIEFING_GROUP: str = "daily-briefing-workers"
    REDIS_MEETING_VIDEO_GROUP: str = "meeting-video-workers"
    REDIS_MEETING_MERGE_GROUP: str = "meeting-merge-workers"
    REDIS_MINDMAP_GROUP: str = "mindmap-workers"
    REDIS_DOCUMENT_GROUP: str = "document-workers"
    REDIS_GOAL_INTERACTIVE_STREAM: str = "buddy:goals:interactive"
    REDIS_GOAL_JOBS_STREAM: str = "buddy:goals:jobs"
    REDIS_GOAL_INTERACTIVE_GROUP: str = "goal-interactive-workers"
    REDIS_GOAL_JOBS_GROUP: str = "goal-workers"
    # Not applied. See the mindmap maxlen comment.
    REDIS_GOAL_STREAM_MAXLEN: int = Field(default=200, ge=20, le=100000)
    GOAL_CLARIFY_MAX_CONCURRENCY: int = Field(default=3, ge=1, le=8)
    GOAL_JOB_MAX_CONCURRENCY: int = Field(default=1, ge=1, le=4)
    GOAL_MAX_CLARIFY_TURNS: int = Field(default=8, ge=1, le=12)
    GOAL_CLARIFY_MAX_TOKENS: int = Field(default=1100, ge=200, le=4000)
    # Achieve Goal step evaluation and rewriting. gpt-oss-120b writes the checklist.
    GOAL_STEP_PROVIDER: str = "krutrim"
    GOAL_STEP_MODEL: str = "gpt-oss-120b"
    GOAL_STEP_FALLBACK_PROVIDER: str = "krutrim"
    GOAL_STEP_FALLBACK_MODEL: str = "gemma-4-31b-it"

    PARALLEL_API_KEY: SecretStr | str = ""
    PARALLEL_BASE_URL: str = "https://api.parallel.ai"
    PARALLEL_SEARCH_MODE: str = "fast"
    PARALLEL_SEARCH_TIMEOUT_SECONDS: float = Field(default=20, ge=3, le=120)
    PARALLEL_EXTRACT_TIMEOUT_SECONDS: float = Field(default=30, ge=5, le=120)
    PARALLEL_MAX_RETRIES: int = Field(default=2, ge=0, le=6)
    PARALLEL_MAX_CONCURRENCY: int = Field(default=2, ge=1, le=8)
    PARALLEL_MAX_RESULTS: int = Field(default=8, ge=1, le=20)
    PARALLEL_MAX_CHARS_TOTAL: int = Field(default=12000, ge=1000, le=80000)
    PARALLEL_EXTRACT_ENABLED: bool = False
    GOAL_SEARCH_CACHE_TTL_SECONDS: int = Field(default=86400, ge=60, le=604800)
    GOAL_SEARCH_BUDGET_PER_GOAL: int = Field(default=4, ge=0, le=20)
    GOAL_SEARCH_BUDGET_PER_USER: int = Field(default=20, ge=0, le=200)
    GOAL_RESEARCH_MAX_ROUNDS: int = Field(default=1, ge=0, le=3)
    GOAL_KNOWLEDGE_COLLECTION: str = "goal_domain_knowledge"
    GOAL_KNOWLEDGE_TTL_STABLE_DAYS: int = Field(default=30, ge=1, le=365)
    GOAL_KNOWLEDGE_TTL_VOLATILE_DAYS: int = Field(default=7, ge=1, le=90)

    # Mindmap: official NVIDIA Nemotron 3.5 Super VL first, then Krutrim fallbacks.
    MINDMAP_MODELS: str = (
        "nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b,"
        "krutrim:gemma-4-31b-it,"
        "krutrim:gpt-oss-20b"
    )
    MINDMAP_MAX_CONCURRENCY: int = Field(default=2, ge=1, le=16)
    MINDMAP_MAX_RETRIES: int = Field(default=2, ge=0, le=10)
    MINDMAP_MAX_OUTPUT_TOKENS: int = Field(default=6000, ge=1000, le=32000)
    MINDMAP_CONTEXT_TOKEN_BUDGET: int = Field(default=12000, ge=1000, le=100000)
    MINDMAP_MAX_TASKS: int = Field(default=80, ge=5, le=500)
    MINDMAP_MAX_NOTES: int = Field(default=80, ge=5, le=500)
    MINDMAP_MAX_TRANSCRIPTS: int = Field(default=40, ge=5, le=500)
    MINDMAP_ITEM_BODY_CHARS: int = Field(default=280, ge=40, le=4000)
    MINDMAP_TRANSCRIPT_CHARS: int = Field(default=1200, ge=100, le=20000)

    # Document-it: official NVIDIA Nemotron 3.5 Super VL first, then Krutrim fallbacks.
    DOCUMENT_MODELS: str = (
        "nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b,"
        "krutrim:gemma-4-31b-it,"
        "krutrim:gpt-oss-20b"
    )
    DOCUMENT_MAX_CONCURRENCY: int = Field(default=2, ge=1, le=16)
    DOCUMENT_MAX_RETRIES: int = Field(default=2, ge=0, le=10)
    DOCUMENT_MAX_OUTPUT_TOKENS: int = Field(default=8000, ge=1000, le=32000)
    DOCUMENT_CONTEXT_TOKEN_BUDGET: int = Field(default=14000, ge=1000, le=100000)
    DOCUMENT_MAX_VERSIONS_PER_SPACE: int = Field(default=20, ge=3, le=100)

    DAILY_BRIEFING_ENABLED: bool = False
    DAILY_BRIEFING_TRIGGER_HOUR: int = Field(default=0, ge=0, le=23)
    DAILY_BRIEFING_TRIGGER_MINUTE: int = Field(default=5, ge=0, le=59)
    DAILY_BRIEFING_GRACE_MINUTES: int = Field(default=5, ge=0, le=180)
    DAILY_BRIEFING_BATCH_SIZE: int = Field(default=100, ge=1, le=2000)
    DAILY_BRIEFING_MAX_CONCURRENCY: int = Field(default=5, ge=1, le=32)
    DAILY_BRIEFING_MAX_RETRIES: int = Field(default=2, ge=0, le=10)
    DAILY_BRIEFING_SCAN_INTERVAL_SECONDS: int = Field(default=180, ge=5, le=3600)
    DAILY_BRIEFING_WINDOW_TARGET_TOKENS: int = Field(default=5000, ge=200, le=100000)
    DAILY_BRIEFING_WINDOW_MAX_TOKENS: int = Field(default=7000, ge=200, le=120000)
    # "v2" = work-planning briefing (chat + backlog + next-day agenda, grounded output).
    DAILY_BRIEFING_PIPELINE_VERSION: str = "v2"
    # Briefing-only model chains as "provider:model" lists, tried in order.
    DAILY_BRIEFING_SYNTHESIS_MODELS: str = "krutrim:gpt-oss-120b,krutrim:gemma-4-31b-it"
    DAILY_BRIEFING_WINDOW_MODELS: str = "krutrim:gpt-oss-120b,krutrim:gemma-4-31b-it"
    DAILY_BRIEFING_SYNTHESIS_MAX_OUTPUT_TOKENS: int = Field(default=8000, ge=1000, le=32000)
    DAILY_BRIEFING_WINDOW_MAX_OUTPUT_TOKENS: int = Field(default=4000, ge=500, le=16000)
    # Below this many timeline tokens the raw day goes straight to synthesis (no map stage).
    DAILY_BRIEFING_DIRECT_SYNTHESIS_TOKENS: int = Field(default=12000, ge=0, le=60000)
    DAILY_BRIEFING_OPEN_TASK_LIMIT: int = Field(default=40, ge=5, le=200)
    DAILY_BRIEFING_CHAT_MESSAGE_LIMIT: int = Field(default=300, ge=0, le=2000)
    DAILY_BRIEFING_REASONING_EFFORT: str = "low"
    # Temporary test hook for the mobile "Generate now" button. Disable in real prod.
    # Post-recording calendar event + reminder extraction (two independent LLM pipelines).
    SCHEDULE_EXTRACTION_ENABLED: bool = True
    REDIS_SCHEDULE_EXTRACTION_STREAM: str = "buddy:conversation:schedule-extraction"
    REDIS_SCHEDULE_EXTRACTION_GROUP: str = "schedule-extraction-workers"
    SCHEDULE_EXTRACTION_CONCURRENCY: int = Field(default=4, ge=1, le=64)
    SCHEDULE_EXTRACTION_MAX_RETRIES: int = Field(default=3, ge=1, le=10)
    SCHEDULE_EXTRACTION_MODELS: str = "krutrim:gpt-oss-120b,krutrim:gemma-4-31b-it"
    SCHEDULE_EXTRACTION_MAX_OUTPUT_TOKENS: int = Field(default=3000, ge=500, le=16000)
    SCHEDULE_EXTRACTION_REASONING_EFFORT: str = "low"
    SCHEDULE_EXTRACTION_WINDOW_TOKENS: int = Field(default=6000, ge=500, le=60000)
    SCHEDULE_EXTRACTION_MAX_WINDOWS: int = Field(default=24, ge=1, le=200)
    SCHEDULE_EXTRACTION_WINDOW_CONCURRENCY: int = Field(default=4, ge=1, le=32)
    SCHEDULE_EXTRACTION_MIN_CONFIDENCE: float = Field(default=0.6, ge=0.0, le=1.0)
    SCHEDULE_EXTRACTION_MAX_ITEMS: int = Field(default=20, ge=1, le=200)
    SCHEDULE_EXTRACTION_AI_CALLING: bool = True
    SCHEDULE_EXTRACTION_MEETING_REMIND_BEFORE_MINUTES: int = Field(default=15, ge=0, le=1440)
    SCHEDULE_EXTRACTION_DEADLINE_REMIND_BEFORE_MINUTES: int = Field(default=60, ge=0, le=1440)
    # One phone-call WAV. Own stream so this worker can move to another machine.
    MOBILE_CALL_WORKER_ENABLED: bool = True
    REDIS_MOBILE_CALL_STREAM: str = "buddy:mobile-call:recordings"
    REDIS_MOBILE_CALL_GROUP: str = "mobile-call-workers"
    MOBILE_CALL_CONCURRENCY: int = Field(default=2, ge=1, le=32)
    MOBILE_CALL_MAX_RETRIES: int = Field(default=3, ge=1, le=10)
    MOBILE_CALL_MAX_WHOLE_SECONDS: int = Field(default=600, ge=60, le=3600)
    MOBILE_CALL_MAX_WHOLE_BYTES: int = Field(default=20 * 1024 * 1024, ge=1024, le=100 * 1024 * 1024)
    MOBILE_CALL_SEGMENT_SECONDS: int = Field(default=600, ge=60, le=3600)
    MOBILE_CALL_SEGMENT_OVERLAP_SECONDS: int = Field(default=2, ge=0, le=30)
    MOBILE_CALL_TEXT_TOKEN_BUDGET: int = Field(default=8000, ge=500, le=60000)
    MOBILE_CALL_MIN_AUDIO_SECONDS: float = Field(default=2, ge=0, le=60)
    REMINDER_PAYLOAD_TTL_SECONDS: int = Field(default=14 * 24 * 60 * 60, ge=60)
    DAILY_BRIEFING_ALLOW_FORCE_GENERATE: bool = True
    # Each forced run is a paid LLM call; READY briefings are never regenerated.
    DAILY_BRIEFING_FORCE_DAILY_LIMIT: int = Field(default=3, ge=1, le=50)

    REDIS_CLAIM_IDLE_MS: int = 15000
    # How long one worker owns a logical job. Heartbeats extend it. Reclaim waits
    # at least this long, so a lower REDIS_CLAIM_IDLE_MS cannot steal a healthy job.
    JOB_LEASE_TTL_SECONDS: int = Field(default=90, ge=30, le=3600)
    # Must stay at or below one third of JOB_LEASE_TTL_SECONDS (enforced below).
    JOB_LEASE_HEARTBEAT_SECONDS: int = Field(default=20, ge=5, le=1200)
    # Suppress a duplicate delivery after a terminal success. Failed jobs are not recorded.
    JOB_COMPLETION_TTL_SECONDS: int = Field(default=86400, ge=300, le=604800)
    REDIS_BLOCK_MS: int = 1000
    REDIS_BATCH_SIZE: int = 10
    REDIS_POLL_IDLE_MS: int = Field(default=400, ge=40, le=5000)
    REDIS_CLAIM_INTERVAL_SECONDS: int = Field(default=30, ge=5, le=300)
    ENABLE_REMINDER_WORKER: bool = True
    REMINDER_SCHEDULE_KEY: str = "buddy:reminder:schedule"
    REMINDER_PROCESSING_KEY: str = "buddy:reminder:processing"
    REMINDER_RETRY_KEY: str = "buddy:reminder:retry"
    REMINDER_DEAD_LETTER_KEY: str = "buddy:reminder:dead-letter"
    REMINDER_LOOKAHEAD_SECONDS: int = Field(default=3600, ge=60, le=86400)
    REMINDER_TRIGGER_POLL_MS: int = Field(default=1000, ge=200, le=60000)
    REMINDER_LATE_GRACE_SECONDS: int = Field(default=300, ge=0, le=86400)
    REMINDER_MAX_RETRIES: int = Field(default=4, ge=1, le=10)
    FCM_ENABLED: bool = False
    FIREBASE_SERVICE_ACCOUNT_JSON: str = ""
    GOOGLE_APPLICATION_CREDENTIALS: str = ""
    WORKER_CONCURRENCY: int = Field(default=4, ge=1, le=64)
    # Pause claiming new jobs when the host is this full. In-flight jobs keep running.
    WORKER_MEMORY_PRESSURE_PERCENT: float = Field(default=92, ge=50, le=99)
    AUDIO_WORKER_CONCURRENCY: int | None = Field(default=None, ge=1, le=64)
    STT_WORKER_CONCURRENCY: int | None = Field(default=None, ge=1, le=64)
    FINALIZATION_WORKER_CONCURRENCY: int | None = Field(default=None, ge=1, le=64)
    TRANSCRIPT_WINDOW_WORKER_CONCURRENCY: int | None = Field(default=None, ge=1, le=64)
    WINDOW_EXTRACTION_WORKER_CONCURRENCY: int | None = Field(default=None, ge=1, le=64)
    # One notes job at a time. A wave of meetings waits on the Redis queue.
    PROCESSING_WORKER_CONCURRENCY: int = Field(default=1, ge=1, le=8)
    WORKER_MAX_RETRIES: int = Field(default=5, ge=0, le=100)
    WORKER_GRACEFUL_SHUTDOWN_SECONDS: int = Field(default=30, ge=1, le=600)
    WORKER_TEMP_AUDIO_ROOT: str = "/tmp/buddy"
    MEETING_MERGE_WORK_ROOT: str = ""
    WORKER_RETRY_BASE_SECONDS: float = Field(default=1, ge=0.1, le=300)
    WORKER_RETRY_MAX_SECONDS: float = Field(default=300, ge=1, le=3600)

    QUEUE_PROVIDER: str = "redis"
    QUEUE_API_BASE_URL: str = ""
    QUEUE_API_SERVICE_TOKEN: SecretStr | str = ""
    QUEUE_API_HMAC_SECRET: SecretStr | str = ""
    QUEUE_API_REQUEST_TIMEOUT_SECONDS: float = Field(default=5, gt=0, le=60)
    QUEUE_API_MAX_BODY_BYTES: int = Field(default=65536, ge=1024, le=1048576)
    QUEUE_API_SIGNATURE_TOLERANCE_SECONDS: int = Field(default=300, ge=30, le=3600)
    # Opt in only for an operator-owned Queue API that is still on public HTTP.
    QUEUE_API_ALLOW_PUBLIC_HTTP: bool = False

    STORAGE_PROVIDER: str = "local"
    AWS_ACCESS_KEY_ID: SecretStr | str = ""
    AWS_SECRET_ACCESS_KEY: SecretStr | str = ""
    ACCESS_KEY_ID: SecretStr | str = ""
    SECREATE_KEY_ACCESS: SecretStr | str = ""
    AWS_REGION: str = "ap-south-1"
    S3_BUCKET: str = ""
    S3_REGION: str = ""
    S3_AUDIO_BUCKET: str = ""
    S3_AUDIO_PREFIX: str = "buddy/audio"
    S3_PRESIGNED_URL_TTL_SECONDS: int = Field(default=300, ge=30, le=3600)
    S3_MAX_AUDIO_SIZE_BYTES: int = Field(default=25 * 1024 * 1024, ge=1024, le=512 * 1024 * 1024)
    S3_ALLOWED_CONTENT_TYPES: str = "audio/aac,audio/aiff,audio/amr,audio/flac,audio/m4a,audio/mp4,audio/mpeg,audio/mp3,audio/ogg,audio/opus,audio/wav,audio/wave,audio/webm,audio/x-m4a,audio/x-wav,video/mp4,video/webm"
    S3_DELETE_AFTER_PROCESSING: bool = False
    S3_UPLOAD_TIMEOUT_SECONDS: float = 60
    S3_DOWNLOAD_TIMEOUT_SECONDS: float = 60
    S3_MAX_RETRIES: int = 3
    MEETING_EXTENSION_ENABLED: bool = True
    MEETING_STT_MAX_RETRIES: int = Field(default=2, ge=0, le=10)
    MEETING_MAX_FAILED_TRANSCRIPT_CHUNKS: int = Field(default=0, ge=0, le=1000)
    MEETING_VIDEO_FINALIZATION_ENABLED: bool = True
    MEETING_FFMPEG_BIN: str = ""
    MEETING_FFMPEG_TIMEOUT_SECONDS: float = Field(default=60, ge=5, le=600)
    MEETING_MERGE_TIMEOUT_SECONDS: float = Field(default=300, ge=30, le=3600)
    # Heavy libvpx/libx264 remux OOMs small workers (ffmpeg exit -9). Keep false in prod.
    MEETING_MERGE_ALLOW_REENCODE: bool = False
    MEETING_S3_PREFIX: str = "meetings"
    MEETING_WORKER_CONCURRENCY: int | None = Field(default=None, ge=1, le=64)
    CLOUDFRONT_URL: str = ""
    CLOUDFRONT_KEY_PAIR_ID: str = ""
    CLOUDFRONT_PRIVATE_KEY: SecretStr | str = ""
    CLOUDFRONT_SIGNED_URL_EXPIRES_SECONDS: int = 3600

    CONVERSATION_INACTIVITY_TIMEOUT_SECONDS: int = 900
    RAW_TRANSCRIPT_RETENTION_DAYS: int = 30
    TRANSCRIPT_SEGMENT_TARGET_TOKENS: int = 2500
    TRANSCRIPT_SEGMENT_OVERLAP_RATIO: float = 0.12
    MAX_TRANSCRIPT_TOKENS: int = 120000
    MAX_TRANSCRIPT_SEGMENTS: int = 80
    MAX_REPAIR_ROUNDS: int = 2
    ENABLE_INCREMENTAL_MEETING_PROCESSING: bool = True
    # Single semantic path: mechanical windows → recall extraction → ledger →
    # consolidate → verify → invariant gate. Instant rollback:
    #   ENABLE_MEETING_PIPELINE=false
    ENABLE_MEETING_PIPELINE: bool = True
    EXTRACTION_WINDOW_TARGET_TOKENS: int = Field(default=5000, ge=200, le=100000)
    EXTRACTION_WINDOW_MAX_TOKENS: int = Field(default=7000, ge=200, le=120000)
    EXTRACTION_WINDOW_OVERLAP_RATIO: float = Field(default=0.12, ge=0, le=0.5)
    # One model call at a time inside that job, so a full queue cannot burst the provider.
    MAX_EXTRACTION_CONCURRENCY: int = Field(default=1, ge=1, le=16)
    ENABLE_EVENT_PIPELINE: bool = True
    # Previous hierarchical event pipeline. Kept for rollback when
    # ENABLE_MEETING_PIPELINE=false. Instant event-pipeline rollback:
    #   EVENT_PIPELINE_MODE=legacy  or  EVENT_PIPELINE_ROLLOUT_PERCENT=0
    # Empty/unset mode resolves to event_pipeline. Invalid values fail safe to legacy.
    # ENABLE_EVENT_PIPELINE=false is a hard off-switch regardless of mode.
    EVENT_PIPELINE_MODE: str = "event_pipeline"
    ENABLE_SEMANTIC_MICROBLOCKS: bool = True
    ENABLE_GLOBAL_THREAD_GRAPH: bool = True
    ENABLE_FACTUAL_VALIDATION: bool = False
    ENABLE_COVERAGE_LEDGER: bool = True
    ENABLE_EVENT_PIPELINE_DEBUG_SNAPSHOTS: bool = False
    EVENT_PIPELINE_DEBUG_SNAPSHOT_DIR: str = ""
    # Tuned from real text-embedding-3-small SAME/DIFFERENT pairs (F1-optimal 0.331).
    MICROBLOCK_SIMILARITY_THRESHOLD: float = Field(default=0.34, ge=0.0, le=1.0)
    TOPIC_CONTINUE_SIMILARITY_THRESHOLD: float = Field(default=0.56, ge=0.0, le=1.0)
    TOPIC_COHERENCE_DROP_THRESHOLD: float = Field(default=0.10, ge=0.0, le=1.0)
    TOPIC_OBJECT_DISCONTINUITY_MAX_OVERLAP: float = Field(default=0.12, ge=0.0, le=1.0)
    TOPIC_OBJECT_DISCONTINUITY_MAX_SIMILARITY: float = Field(default=0.66, ge=0.0, le=1.0)
    TOPIC_SAFETY_MAX_MICRO_BLOCKS: int = Field(default=6, ge=2, le=32)
    TOPIC_SAFETY_MAX_TOKENS: int = Field(default=1600, ge=200, le=8000)
    TOPIC_SAFETY_CONTINUE_SIMILARITY: float = Field(default=0.78, ge=0.0, le=1.0)
    TOPIC_FILLER_DENSITY_THRESHOLD: float = Field(default=0.40, ge=0.0, le=1.0)
    # Candidate retrieval floor: keep below the observed same-thread FN (0.318).
    THREAD_CANDIDATE_SIMILARITY_THRESHOLD: float = Field(default=0.15, ge=0.0, le=1.0)
    THREAD_ENTITYLESS_MIN_SIMILARITY: float = Field(default=0.72, ge=0.0, le=1.0)
    EVENT_PIPELINE_MICROBLOCK_MIN_TURNS: int = Field(default=2, ge=1, le=8)
    EVENT_PIPELINE_MICROBLOCK_MAX_TURNS: int = Field(default=5, ge=2, le=12)
    EVENT_PIPELINE_MICROBLOCK_MIN_TOKENS: int = Field(default=250, ge=40, le=2000)
    EVENT_PIPELINE_MICROBLOCK_MAX_TOKENS: int = Field(default=500, ge=80, le=4000)
    EVENT_PIPELINE_THREAD_TOP_K: int = Field(default=8, ge=2, le=32)
    EVENT_PIPELINE_EMBEDDING_BATCH_SIZE: int = Field(default=32, ge=1, le=256)
    EVENT_PIPELINE_MAX_REPAIR_ROUNDS: int = Field(default=1, ge=0, le=3)
    EVENT_PIPELINE_PREFER_PROVIDER_EMBEDDINGS: bool = True
    EVENT_PIPELINE_THREAD_HARD_MAX_ESCALATIONS: int = Field(default=3, ge=0, le=32)
    EVENT_PIPELINE_ATOMIC_EVENT_MAX_INPUT_TOKENS: int = Field(default=2500, ge=200, le=12000)
    EVENT_PIPELINE_TOPIC_LABEL_MAX_INPUT_TOKENS: int = Field(default=800, ge=100, le=4000)
    EVENT_PIPELINE_THREAD_VERIFY_MAX_INPUT_TOKENS: int = Field(default=1200, ge=200, le=4000)
    EVENT_PIPELINE_THREAD_HARD_MAX_INPUT_TOKENS: int = Field(default=1800, ge=200, le=6000)
    EVENT_PIPELINE_SYNTHESIS_MAX_INPUT_TOKENS: int = Field(default=1800, ge=200, le=8000)
    EVENT_PIPELINE_VALIDATION_MAX_INPUT_TOKENS: int = Field(default=1800, ge=200, le=8000)
    EVENT_PIPELINE_ROLLOUT_PERCENT: int = Field(default=100, ge=0, le=100)
    EVENT_PIPELINE_PHASE: str = ""
    EVENT_PIPELINE_MAX_TOTAL_RUNTIME: float = Field(default=1800, ge=30, le=14400)
    EVENT_PIPELINE_MAX_MODEL_CALLS: int = Field(default=800, ge=10, le=20000)
    EVENT_PIPELINE_MAX_RETRIES: int = Field(default=12, ge=0, le=100)
    EVENT_PIPELINE_STAGE_TIMEOUT_SECONDS: float = Field(default=240, ge=5, le=1800)
    EVENT_PIPELINE_EMBEDDING_TIMEOUT_SECONDS: float = Field(default=60, ge=5, le=600)
    EVENT_PIPELINE_EMBEDDING_MAX_CONCURRENCY: int = Field(default=8, ge=1, le=64)
    LLM_COST_GEMMA_INPUT_PER_MILLION: float | None = None
    LLM_COST_GEMMA_OUTPUT_PER_MILLION: float | None = None
    LLM_COST_GPT_OSS_120B_INPUT_PER_MILLION: float | None = None
    LLM_COST_GPT_OSS_120B_OUTPUT_PER_MILLION: float | None = None
    LLM_COST_GPT_OSS_20B_INPUT_PER_MILLION: float | None = None
    LLM_COST_GPT_OSS_20B_OUTPUT_PER_MILLION: float | None = None
    LLM_COST_EMBEDDING_PER_MILLION: float | None = None
    SEMANTIC_WINDOW_MAX_USEFUL_MINUTES: int = Field(default=60, ge=1, le=480)
    SEMANTIC_WINDOW_MAX_TRANSCRIPT_TOKENS: int = Field(default=22000, ge=200, le=100000)
    SEMANTIC_WINDOW_SAFE_CONTEXT_RATIO: float = Field(default=0.72, ge=0.3, le=0.95)
    INCREMENTAL_WINDOW_TARGET_TOKENS: int = Field(default=22000, ge=200, le=100000)
    INCREMENTAL_WINDOW_MAX_TOKENS: int = Field(default=28000, ge=200, le=120000)
    INCREMENTAL_WINDOW_OVERLAP_TOKENS: int = Field(default=200, ge=0, le=8000)
    INCREMENTAL_WINDOW_OVERLAP_RATIO: float = Field(default=0.02, ge=0, le=0.5)
    INCREMENTAL_WINDOW_MAX_DURATION_MS: int = Field(default=60 * 60 * 1000, ge=1000, le=8 * 60 * 60 * 1000)
    SPARSE_WINDOW_MAX_WALL_CLOCK_MS: int = Field(default=0, ge=0, le=8 * 60 * 60 * 1000)
    SPARSE_WINDOW_MIN_USEFUL_TOKENS: int = Field(default=4, ge=1, le=500)
    LLM_PROVIDER_CONTEXT_TOKENS: str = "groq:8192,gemini:1048576,mistral:262144,sarvam:32768,openai:128000,anthropic:200000,krutrim:65536,nvidia:1048576,openrouter:1048576"
    # Model-specific context windows. Krutrim values come from GET /v1/models context_length.
    LLM_MODEL_CONTEXT_TOKENS: str = "gemma-4-31b-it:131072,gpt-oss-120b:131072,gpt-oss-20b:131072,ministral-14b-latest:262144,ministral-14b-2512:262144"
    WINDOW_PROCESSING_STALE_TIMEOUT_SECONDS: int = Field(default=180, ge=15, le=3600)
    STT_PROCESSING_STALE_TIMEOUT_SECONDS: int = Field(default=300, ge=30, le=3600)
    FINALIZATION_MAX_RETRIES: int = Field(default=8, ge=1, le=50)
    FINALIZATION_MISSING_SEQUENCE_TIMEOUT_SECONDS: int = Field(default=900, ge=15, le=3600)
    # Extension stop already drained uploads (~90s). Never-uploaded sequences (no
    # audio/transcript row) cannot be STT-retried — skip them quickly so remaining
    # speech still produces tasks/notes, matching the mobile app path.
    MEETING_EXTENSION_MISSING_SEQUENCE_TIMEOUT_SECONDS: int = Field(default=45, ge=15, le=900)
    COVERAGE_SPARSE_WINDOW_ENABLED: bool = True
    MEETING_MEMORY_RETRIEVAL_LIMIT: int = Field(default=12, ge=1, le=50)
    MEETING_MEMORY_GLOBAL_ITEM_LIMIT: int = Field(default=30, ge=5, le=100)
    ARTIFACT_TITLE_JACCARD_DUPLICATE: float = Field(default=0.9, ge=0.5, le=1)
    ARTIFACT_TITLE_JACCARD_UPDATE: float = Field(default=0.75, ge=0.4, le=1)
    COVERAGE_COMPRESSION_RATIO_THRESHOLD: float = Field(default=0.75, ge=0.1, le=1)
    COVERAGE_MIN_PROVISIONAL_FOR_GUARD: int = Field(default=8, ge=1, le=100)
    COVERAGE_WEAK_WINDOW_MIN_TOKENS: int = Field(default=200, ge=20, le=5000)
    SELECTIVE_RECOVERY_MAX_WINDOWS: int = Field(default=3, ge=0, le=20)
    FINAL_MODEL_INPUT_TOKEN_LIMIT: int = Field(default=48000, ge=1000, le=200000)
    FINAL_COMPRESSION_GROUP_TOKENS: int = Field(default=8000, ge=1000, le=50000)
    MAX_QUALITY_REPAIR_ROUNDS: int = Field(default=1, ge=0, le=2)
    INTELLIGENCE_CONFIDENCE_PUBLISH_THRESHOLD: float = Field(default=0.55, ge=0, le=1)
    INTELLIGENCE_CONFIDENCE_SUGGESTION_THRESHOLD: float = Field(default=0.45, ge=0, le=1)
    INTELLIGENCE_CONFIDENCE_EVIDENCE_WEIGHT: float = Field(default=0.28, ge=0, le=1)
    INTELLIGENCE_CONFIDENCE_EXPLICITNESS_WEIGHT: float = Field(default=0.20, ge=0, le=1)
    INTELLIGENCE_CONFIDENCE_COMPLETENESS_WEIGHT: float = Field(default=0.16, ge=0, le=1)
    INTELLIGENCE_CONFIDENCE_CONTEXT_WEIGHT: float = Field(default=0.12, ge=0, le=1)
    INTELLIGENCE_CONFIDENCE_VALIDATION_WEIGHT: float = Field(default=0.16, ge=0, le=1)
    INTELLIGENCE_CONFIDENCE_CONFLICT_PENALTY: float = Field(default=0.22, ge=0, le=1)
    INTELLIGENCE_CONFIDENCE_SHALLOW_PENALTY: float = Field(default=0.12, ge=0, le=1)
    INTELLIGENCE_CONFIDENCE_SPECULATION_PENALTY: float = Field(default=0.22, ge=0, le=1)

    LLM_DEFAULT_PROVIDER: str = "sarvam"
    LLM_SECONDARY_PROVIDER: str = "openai"
    LLM_DEFAULT_MODEL: str = "sarvam-105b"
    LLM_FAST_MODEL: str = "sarvam-105b"
    LLM_VALIDATION_MODEL: str = "sarvam-105b"
    LLM_SUMMARY_MODEL: str = "sarvam-105b"
    LLM_ENABLE_COST_OPTIMIZED_ROUTING: bool = True
    LLM_TIMEOUT_SECONDS: float = 60
    LLM_MAX_CONCURRENCY: int = 8
    LLM_TEMPERATURE: float = 0.1
    LLM_STRUCTURED_MAX_TOKENS: int = 4096
    LLM_EXTRACTION_OUTPUT_MAX_TOKENS: int = Field(default=8192, ge=512, le=16000)
    LLM_SYNTHESIS_OUTPUT_START_TOKENS: int = Field(default=8192, ge=512, le=32768)
    LLM_SYNTHESIS_OUTPUT_MAX_TOKENS: int = Field(default=16000, ge=512, le=32768)

    MAX_QUEUED_CONVERSATIONS_PER_USER: int = 50
    MAX_ACTIVE_PROCESSING_JOBS_PER_USER: int = 2
    MAX_ACTIVE_LLM_CALLS_PER_CONVERSATION: int = 4
    CONVERSATION_PROCESSING_TIMEOUT_SECONDS: float = 1800
    ENABLE_REQUEST_LOGS: bool = False
    ENABLE_TRANSCRIPT_DEBUG_LOGS: bool = False

    @field_validator("APP_ENV", "SERVICE_ROLE", "QUEUE_PROVIDER", "STORAGE_PROVIDER")
    @classmethod
    def normalize_enumish(cls, value: str) -> str:
        return str(value or "").strip().lower()

    @field_validator("SARVAM_TIMEOUT_SECONDS", "STT_TIMEOUT_SECONDS", "LLM_TIMEOUT_SECONDS")
    @classmethod
    def positive_timeout(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("timeout settings must be positive")
        return value

    @model_validator(mode="after")
    def validate_selected_role(self):
        if self.S3_BUCKET and not self.S3_AUDIO_BUCKET:
            self.S3_AUDIO_BUCKET = self.S3_BUCKET
        if self.S3_REGION and not self.AWS_REGION:
            self.AWS_REGION = self.S3_REGION
        if self.MONGODB_URI and self.MONGODB_URL == "mongodb://localhost:27017":
            self.MONGODB_URL = self.MONGODB_URI
        if self.REDIS_MAX_RETRIES is not None:
            self.WORKER_MAX_RETRIES = self.REDIS_MAX_RETRIES

        allowed_roles = {"api", "worker", "queue_api", "all", "local"}
        if self.SERVICE_ROLE not in allowed_roles:
            raise ValueError(f"SERVICE_ROLE must be one of {sorted(allowed_roles)}")

        allowed_queue_providers = {"redis", "queue_api"}
        if self.QUEUE_PROVIDER not in allowed_queue_providers:
            raise ValueError(f"QUEUE_PROVIDER must be one of {sorted(allowed_queue_providers)}")

        if self.STORAGE_PROVIDER not in {"local", "s3"}:
            raise ValueError("STORAGE_PROVIDER must be one of ['local', 's3']")

        if self.SERVICE_ROLE in {"api", "all"} and self.QUEUE_PROVIDER == "queue_api":
            if not self.QUEUE_API_BASE_URL.strip():
                raise ValueError("QUEUE_API_BASE_URL is required when QUEUE_PROVIDER=queue_api")
            from services.queue.transport_security import queue_api_transport_error

            transport_error = queue_api_transport_error(
                self.QUEUE_API_BASE_URL,
                allow_public_http=bool(self.QUEUE_API_ALLOW_PUBLIC_HTTP),
            )
            if transport_error:
                raise ValueError(transport_error)
            if not self._secret_value(self.QUEUE_API_SERVICE_TOKEN) and not self._secret_value(self.QUEUE_API_HMAC_SECRET):
                raise ValueError("QUEUE_API_SERVICE_TOKEN or QUEUE_API_HMAC_SECRET is required when QUEUE_PROVIDER=queue_api")

        if self.SERVICE_ROLE in {"worker", "queue_api", "all"} and not self.REDIS_URL.strip():
            raise ValueError("REDIS_URL is required for worker and queue_api roles")

        if self.ENABLE_REMINDER_WORKER and self.SERVICE_ROLE in {"worker", "all"} and not self.REMINDER_REDIS_URL.strip():
            raise ValueError("REMINDER_REDIS_URL is required when ENABLE_REMINDER_WORKER=true")

        if self.SERVICE_ROLE in {"worker", "all"}:
            if not self.MONGODB_URL.strip() or self.MONGODB_URL == "mongodb://localhost:27017":
                raise ValueError("MONGODB_URL is required for worker roles and must not point to localhost")

        if not (0 <= self.DAILY_BRIEFING_TRIGGER_HOUR <= 23):
            raise ValueError("DAILY_BRIEFING_TRIGGER_HOUR must be 0-23")
        if not (0 <= self.DAILY_BRIEFING_TRIGGER_MINUTE <= 59):
            raise ValueError("DAILY_BRIEFING_TRIGGER_MINUTE must be 0-59")
        if self.DAILY_BRIEFING_BATCH_SIZE < 1:
            raise ValueError("DAILY_BRIEFING_BATCH_SIZE must be >= 1")
        if self.DAILY_BRIEFING_MAX_CONCURRENCY < 1:
            raise ValueError("DAILY_BRIEFING_MAX_CONCURRENCY must be >= 1")
        if str(self.SPEECH_VECTOR_QUEUE_TRANSPORT).strip().lower() not in {"list", "stream"}:
            raise ValueError("SPEECH_VECTOR_QUEUE_TRANSPORT must be 'list' or 'stream'")
        if self.JOB_LEASE_HEARTBEAT_SECONDS * 3 >= self.JOB_LEASE_TTL_SECONDS:
            raise ValueError(
                "JOB_LEASE_HEARTBEAT_SECONDS must stay at or below one third of "
                "JOB_LEASE_TTL_SECONDS so two missed heartbeats cannot expire a healthy lease"
            )

        if self.STORAGE_PROVIDER == "s3" and self.SERVICE_ROLE in {"api", "worker", "all"}:
            if not self.S3_AUDIO_BUCKET.strip():
                raise ValueError("S3_AUDIO_BUCKET or S3_BUCKET is required when STORAGE_PROVIDER=s3")
        return self

    @property
    def resolved_aws_access_key_id(self) -> str:
        return self._secret_value(self.AWS_ACCESS_KEY_ID) or self._secret_value(self.ACCESS_KEY_ID)

    @property
    def resolved_aws_secret_access_key(self) -> str:
        return self._secret_value(self.AWS_SECRET_ACCESS_KEY) or self._secret_value(self.SECREATE_KEY_ACCESS)

    @property
    def allowed_audio_content_types(self) -> set[str]:
        return {
            item.strip().lower()
            for item in self.S3_ALLOWED_CONTENT_TYPES.split(",")
            if item.strip()
        }

    @property
    def semantic_window_useful_duration_ms(self) -> int:
        return int(self.SEMANTIC_WINDOW_MAX_USEFUL_MINUTES * 60 * 1000)

    @property
    def provider_context_token_limits(self) -> dict[str, int]:
        return self._token_limit_map(self.LLM_PROVIDER_CONTEXT_TOKENS)

    @property
    def model_context_token_limits(self) -> dict[str, int]:
        return self._token_limit_map(self.LLM_MODEL_CONTEXT_TOKENS)

    @staticmethod
    def _token_limit_map(raw: str) -> dict[str, int]:
        limits: dict[str, int] = {}
        for item in str(raw or "").split(","):
            if ":" not in item:
                continue
            name, value = item.split(":", 1)
            try:
                limits[name.strip().lower()] = int(value.strip())
            except ValueError:
                continue
        return limits

    @property
    def stt_provider_order_list(self) -> list[str]:
        providers = [
            item.strip().lower()
            for item in self.STT_PROVIDER_ORDER.split(",")
            if item.strip()
        ]
        if not self.STT_ALLOW_SARVAM_FALLBACK:
            providers = [item for item in providers if item != "sarvam"]
        return providers or ["deepgram", "sarvam"]

    @staticmethod
    def _secret_value(value: SecretStr | str | None) -> str:
        if value is None:
            return ""
        if isinstance(value, SecretStr):
            return value.get_secret_value()
        return str(value)

    def secret_value(self, value: SecretStr | str | None) -> str:
        return self._secret_value(value)

    @property
    def resolved_auth_token_secret(self) -> str:
        return self.secret_value(self.AUTH_TOKEN_SECRET) or self.secret_value(self.SESSION_SECRET)


settings = Settings()
