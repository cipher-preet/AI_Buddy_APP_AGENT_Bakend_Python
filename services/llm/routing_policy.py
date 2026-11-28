from __future__ import annotations

from apps.api_gateway.config.setting import settings
from services.llm.quota import ProviderQuota


# Buddy chat + query planning prefer Krutrim, then Mistral. Free-tier providers
# remain as last-resort fallbacks only.
CHAT_PROVIDER_ORDER = ("krutrim", "mistral", "groq", "gemini")
NORMALIZATION_PROVIDER_ORDER = ("krutrim", "mistral", "groq", "gemini")
CONVERSATION_INTELLIGENCE_FREE_PROVIDERS = ("groq", "gemini", "sarvam")

CONVERSATION_INTELLIGENCE_CAPABILITY_VALUES = {
    "high_accuracy_reasoning",
    "semantic_extraction",
    "validation",
    "simple_summary",
    "complex_task_matching",
    "fallback",
    "final_synthesis",
}

_SEMANTIC_CAPABILITIES = {
    "high_accuracy_reasoning",
    "semantic_extraction",
    "simple_summary",
    "complex_task_matching",
}
_SYNTHESIS_CAPABILITIES = {"final_synthesis"}
_VALIDATION_CAPABILITIES = {"validation"}
_VALIDATION_FALLBACK_CAPABILITIES = {"fallback"}
# Last strong model for meeting notes. Tried after the primary so a refusal still saves the meeting.
_STRONG_MEETING_FALLBACK = ("krutrim", "gpt-oss-120b")


def conversation_intelligence_provider_order() -> tuple[str, ...]:
    return CHAT_PROVIDER_ORDER


def uses_conversation_intelligence_policy(capability) -> bool:
    value = capability.value if hasattr(capability, "value") else str(capability)
    return value in CONVERSATION_INTELLIGENCE_CAPABILITY_VALUES


def conversation_role_for(capability) -> str:
    value = capability.value if hasattr(capability, "value") else str(capability)
    if value in _SYNTHESIS_CAPABILITIES:
        return "synthesis"
    if value in _VALIDATION_CAPABILITIES:
        return "validation"
    if value in _VALIDATION_FALLBACK_CAPABILITIES:
        return "validation_fallback"
    return "semantic"


def conversation_route_spec(capability) -> list[tuple[str, str]]:
    """Role-specific (provider, model) pairs. Not a generic free-model chain."""
    role = conversation_role_for(capability)
    if role == "semantic":
        pairs = [(settings.CONVERSATION_SEMANTIC_PROVIDER, settings.CONVERSATION_SEMANTIC_MODEL)]
        fallback = (
            settings.CONVERSATION_SEMANTIC_FALLBACK_PROVIDER,
            settings.CONVERSATION_SEMANTIC_FALLBACK_MODEL,
        )
        if fallback[0] and fallback[1] and fallback not in pairs:
            pairs.append(fallback)
        return _with_other_provider(_with_strong_fallback(pairs))
    if role == "synthesis":
        pairs = [(settings.CONVERSATION_SYNTHESIS_PROVIDER, settings.CONVERSATION_SYNTHESIS_MODEL)]
        fallback = (
            settings.CONVERSATION_SYNTHESIS_FALLBACK_PROVIDER,
            settings.CONVERSATION_SYNTHESIS_FALLBACK_MODEL,
        )
        if fallback[0] and fallback[1] and fallback not in pairs:
            pairs.append(fallback)
        return _with_other_provider(_with_strong_fallback(pairs))
    if role == "validation":
        preferred = (
            settings.CONVERSATION_VALIDATION_FALLBACK_PROVIDER,
            settings.CONVERSATION_VALIDATION_FALLBACK_MODEL,
        )
        existing = (
            settings.CONVERSATION_VALIDATION_PROVIDER,
            settings.CONVERSATION_VALIDATION_MODEL,
        )
        pairs: list[tuple[str, str]] = []
        if preferred[0] and preferred[1]:
            pairs.append(preferred)
        if existing[0] and existing[1] and existing not in pairs:
            pairs.append(existing)
        return _with_strong_fallback(pairs or [existing])
    if role == "validation_fallback":
        return _with_strong_fallback(
            [
                (
                    settings.CONVERSATION_VALIDATION_FALLBACK_PROVIDER,
                    settings.CONVERSATION_VALIDATION_FALLBACK_MODEL,
                )
            ]
        )
    return _with_other_provider(
        _with_strong_fallback([(settings.CONVERSATION_SEMANTIC_PROVIDER, settings.CONVERSATION_SEMANTIC_MODEL)])
    )


def _with_strong_fallback(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Put Krutrim gpt-oss-120b behind the primary so one refusal does not end the meeting."""
    provider, model = _STRONG_MEETING_FALLBACK
    if not provider or not model or (provider, model) in pairs:
        return pairs
    if not pairs:
        return [(provider, model)]
    return [pairs[0], (provider, model), *pairs[1:]]


def _with_other_provider(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Keep one model on a second provider when every configured model shares one account.

    A Krutrim key-database outage fails every Krutrim model. The notes job still
    has to finish, on the provider that is answering.
    """
    names = {provider for provider, model in pairs if provider and model}
    if len(names) != 1:
        return pairs
    only = next(iter(names))
    if only == "mistral":
        extra = ("krutrim", settings.KRUTRIM_DEFAULT_MODEL)
    else:
        extra = (settings.CONVERSATION_SEMANTIC_PROVIDER, settings.CONVERSATION_SEMANTIC_MODEL)
    if extra[0] and extra[1] and extra[0] != only and extra not in pairs:
        return [*pairs, extra]
    return pairs


def provider_model_for(provider_name: str) -> str:
    if provider_name == "groq":
        return settings.GROQ_FREE_MODEL
    if provider_name == "gemini":
        return settings.GEMINI_FREE_MODEL
    if provider_name == "openrouter":
        return settings.OPENROUTER_DEFAULT_MODEL
    if provider_name == "nvidia":
        return settings.NVIDIA_DEFAULT_MODEL
    if provider_name == "mistral":
        return settings.CHAT_MISTRAL_MODEL or settings.MISTRAL_CHEAP_MODEL
    if provider_name == "sarvam":
        return settings.SARVAM_DEFAULT_MODEL
    if provider_name == "krutrim":
        return settings.CHAT_KRUTRIM_MODEL or settings.KRUTRIM_DEFAULT_MODEL
    return settings.LLM_DEFAULT_MODEL


def provider_quota_for(provider_name: str) -> ProviderQuota | None:
    if provider_name == "groq":
        return ProviderQuota(
            rpm=settings.GROQ_MAX_RPM,
            rpd=settings.GROQ_MAX_RPD,
            tpm=settings.GROQ_MAX_TPM,
            tpd=settings.GROQ_MAX_TPD,
        )
    if provider_name == "gemini":
        return ProviderQuota(rpm=settings.GEMINI_MAX_RPM, rpd=settings.GEMINI_MAX_RPD)
    if provider_name == "openrouter":
        return ProviderQuota(rpm=settings.OPENROUTER_MAX_RPM, rpd=settings.OPENROUTER_MAX_RPD)
    if provider_name == "nvidia":
        return ProviderQuota(rpm=settings.NVIDIA_MAX_RPM, rpd=settings.NVIDIA_MAX_RPD)
    return None
