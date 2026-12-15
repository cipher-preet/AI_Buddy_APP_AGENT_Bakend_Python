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
    return ("mistral", "krutrim")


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
    """Keep each conversation role on Mistral with a Krutrim fallback."""
    role = conversation_role_for(capability)
    prefix = f"CONVERSATION_{'VALIDATION' if role == 'validation_fallback' else role.upper()}"
    provider = getattr(settings, f"{prefix}_PROVIDER")
    model = getattr(settings, f"{prefix}_MODEL")
    if provider.strip().lower() != "mistral" or not model.strip():
        # Old deployment files can still contain a Krutrim primary for this role.
        model = (
            settings.CONVERSATION_SEMANTIC_MODEL
            if settings.CONVERSATION_SEMANTIC_PROVIDER.strip().lower() == "mistral"
            else ""
        ) or settings.CHAT_MISTRAL_MODEL or settings.MISTRAL_CHEAP_MODEL
    fallback_provider = getattr(settings, f"{prefix}_FALLBACK_PROVIDER")
    fallback_model = getattr(settings, f"{prefix}_FALLBACK_MODEL")
    fallback = [_STRONG_MEETING_FALLBACK]
    if fallback_provider.strip().lower() == "krutrim" and fallback_model.strip():
        fallback.append(("krutrim", fallback_model))
    if role == "validation_fallback":
        return list(dict.fromkeys(reversed(fallback)))
    return [("mistral", model), *dict.fromkeys(fallback)]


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
