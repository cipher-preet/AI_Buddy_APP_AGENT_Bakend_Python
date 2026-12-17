from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class FollowUpItem(BaseModel):
    title: str = ""
    detail: str = ""

    @field_validator("title", "detail", mode="before")
    @classmethod
    def _clip(cls, value: object) -> str:
        return str(value or "").strip()[:500]


class ReminderItem(BaseModel):
    title: str = ""
    detail: str = ""
    dateKey: str = ""
    timeLabel: str = ""
    repeat: str = "once"

    @field_validator("title", "detail", "dateKey", "timeLabel", "repeat", mode="before")
    @classmethod
    def _clip(cls, value: object) -> str:
        return str(value or "").strip()[:500]


class CallExtraction(BaseModel):
    summary: str = ""
    followUps: list[FollowUpItem] = Field(default_factory=list)
    reminders: list[ReminderItem] = Field(default_factory=list)

    @field_validator("summary", mode="before")
    @classmethod
    def _summary(cls, value: object) -> str:
        return str(value or "").strip()[:12000]

    @field_validator("followUps", "reminders", mode="before")
    @classmethod
    def _lists(cls, value: object) -> list:
        if not isinstance(value, list):
            return []
        return value[:60]


class RunningSummary(BaseModel):
    runningSummary: str = ""

    @field_validator("runningSummary", mode="before")
    @classmethod
    def _summary(cls, value: object) -> str:
        return str(value or "").strip()[:4000]
