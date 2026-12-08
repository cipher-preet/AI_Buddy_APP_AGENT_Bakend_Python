from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from pymongo.errors import AutoReconnect, ServerSelectionTimeoutError

from services.chat.meeting.service import MeetingChatService, SharedChatSignInRequired

router = APIRouter()
_service = MeetingChatService()


class PublicHistoryTurn(BaseModel):
    role: str = ""
    text: str = ""


class PublicMeetingAsk(BaseModel):
    meetingId: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=4000)
    guestId: str = Field(min_length=8, max_length=64)
    history: list[PublicHistoryTurn] = Field(default_factory=list, max_length=12)


@router.post("/public/meeting")
async def ask_public_meeting(body: PublicMeetingAsk):
    try:
        data = await _service.answer_shared(
            body.meetingId,
            body.question,
            [turn.model_dump() for turn in body.history],
            body.guestId,
        )
        return {"success": True, "data": data}
    except SharedChatSignInRequired as error:
        raise HTTPException(
            status_code=403,
            detail="Sign in to continue chatting about this meeting.",
        ) from error
    except PermissionError as error:
        raise HTTPException(status_code=404, detail="Meeting not found") from error
    except ValueError as error:
        message = str(error)
        status = 404 if "not found" in message.lower() else 400
        raise HTTPException(status_code=status, detail=message) from error
    except (AutoReconnect, ServerSelectionTimeoutError) as error:
        raise HTTPException(
            status_code=503,
            detail="Database connection was interrupted. Please try again.",
        ) from error
