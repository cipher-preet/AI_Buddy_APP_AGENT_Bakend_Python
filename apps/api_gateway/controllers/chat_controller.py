from services.chat.service import ChatService


async def create_chat_session_controller(
    user_id: str,
    space_id: str | None = None,
    meeting_id: str | None = None,
):
    return {
        "success": True,
        "data": await ChatService().create_chat_session(user_id, space_id, meeting_id=meeting_id),
    }


async def ask_chat_controller(
    user_id: str,
    question: str,
    space_id: str | None = None,
    space_ids: list[str] | None = None,
    chat_id: str | None = None,
    auth_token: str | None = None,
    meeting_id: str | None = None,
    prior_turns: list[dict] | None = None,
):
    return {
        "success": True,
        "data": await ChatService().ask(
            user_id=user_id,
            space_id=space_id,
            space_ids=space_ids,
            chat_id=chat_id,
            question=question,
            auth_token=auth_token,
            meeting_id=meeting_id,
            prior_turns=prior_turns,
        ),
    }


async def load_chat_controller(
    user_id: str,
    chat_id: str,
    *,
    card: bool = False,
    limit: int | None = None,
    cursor: str | None = None,
):
    return {
        "success": True,
        "data": await ChatService().load_chat(
            user_id,
            chat_id,
            card=card,
            limit=limit,
            cursor=cursor,
        ),
    }


async def list_chats_controller(
    user_id: str,
    space_id: str | None = None,
    limit: int = 20,
    cursor: str | None = None,
    meeting_id: str | None = None,
    *,
    card: bool = False,
):
    return {
        "success": True,
        "data": await ChatService().list_chats(
            user_id,
            space_id,
            limit,
            cursor,
            meeting_id=meeting_id,
            card=card,
        ),
    }
