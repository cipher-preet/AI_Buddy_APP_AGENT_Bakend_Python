from __future__ import annotations

import json
import logging
import re
from typing import Any, TypedDict

from pydantic import BaseModel, Field

try:
    from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
    from langgraph.graph import END, StateGraph
except ImportError:  # Dependencies are declared; this keeps tests importable before install.
    AIMessage = BaseMessage = HumanMessage = None
    END = None
    StateGraph = None

from apps.api_gateway.config.setting import settings
from services.auth.space_access import authorize_space_ids
from services.chat.models import MAX_CHAT_MESSAGES
from services.chat.planner import ChatQueryPlan, plan_chat_query
from services.chat.repository import ChatRepository, encode_sessions_cursor, same_mongo_id
from services.chat.retrieval import ChatRetriever, format_context
from services.chat.text_utils import match_option, strip_tool_call_markup
from services.chat.tools import ChatToolRunner
from services.llm.models import LLMMessage, LLMRequest, StructuredLLMRequest
from services.llm.router import LLMCapability, get_llm_router

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are Buddy — the user's personal companion and workspace co-pilot.
You have access to their spaces, tasks, notes, meeting transcripts, embeddings, calendar events, reminders, and past chat turns when those tools return context.
You can also create tasks, notes, spaces, reminders, and calendar events when the user asks.
Answer in English only, even when the user asks in Hindi, Hinglish, or any other language.

How to answer:
- First respect any selected space context. If one or more spaces are in context, prioritize evidence from those spaces and use that spaceId when creating tasks or notes.
- If no space context is provided and the question is general (knowledge, drafting, casual chat), answer from general knowledge without inventing personal facts.
- When structured tools already created something, confirm clearly what was saved (title, space, due date/time). Do not pretend you created something if tools did not.
- For day summaries, meeting reports, and "what happened today" questions: synthesize structured day activity + transcript evidence into a clear, polished brief. Lead with the headline of the day, then key meetings/outcomes, open tasks, and notable notes. Keep it concise but useful — not a raw dump.
- For space overviews: cover what the space is about (memory/summary), current unfinished work, recent notes, and risks/decisions if present.
- Use structured tool context as authoritative for tasks, notes, due dates, calendar, and space memory.
- Use retrieved transcript embeddings for what was discussed, said, decided, or explained.
- If structured data and transcripts conflict, prefer structured fields for status/due dates and say what each source supports.
- Never invent tasks, meetings, notes, or quotes. If evidence is thin, say so briefly and ask one precise follow-up.
- Be direct, warm, and optimized for action. Prefer short sections and bullets when summarizing.
- Never return an empty response.
- You cannot call tools yourself; all tool results are already included in the context. Never output tool-call syntax such as <tool_call>, call:..., or function JSON. If a needed detail (like which space) is missing, ask the user in plain words.
- Never include raw source IDs, chunk numbers, citations, source lists, or verbatim retrieved context dumps.
- Do not add a Source, Sources, Evidence, Context, or References section."""


class ChatState(TypedDict):
    user_id: str
    space_id: str | None
    space_ids: list[str]
    question: str
    pending_write: dict[str, Any] | None
    auth_token: str | None
    plan: ChatQueryPlan | None
    search_queries: list[str]
    history: list[BaseMessage]
    context_text: str
    tool_context: str
    tool_answer: str | None
    tool_direct: bool
    pending_action: dict[str, Any] | None
    answer: str
    provider: str | None
    model: str | None
    usage: dict[str, int]


class SpaceSelectionHistoryResolution(BaseModel):
    shouldResume: bool = False
    originalQuestion: str | None = None
    confidence: float = Field(default=0, ge=0, le=1)


class ChatService:
    def __init__(
        self,
        repository: ChatRepository | None = None,
        retriever: ChatRetriever | None = None,
        tool_runner: ChatToolRunner | None = None,
    ):
        self.repository = repository or ChatRepository()
        self.retriever = retriever or ChatRetriever()
        self.tool_runner = tool_runner or ChatToolRunner()

    async def create_chat_session(
        self,
        user_id: str,
        space_id: str | None = None,
        meeting_id: str | None = None,
    ) -> dict[str, Any]:
        user_id = user_id.strip()
        space_id = space_id.strip() if space_id else None
        meeting_id = meeting_id.strip() if meeting_id else None
        if not user_id:
            raise ValueError("userId is required")
        if space_id:
            await authorize_space_ids(self.repository.db, user_id, [space_id], "read")
        if meeting_id:
            from services.chat.meeting.context import MeetingContextLoader

            context = await MeetingContextLoader(self.repository.db).load(user_id, meeting_id)
            session = await self.repository.create_session(user_id, space_id or context.space_id, meeting_id=meeting_id)
            return _session_response(session)
        session = await self.repository.create_session(user_id, space_id)
        return _session_response(session)

    async def ask(
        self,
        user_id: str,
        question: str,
        space_id: str | None = None,
        space_ids: list[str] | None = None,
        chat_id: str | None = None,
        auth_token: str | None = None,
        meeting_id: str | None = None,
        prior_turns: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        user_id = user_id.strip()
        question = question.strip()
        auth_token = (auth_token or "").strip() or None
        meeting_id = (meeting_id or "").strip() or None
        if user_id:
            await authorize_space_ids(
                self.repository.db,
                user_id,
                _normalize_request_space_ids(space_id, space_ids),
                "read",
            )
        if not meeting_id and chat_id:
            existing = await self.repository.get_session(chat_id)
            if existing and existing.meetingId is not None:
                meeting_id = str(existing.meetingId)
        if meeting_id:
            from services.chat.meeting import MeetingChatService

            return await MeetingChatService(repository=self.repository).ask(
                user_id=user_id,
                meeting_id=meeting_id,
                question=question,
                space_ids=_normalize_request_space_ids(space_id, space_ids),
                chat_id=chat_id,
                auth_token=auth_token,
                prior_turns=prior_turns,
            )
        resolved_space_ids = _normalize_request_space_ids(space_id, space_ids)
        space_id = resolved_space_ids[0] if resolved_space_ids else None
        if not user_id:
            raise ValueError("userId is required")
        if not question:
            raise ValueError("question is required")

        session = await self.repository.get_active_or_create_session(user_id, space_id, chat_id)
        created_new_chat = session.messageCount == 0 and session.title is None
        if not session.title:
            await self.repository.touch_title(session.id, question)

        await self.repository.ensure_chat_history_indexes()
        history_store = self.repository.get_message_history(session.id, MAX_CHAT_MESSAGES)
        history = await history_store.aget_messages()
        session_space_id = str(session.spaceId) if session.spaceId is not None else None
        effective_space_id = space_id
        effective_question = question
        pending_write = (
            dict(session.pendingAction)
            if session.pendingAction and session.pendingAction.get("type") == "complete_write"
            else None
        )
        resolved_from_select = False
        if not effective_space_id:
            selected_space_id, selected_question = self._resolve_pending_action(
                question,
                None,
                session.pendingAction,
            )
            if selected_space_id:
                effective_space_id = selected_space_id
                effective_question = selected_question
                resolved_from_select = True
        if not effective_space_id:
            effective_space_id, effective_question = await self._resolve_space_from_message_or_history(
                question,
                user_id,
                history,
            )
        if not effective_space_id:
            effective_space_id = session_space_id
        effective_space_ids = list(resolved_space_ids)
        if effective_space_id and effective_space_id not in effective_space_ids:
            effective_space_ids = [effective_space_id, *effective_space_ids]
        await authorize_space_ids(self.repository.db, user_id, effective_space_ids, "read")

        if resolved_from_select:
            await self.repository.clear_pending_action(session.id)

        if effective_space_id and (
            not session_space_id or session_space_id != effective_space_id
        ):
            await self.repository.set_session_space(session.id, effective_space_id)

        # Continue an incomplete create (e.g. user replied with only the space name).
        if pending_write:
            original = str(pending_write.get("originalQuestion") or "").strip()
            write_action = str(pending_write.get("writeAction") or "")
            if write_action == "create_space" and question and "space" not in question.lower():
                effective_question = f"{original or 'create a space'} called {question}".strip()
            elif original and question.lower() not in original.lower():
                effective_question = f"{original} {question}".strip()

        result = await self._invoke_graph(
            {
                "user_id": user_id,
                "space_id": effective_space_id,
                "space_ids": effective_space_ids,
                "question": effective_question,
                "history": history,
                "pending_write": pending_write,
                "auth_token": auth_token,
            }
        )
        if HumanMessage is None or AIMessage is None:
            raise RuntimeError("langchain-core is required for chat message history")
        await history_store.aadd_messages(
            [
                HumanMessage(content=question),
                AIMessage(content=result["answer"]),
            ]
        )
        pending_action = _merge_pending_action(session.pendingAction, result.get("pendingAction"))
        if pending_action:
            await self.repository.set_pending_action(session.id, pending_action)
        else:
            await self.repository.clear_pending_action(session.id)
        await self.repository.sync_message_count(session.id)
        return {
            "chatId": str(session.id),
            "createdNewChat": created_new_chat or (chat_id is not None and str(session.id) != chat_id),
            "answer": result["answer"],
        }

    def _resolve_pending_action(
        self,
        question: str,
        space_id: str | None,
        pending_action: dict[str, Any] | None,
    ) -> tuple[str | None, str]:
        if space_id:
            return space_id, question
        if not pending_action:
            return None, question
        if pending_action.get("type") != "select_option":
            return None, question
        selected = _resolve_pending_option(question, pending_action.get("options") or [])
        if not selected:
            return None, question
        if pending_action.get("optionKind") == "spaces":
            selected_value = str(selected.get("value") or "")
            if selected_value:
                return selected_value, str(pending_action.get("originalQuestion") or question)
        return None, question

    async def _resolve_space_from_message_or_history(
        self,
        question: str,
        user_id: str,
        history: list[BaseMessage],
    ) -> tuple[str | None, str]:
        spaces = await self.tool_runner.repository.list_user_spaces(user_id)
        if not spaces:
            return None, question

        inline_selection = _extract_inline_space_selection(question)
        if inline_selection:
            selected = _resolve_pending_option(inline_selection, _space_options(spaces))
            if selected:
                cleaned_question = _remove_inline_space_selection(question).strip()
                return str(selected.get("value") or ""), cleaned_question or question

        if _looks_like_option_reply(question):
            selected = _resolve_pending_option(question, _space_options(spaces))
            previous_request = await _infer_original_question_from_history(question, history)
            if selected and previous_request:
                return str(selected.get("value") or ""), previous_request

        return None, question

    async def load_chat(
        self,
        user_id: str,
        chat_id: str,
        *,
        card: bool = False,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        session = await self.repository.get_session(chat_id)
        if not session:
            raise ValueError("Chat session not found")
        if not same_mongo_id(session.userId, user_id):
            raise PermissionError("Chat session does not belong to this user")
        if limit is None:
            messages = await self.repository.list_recent_messages(chat_id, MAX_CHAT_MESSAGES)
            return {
                "chat": _session_response(session, card=card),
                "messages": [_message_response(message) for message in messages],
            }

        documents, next_cursor = await self.repository.list_message_page(chat_id, limit, cursor)
        return {
            "chat": _session_response(session, card=card),
            "messages": _stored_message_responses(documents),
            "nextCursor": next_cursor,
        }

    async def list_chats(
        self,
        user_id: str,
        space_id: str | None = None,
        limit: int = 20,
        cursor: str | None = None,
        meeting_id: str | None = None,
        *,
        card: bool = False,
    ) -> dict[str, Any]:
        if space_id and str(space_id).strip():
            await authorize_space_ids(self.repository.db, user_id, [str(space_id).strip()], "read")
        page_size = max(1, min(limit, 100))
        sessions = await self.repository.list_sessions(
            user_id,
            space_id,
            page_size + 1,
            cursor,
            meeting_id=(meeting_id or "").strip() or None,
        )
        visible_sessions = sessions[:page_size]
        has_more = len(sessions) > page_size
        page = {
            "chats": [_session_response(session, card=card) for session in visible_sessions],
            "nextCursor": encode_sessions_cursor(visible_sessions[-1]) if has_more and visible_sessions else None,
        }
        if card:
            return page
        return {
            **page,
            "hasMore": has_more,
            "limit": page_size,
        }

    async def _invoke_graph(self, inputs: dict[str, Any]) -> dict[str, Any]:
        graph = self._build_graph()
        history = inputs.get("history") or []
        state: ChatState = {
            "user_id": inputs["user_id"],
            "space_id": inputs.get("space_id"),
            "space_ids": list(inputs.get("space_ids") or []),
            "question": inputs["question"],
            "pending_write": inputs.get("pending_write"),
            "auth_token": inputs.get("auth_token"),
            "plan": None,
            "search_queries": [inputs["question"]],
            "history": history,
            "context_text": "",
            "tool_context": "",
            "tool_answer": None,
            "tool_direct": False,
            "pending_action": None,
            "answer": "",
            "provider": None,
            "model": None,
            "usage": {},
        }
        result = await graph.ainvoke(state) if hasattr(graph, "ainvoke") else await graph(state)
        return {
            "answer": result["answer"],
            "provider": result.get("provider"),
            "model": result.get("model"),
            "usage": result.get("usage") or {},
            "pendingAction": result.get("pending_action"),
        }

    def _build_graph(self):
        if StateGraph is None:
            return self._fallback_graph

        workflow = StateGraph(ChatState)
        workflow.add_node("plan_query", self._plan_query_node)
        workflow.add_node("expand_query", self._expand_query_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("run_tools", self._run_tools_node)
        workflow.add_node("generate", self._generate_node)
        workflow.set_entry_point("plan_query")
        # Write tools skip RAG for speed: plan -> tools -> generate.
        workflow.add_conditional_edges(
            "plan_query",
            self._route_after_plan,
            {
                "write": "run_tools",
                "read": "expand_query",
            },
        )
        workflow.add_edge("expand_query", "retrieve")
        workflow.add_edge("retrieve", "run_tools")
        workflow.add_edge("run_tools", "generate")
        workflow.add_edge("generate", END)
        return workflow.compile()

    def _route_after_plan(self, state: ChatState) -> str:
        plan = state.get("plan")
        pending_write = state.get("pending_write")
        if pending_write and pending_write.get("type") == "complete_write":
            return "write"
        if plan and getattr(plan, "writeAction", "none") != "none":
            return "write"
        return "read"

    async def _fallback_graph(self, state: ChatState) -> ChatState:
        state = await self._plan_query_node(state)
        if self._route_after_plan(state) == "read":
            state = await self._expand_query_node(state)
            state = await self._retrieve_node(state)
        else:
            state["search_queries"] = [state["question"]]
            state["context_text"] = "Vector retrieval skipped for write tool."
        state = await self._run_tools_node(state)
        return await self._generate_node(state)

    async def _plan_query_node(self, state: ChatState) -> ChatState:
        state["plan"] = await plan_chat_query(
            state["question"],
            state["space_id"],
            space_ids=state.get("space_ids") or [],
        )
        pending_write = state.get("pending_write")
        if pending_write and pending_write.get("type") == "complete_write":
            action = str(pending_write.get("writeAction") or "none")
            if action != "none" and state["plan"] is not None:
                state["plan"].writeAction = action  # type: ignore[assignment]
                state["plan"].useStructuredTools = True
                state["plan"].useVectorSearch = False
                state["plan"].directToolAnswerAllowed = True
                state["plan"].requiresSpace = False
                state["plan"].optionKind = "none"
                state["plan"].responseMode = "answer"
        return state

    async def _expand_query_node(self, state: ChatState) -> ChatState:
        plan = state.get("plan")
        planned_queries = list(plan.searchQueries) if plan else []
        state["search_queries"] = planned_queries or await _build_multilingual_search_queries(state["question"])
        return state

    async def _retrieve_node(self, state: ChatState) -> ChatState:
        plan = state.get("plan")
        if plan and not plan.useVectorSearch:
            state["context_text"] = "Vector retrieval skipped by query plan."
            return state
        try:
            contexts = await self.retriever.retrieve_many(
                state["search_queries"],
                state["user_id"],
                state["space_id"],
                space_ids=state.get("space_ids") or [],
            )
        except Exception as error:
            # Embedding/vector outages must not fail the whole chat turn; structured tools still answer.
            logger.warning("Vector retrieval failed, continuing without it: %s: %s", type(error).__name__, error)
            state["context_text"] = "Vector retrieval is temporarily unavailable."
            return state
        state["context_text"] = format_context(contexts)
        return state

    async def _run_tools_node(self, state: ChatState) -> ChatState:
        result = await self.tool_runner.run(
            state["question"],
            state["user_id"],
            state["space_id"],
            state.get("plan"),
            space_ids=state.get("space_ids") or [],
            pending_write=state.get("pending_write"),
            auth_token=state.get("auth_token"),
        )
        state["tool_context"] = str(result.get("context") or "")
        answer = result.get("answer")
        state["tool_answer"] = str(answer) if answer else None
        state["tool_direct"] = bool(result.get("direct"))
        state["pending_action"] = result.get("pending_action")
        return state

    async def _generate_node(self, state: ChatState) -> ChatState:
        if state.get("tool_direct") and state.get("tool_answer"):
            state["answer"] = str(state["tool_answer"]).strip()
            tool_hint = ""
            context = str(state.get("tool_context") or "")
            if context.startswith("Write tool") or "Write tool completed:" in context:
                tool_hint = "write-tool"
            state["provider"] = tool_hint or "structured-tools"
            state["model"] = "workspace-direct-answer"
            state["usage"] = {}
            return state

        provider, model = get_llm_router().route(LLMCapability.CHAT_ANSWER)
        response = await provider.generate(
            LLMRequest(
                model=model,
                temperature=settings.LLM_TEMPERATURE,
                max_tokens=1200,
                messages=_build_llm_messages(state),
            )
        )
        state["answer"] = response.content.strip()
        state["answer"] = _sanitize_public_answer(state["answer"])
        if not state["answer"]:
            retry_response = await provider.generate(
                LLMRequest(
                    model=model,
                    temperature=settings.LLM_TEMPERATURE,
                    max_tokens=1200,
                    messages=[
                        *_build_llm_messages(state),
                        LLMMessage(
                            role="user",
                            content=(
                                "Your previous answer was empty. Return a helpful English answer now as plain text. "
                                "You cannot call tools; never output tool-call syntax. "
                                "If the retrieved context is insufficient, say that clearly and ask one follow-up question. "
                                "Do not include sources, source IDs, chunk numbers, citations, or raw context text."
                            ),
                        ),
                    ],
                )
            )
            state["answer"] = retry_response.content.strip()
            state["answer"] = _sanitize_public_answer(state["answer"])
            response = retry_response
        if not state["answer"]:
            state["answer"] = (
                "I could not find enough relevant context to answer that confidently. "
                "Please ask with a little more detail or tell me which conversation/topic to search."
            )
        state["provider"] = response.provider
        state["model"] = response.model
        state["usage"] = response.usage.model_dump()
        return state


def _build_llm_messages(state: ChatState) -> list[LLMMessage]:
    space_ids = state.get("space_ids") or ([] if not state.get("space_id") else [state["space_id"]])
    space_label = ", ".join(space_ids) if space_ids else "none (general mode)"
    messages: list[LLMMessage] = [
        LLMMessage(role="system", content=SYSTEM_PROMPT),
        LLMMessage(role="system", content=f"Active space context: {space_label}"),
        LLMMessage(role="system", content=f"Understood request: {(state.get('plan').understoodRequest if state.get('plan') else state['question'])}"),
        LLMMessage(role="system", content=f"Search queries used: {state['search_queries']}"),
        LLMMessage(role="system", content=f"Structured tool context:\n{state['tool_context']}"),
        LLMMessage(role="system", content=f"Structured draft answer, if any:\n{state.get('tool_answer') or 'none'}"),
        LLMMessage(role="system", content=f"Retrieved user-scoped context:\n{state['context_text']}"),
    ]
    messages.extend(_langchain_memory_to_llm_messages(state["history"][-20:]))
    messages.append(LLMMessage(role="user", content=state["question"]))
    return messages


def _normalize_request_space_ids(space_id: str | None, space_ids: list[str] | None) -> list[str]:
    values: list[str] = []
    for item in [*(space_ids or []), space_id]:
        if not item:
            continue
        cleaned = str(item).strip()
        if cleaned and cleaned not in values:
            values.append(cleaned)
    return values


async def _build_multilingual_search_queries(question: str) -> list[str]:
    queries = [question]
    try:
        provider, model = get_llm_router().route(LLMCapability.NORMALIZATION)
        response = await provider.generate(
            LLMRequest(
                model=model,
                temperature=0,
                max_tokens=300,
                messages=[
                    LLMMessage(
                        role="system",
                        content=(
                            "Create semantic search queries for multilingual RAG. "
                            "Return only plain text lines, no numbering, no markdown."
                        ),
                    ),
                    LLMMessage(
                        role="user",
                        content=(
                            "Rewrite this question into up to 4 search queries: original meaning in English, "
                            "Hindi Devanagari, Hinglish/Roman Hindi, and concise keywords. "
                            f"Question: {question}"
                        ),
                    ),
                ],
            )
        )
        queries.extend(line.strip(" -\t") for line in response.content.splitlines())
    except Exception:
        pass
    return _dedupe_texts(queries)[:5]


def _dedupe_texts(values: list[str]) -> list[str]:
    seen = set()
    unique = []
    for value in values:
        normalized = " ".join((value or "").strip().split())
        key = normalized.lower()
        if not normalized or key in seen:
            continue
        seen.add(key)
        unique.append(normalized)
    return unique


def _langchain_memory_to_llm_messages(history: list[BaseMessage]) -> list[LLMMessage]:
    messages: list[LLMMessage] = []
    for message in history:
        if message.type == "human":
            messages.append(LLMMessage(role="user", content=str(message.content)))
        elif message.type == "ai":
            messages.append(LLMMessage(role="assistant", content=str(message.content)))
    return messages


def _stored_message_responses(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from langchain_core.messages import messages_from_dict

    results: list[dict[str, Any]] = []
    for document in documents:
        history = document.get("History")
        payloads: list[Any] = []
        if isinstance(history, str):
            payloads = [json.loads(history)]
        elif isinstance(history, list):
            payloads = history
        elif isinstance(history, dict):
            payloads = [history]
        parsed = messages_from_dict(payloads) if payloads else []
        document_id = str(document.get("_id"))
        for index, message in enumerate(parsed):
            item = _message_response(message)
            item["id"] = document_id if len(parsed) == 1 else f"{document_id}-{index}"
            results.append(item)
    return results


def _message_response(message: BaseMessage) -> dict[str, Any]:
    role = "user" if message.type == "human" else "assistant" if message.type == "ai" else message.type
    return {
        "role": role,
        "content": str(message.content),
    }


def _resolve_pending_option(selection: str, options: list[dict[str, Any]]) -> dict[str, Any] | None:
    return match_option(selection, options)


def _space_options(spaces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "index": index,
            "label": str(space.get("label") or space.get("spaceId") or ""),
            "value": str(space.get("spaceId") or ""),
        }
        for index, space in enumerate(spaces, start=1)
    ]


def _extract_inline_space_selection(question: str) -> str | None:
    patterns = (
        r"\bspace\s+(\d+)\b",
        r"\bworkspace\s+(\d+)\b",
        r"\bproject\s+(\d+)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, question, flags=re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def _remove_inline_space_selection(question: str) -> str:
    cleaned = re.sub(r"\b(?:for|from|in|inside|of)?\s*(?:space|workspace|project)\s+\d+\b", "", question, flags=re.IGNORECASE)
    return " ".join(cleaned.split())


def _looks_like_option_reply(question: str) -> bool:
    normalized = question.strip().lower()
    if not normalized:
        return False
    if normalized.isdigit():
        return True
    return bool(re.fullmatch(r"(?:space|workspace|project)\s+\d+", normalized))


async def _infer_original_question_from_history(selection: str, history: list[BaseMessage]) -> str | None:
    recent_messages = _recent_history_payload(history)
    if not recent_messages:
        return None
    try:
        provider, model = get_llm_router().route(LLMCapability.NORMALIZATION)
        response = await provider.generate_structured(
            StructuredLLMRequest(
                model=model,
                temperature=0,
                max_tokens=250,
                schema_name="SpaceSelectionHistoryResolution",
                messages=[
                    LLMMessage(
                        role="system",
                        content=(
                            "The latest user message is a workspace option selection. "
                            "Read the recent chat history and identify the earlier user request that should resume "
                            "after this workspace is selected. Use general language understanding, not keyword matching. "
                            "Return shouldResume=false if the history does not contain a clear workspace-dependent request. "
                            "The originalQuestion must be a clean English or original-language user request, with any "
                            "inline workspace option phrase removed."
                        ),
                    ),
                    LLMMessage(
                        role="user",
                        content=json.dumps(
                            {
                                "latestSelection": selection,
                                "recentMessages": recent_messages,
                            },
                            ensure_ascii=True,
                        ),
                    ),
                ],
            ),
            SpaceSelectionHistoryResolution,
        )
        if response.shouldResume and response.originalQuestion and response.confidence >= 0.65:
            return _remove_inline_space_selection(response.originalQuestion).strip() or response.originalQuestion
    except Exception:
        pass
    return _last_non_selection_user_request(history)


def _recent_history_payload(history: list[BaseMessage]) -> list[dict[str, str]]:
    payload: list[dict[str, str]] = []
    for message in history[-12:]:
        role = "user" if getattr(message, "type", None) == "human" else "assistant"
        content = str(getattr(message, "content", "") or "").strip()
        if content:
            payload.append({"role": role, "content": content[:1200]})
    return payload


def _last_non_selection_user_request(history: list[BaseMessage]) -> str | None:
    for message in reversed(history):
        if getattr(message, "type", None) != "human":
            continue
        content = str(getattr(message, "content", "") or "").strip()
        if not content or _looks_like_option_reply(content):
            continue
        return _remove_inline_space_selection(content).strip() or content
    return None


def _merge_pending_action(
    existing: dict[str, Any] | None,
    current: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Prefer the newest pending action from this turn. None means clear."""
    if current is not None:
        return current
    return None


def _merge_pending_space_action(
    existing: dict[str, Any] | None,
    current: dict[str, Any] | None,
) -> dict[str, Any] | None:
    return _merge_pending_action(existing, current)


def _sanitize_public_answer(answer: str) -> str:
    lines = strip_tool_call_markup(answer).splitlines()
    cleaned = []
    stop_markers = {
        "source:",
        "sources:",
        "source",
        "sources",
        "evidence:",
        "evidence",
        "context:",
        "context",
        "references:",
        "references",
        "retrieved context:",
        "retrieved context",
    }
    for line in lines:
        stripped = line.strip()
        marker = stripped.strip("*#:- ").lower()
        if marker in stop_markers:
            break
        if _looks_like_raw_context_line(stripped):
            continue
        cleaned.append(line)
    return "\n".join(cleaned).strip()


def _looks_like_raw_context_line(line: str) -> bool:
    lowered = line.lower()
    if " chunk " in lowered and "source " in lowered:
        return True
    if lowered.startswith("* [") or lowered.startswith("- [") or lowered.startswith("["):
        return "source" in lowered or "chunk" in lowered
    if "source " in lowered and "chunk" in lowered:
        return True
    return False


def _session_response(session, *, card: bool = False) -> dict[str, Any]:
    space_id = None if session.spaceId is None else str(session.spaceId)
    if card:
        return {
            "id": str(session.id),
            "title": session.title,
            "spaceId": space_id,
            "messageCount": session.messageCount,
            "updatedAt": session.updatedAt,
        }
    return {
        "id": str(session.id),
        "userId": str(session.userId),
        "spaceId": space_id,
        "meetingId": None if session.meetingId is None else str(session.meetingId),
        "title": session.title,
        "status": session.status,
        "messageCount": session.messageCount,
        "createdAt": session.createdAt,
        "updatedAt": session.updatedAt,
    }
