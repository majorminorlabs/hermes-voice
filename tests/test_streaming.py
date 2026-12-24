"""Streaming replies: sentence chunks, Hermes' own tools, working phrase and errors."""

from __future__ import annotations

from collections.abc import AsyncIterator
import json
from typing import Any

from homeassistant.components import conversation
from homeassistant.components.conversation.chat_log import DATA_CHAT_LOGS
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import chat_session
import pytest
from pytest_homeassistant_custom_component.test_util.aiohttp import AiohttpClientMocker

from custom_components.hermes_voice.cleanup import VoiceChunker
from custom_components.hermes_voice.client import HermesClient, HermesTimeoutError, ToolEvent
from custom_components.hermes_voice.const import (
    CONF_MAX_SPOKEN_CHARS,
    CONF_STREAM,
    CONF_VOICE_CLEANUP,
    CONF_WORKING_PHRASE,
    DEFAULT_FALLBACK_MESSAGE,
    DEFAULT_TIMEOUT_MESSAGE,
    DEFAULT_WORKING_PHRASE,
)

from .conftest import BASE, MODELS, make_entry, reply

AGENT = "conversation.voice_spike"
CHAT = f"{BASE}/chat/completions"
SSE = {"Content-Type": "text/event-stream"}


def chunk(content: str | None = None, finish: str | None = None, **extra: Any) -> str:
    delta = {"content": content} if content is not None else {}
    body = {
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    body.update(extra)
    return f"data: {json.dumps(body)}\n\n"


def tool(call_id: str, status: str, name: str = "web_search", label: str = "weather Dallas") -> str:
    data = {"tool": name, "toolCallId": call_id, "status": status, "label": label}
    return f"event: hermes.tool.progress\ndata: {json.dumps(data)}\n\n"


def stream(*frames: str) -> str:
    return (
        chunk().replace('"delta": {}', '"delta": {"role": "assistant"}')
        + ": keepalive\n\n"
        + "".join(frames)
        + ("data: [DONE]\n\n")
    )


async def _setup(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker, options: dict[str, Any] | None = None
):
    aioclient_mock.get(f"{BASE}/models", json=MODELS)
    entry = make_entry(options)
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


async def _say(hass: HomeAssistant, text: str = "hi") -> conversation.ConversationResult:
    return await conversation.async_converse(hass, text, None, Context(user_id="u"), agent_id=AGENT)


def _speech(result: conversation.ConversationResult) -> str:
    # Sentences are separated by blank lines for Piper (see test_sentences_end_with_blank_line).
    return " ".join(result.response.speech["plain"]["speech"].split())


def _log(hass: HomeAssistant, result: conversation.ConversationResult) -> list[Any]:
    return hass.data[DATA_CHAT_LOGS][result.conversation_id].content


def _assistant_text(hass: HomeAssistant, result: conversation.ConversationResult) -> str:
    return " ".join(
        " ".join((c.content or "").split())
        for c in _log(hass, result)
        if isinstance(c, conversation.AssistantContent) and c.content
    )


async def test_entity_supports_streaming(hass: HomeAssistant, aioclient_mock: AiohttpClientMocker) -> None:
    """On by default, off with the option."""
    entry = await _setup(hass, aioclient_mock)
    ent = hass.data["entity_components"]["conversation"].get_entity(AGENT)
    assert ent.supports_streaming is True
    hass.config_entries.async_update_entry(entry, options={**entry.options, CONF_STREAM: False})
    await hass.async_block_till_done()
    ent = hass.data["entity_components"]["conversation"].get_entity(AGENT)
    assert ent.supports_streaming is False


async def test_stream_in_sentences_cleaned(hass: HomeAssistant, aioclient_mock: AiohttpClientMocker) -> None:
    """Deltas split mid-word are joined; markdown is cleaned per sentence."""
    await _setup(hass, aioclient_mock)
    aioclient_mock.post(
        CHAT,
        text=stream(
            chunk("It is **sun"),
            chunk("ny** in Dal"),
            chunk("las. See https://x.test/a "),
            chunk("now."),
            chunk(finish="stop"),
        ),
        headers=SSE,
    )
    result = await _say(hass)
    assert _speech(result) == "It is sunny in Dallas. See link now."
    body = aioclient_mock.mock_calls[-1][2]
    assert body["stream"] is True


async def test_working_phrase_before_tool(hass: HomeAssistant, aioclient_mock: AiohttpClientMocker) -> None:
    """A tool before any text: the working phrase is said, the tool is logged as external."""
    await _setup(hass, aioclient_mock)
    aioclient_mock.post(
        CHAT,
        text=stream(
            tool("c1", "running"),
            tool("c1", "completed"),
            chunk("Seventy two and sunny."),
            chunk(finish="stop"),
        ),
        headers=SSE,
    )
    result = await _say(hass)
    assert _speech(result) == "Seventy two and sunny."  # the final message
    assert _assistant_text(hass, result) == f"{DEFAULT_WORKING_PHRASE} Seventy two and sunny."
    log = _log(hass, result)
    calls = [c for c in log if isinstance(c, conversation.AssistantContent) and c.tool_calls]
    assert len(calls) == 1
    assert calls[0].content.strip() == DEFAULT_WORKING_PHRASE
    assert calls[0].tool_calls[0].external is True
    assert calls[0].tool_calls[0].tool_name == "web_search"
    results = [c for c in log if isinstance(c, conversation.ToolResultContent)]
    assert [r.tool_call_id for r in results] == ["c1"]


async def test_no_working_phrase_when_hermes_spoke(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    """Hermes' own "let me check" replaces the working phrase; a partial sentence is flushed first."""
    await _setup(hass, aioclient_mock)
    aioclient_mock.post(
        CHAT,
        text=stream(
            chunk("Let me check"),
            tool("c1", "running"),
            tool("c1", "completed"),
            tool("c2", "running"),
            tool("c2", "completed"),
            chunk("Done."),
            chunk(finish="stop"),
        ),
        headers=SSE,
    )
    result = await _say(hass)
    assert _assistant_text(hass, result) == "Let me check Done."
    assert DEFAULT_WORKING_PHRASE not in _assistant_text(hass, result)
    assert len([c for c in _log(hass, result) if isinstance(c, conversation.ToolResultContent)]) == 2


async def test_working_phrase_off(hass: HomeAssistant, aioclient_mock: AiohttpClientMocker) -> None:
    """An empty working phrase says nothing extra."""
    await _setup(hass, aioclient_mock, {CONF_WORKING_PHRASE: ""})
    aioclient_mock.post(
        CHAT,
        text=stream(tool("c1", "running"), tool("c1", "completed"), chunk("Hi."), chunk(finish="stop")),
        headers=SSE,
    )
    assert _assistant_text(hass, await _say(hass)) == "Hi."


STREAM_ERRORS = {
    "failed_run": stream(chunk(finish="error", hermes={"failed": True, "error": "boom"})),
    "rate_limited": stream(chunk(finish="error", error={"message": "HTTP 429 usage limit"})),
    "length_without_text": stream(chunk(finish="length")),
    "no_text": stream(chunk(finish="stop")),
    "tool_then_nothing": stream(tool("c1", "running"), tool("c1", "completed"), chunk(finish="stop")),
    "provider_auth_text": stream(
        chunk("Provider authentication failed: No Codex credentials stored. Run hermes auth add boom"),
        chunk(finish="stop"),
    ),
}


@pytest.mark.parametrize("case", list(STREAM_ERRORS))
async def test_stream_errors_speak_fallback(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker, case: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A failed or empty stream ends with the fallback message."""
    await _setup(hass, aioclient_mock)
    aioclient_mock.post(CHAT, text=STREAM_ERRORS[case], headers=SSE)
    result = await _say(hass)
    assert _speech(result) == DEFAULT_FALLBACK_MESSAGE
    assert "boom" not in _assistant_text(hass, result)


async def test_tool_then_nothing_follows_working_phrase(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    """A tool with no following text keeps the working phrase and still speaks the fallback."""
    await _setup(hass, aioclient_mock)
    aioclient_mock.post(
        CHAT,
        text=stream(tool("c1", "running"), tool("c1", "completed"), chunk(finish="stop")),
        headers=SSE,
    )
    result = await _say(hass)
    assert _speech(result) == DEFAULT_FALLBACK_MESSAGE
    assert _assistant_text(hass, result) == f"{DEFAULT_WORKING_PHRASE} {DEFAULT_FALLBACK_MESSAGE}"


async def test_error_after_text_keeps_text(hass: HomeAssistant, aioclient_mock: AiohttpClientMocker) -> None:
    """What was already said stays; the fallback follows."""
    await _setup(hass, aioclient_mock)
    aioclient_mock.post(
        CHAT,
        text=stream(chunk("Checking now. "), chunk(finish="error", hermes={"failed": True})),
        headers=SSE,
    )
    assert _assistant_text(hass, await _say(hass)) == f"Checking now. {DEFAULT_FALLBACK_MESSAGE}"


async def test_timeout_while_waiting_for_tool(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mid-stream timeout gives Assist useful speech even if a Hermes tool was in flight."""
    await _setup(hass, aioclient_mock)

    async def timed_out_stream(_self: HermesClient, **_request: Any) -> AsyncIterator[ToolEvent]:
        yield ToolEvent(tool_call_id="c1", tool="web_search", label="weather Dallas", running=True)
        raise HermesTimeoutError("test timeout during tool")

    monkeypatch.setattr(HermesClient, "async_chat_stream", timed_out_stream)
    result = await _say(hass)
    assert _speech(result).endswith(DEFAULT_TIMEOUT_MESSAGE)
    assert DEFAULT_WORKING_PHRASE in _assistant_text(hass, result)
    assert DEFAULT_FALLBACK_MESSAGE not in _assistant_text(hass, result)


async def test_length_after_text_keeps_text(hass: HomeAssistant, aioclient_mock: AiohttpClientMocker) -> None:
    """A reply cut off by max tokens keeps the text already spoken; no fallback."""
    await _setup(hass, aioclient_mock)
    aioclient_mock.post(
        CHAT,
        text=stream(chunk("Checking now. "), chunk(finish="length")),
        headers=SSE,
    )
    assert _assistant_text(hass, await _say(hass)) == "Checking now."


async def test_malformed_frame_falls_back(hass: HomeAssistant, aioclient_mock: AiohttpClientMocker) -> None:
    """A stream frame whose choices is not a list: fallback, not a crash."""
    await _setup(hass, aioclient_mock)
    aioclient_mock.post(
        CHAT,
        text=stream(
            'data: {"choices": {"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}}\n\n'
        ),
        headers=SSE,
    )
    assert _speech(await _say(hass)) == DEFAULT_FALLBACK_MESSAGE


async def test_content_parts_streamed(hass: HomeAssistant, aioclient_mock: AiohttpClientMocker) -> None:
    """A streamed delta whose content is a list of parts is spoken."""
    await _setup(hass, aioclient_mock)
    aioclient_mock.post(
        CHAT,
        text=stream(
            chunk(
                [
                    {"type": "text", "text": "It is sunny"},
                    {"type": "text", "text": " in Dallas."},
                ]
            ),
            chunk(finish="stop"),
        ),
        headers=SSE,
    )
    assert _speech(await _say(hass)) == "It is sunny in Dallas."


async def test_stream_option_off_uses_json(hass: HomeAssistant, aioclient_mock: AiohttpClientMocker) -> None:
    """With streaming off the request asks for one JSON reply."""
    await _setup(hass, aioclient_mock, {CONF_STREAM: False})
    aioclient_mock.post(CHAT, json=reply("Plain."))
    assert _speech(await _say(hass)) == "Plain."
    assert aioclient_mock.mock_calls[-1][2]["stream"] is False


async def test_cleanup_off_passes_raw(hass: HomeAssistant, aioclient_mock: AiohttpClientMocker) -> None:
    """With cleanup off, streamed text is passed on as is."""
    await _setup(hass, aioclient_mock, {CONF_VOICE_CLEANUP: False})
    aioclient_mock.post(CHAT, text=stream(chunk("**a**"), chunk(" b"), chunk(finish="stop")), headers=SSE)
    assert _speech(await _say(hass)) == "**a** b"


def test_chunker_sentences_and_code() -> None:
    """Sentences come out whole; an open code fence is held back and then dropped."""
    c = VoiceChunker(cleanup=True)
    assert c.feed("Version 3.5 is") == ""
    assert c.feed(" out. Next") == "Version 3.5 is out."
    assert c.feed(" run ```ls -la. now") == ""
    assert c.feed(" ok``` then. ") == "Next run then."
    assert c.flush() == ""
    assert c.feed("## Steps\n\n- one\n- two") == "Steps."
    assert c.flush() == "one. two"


@pytest.mark.parametrize("sentences", [False, True])
@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (["```python\n# لماذا؟ ", "هذا كود\n```\n", "الجواب هنا."], "الجواب هنا."),
        (
            ["[هل تعلم؟ ", "اقرأ المزيد](https://example.org/a) ", "الجواب هنا."],
            "هل تعلم؟ اقرأ المزيد الجواب هنا.",
        ),
    ],
)
def test_chunker_keeps_markdown_intact(chunks: list[str], expected: str, sentences: bool) -> None:
    c = VoiceChunker(cleanup=True, sentences=sentences)
    assert c.feed("قبل ذلك. " + chunks[0]) == "قبل ذلك."
    pieces = [c.feed(chunk) for chunk in chunks[1:]] + [c.flush()]
    assert " ".join(filter(None, pieces)) == expected


async def test_sentences_end_with_blank_line(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    """Each spoken sentence ends with a blank line, so Piper speaks it at once instead of waiting for the next."""
    await _setup(hass, aioclient_mock)
    aioclient_mock.post(CHAT, text=stream(chunk("One. "), chunk("Two."), chunk(finish="stop")), headers=SSE)
    result = await _say(hass)
    texts = [
        c.content for c in _log(hass, result) if isinstance(c, conversation.AssistantContent) and c.content
    ]
    assert "".join(texts) == "One.\n\nTwo.\n\n"


async def test_name_swap_option(hass: HomeAssistant, aioclient_mock: AiohttpClientMocker) -> None:
    """Spoken replies avoid the assistant's name by default; the option turns that off."""
    entry = await _setup(hass, aioclient_mock)
    aioclient_mock.post(CHAT, text=stream(chunk("Hermes is ready. "), chunk(finish="stop")), headers=SSE)
    assert _speech(await _say(hass)) == "The agent is ready."
    hass.config_entries.async_update_entry(entry, options={**entry.options, "avoid_name": False})
    await hass.async_block_till_done()
    assert _speech(await _say(hass)) == "Hermes is ready."


@pytest.mark.parametrize("cleanup", [True, False])
async def test_spoken_limit_live(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker, cleanup: bool
) -> None:
    """Assist hears the crossing sentence, while the log gets even later frames."""
    await _setup(hass, aioclient_mock, {CONF_MAX_SPOKEN_CHARS: 10, CONF_VOICE_CLEANUP: cleanup})
    aioclient_mock.post(
        CHAT,
        text=stream(
            chunk("First. Sec"), chunk("ond sentence! Third. Fourth. "), chunk("Last."), chunk(finish="stop")
        ),
        headers=SSE,
    )
    heard = []

    def listener(log: conversation.ChatLog, delta: dict) -> None:
        if "content" in delta:
            heard.append(delta["content"])

    with (
        chat_session.async_get_chat_session(hass) as session,
        conversation.async_get_chat_log(hass, session, chat_log_delta_listener=listener) as log,
    ):
        result = await conversation.async_converse(
            hass, "hi", session.conversation_id, Context(user_id="u"), agent_id=AGENT
        )
        assert log.delta_listener is listener
    assert heard == ["First.\n\n", "Second sentence!\n\nThat is all for now.\n\n"]
    assert _speech(result) == "First. Second sentence! That is all for now."
    assert _assistant_text(hass, result) == "First. Second sentence! Third. Fourth. Last."


@pytest.mark.parametrize(("limit", "expected"), [(6, "First. That is all for now."), (7, "First. Second.")])
async def test_spoken_limit_without_stream(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker, limit: int, expected: str
) -> None:
    await _setup(hass, aioclient_mock, {CONF_STREAM: False, CONF_MAX_SPOKEN_CHARS: limit})
    aioclient_mock.post(CHAT, json=reply("First. Second."))
    result = await _say(hass)
    assert _speech(result) == expected
    assert _assistant_text(hass, result) == "First. Second."


@pytest.mark.parametrize("answer", ["", "Answer. More."])
async def test_tiny_limit_after_tool(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker, answer: str
) -> None:
    await _setup(hass, aioclient_mock, {CONF_MAX_SPOKEN_CHARS: 1, "fallback_message": "Offline. Try again."})
    aioclient_mock.post(
        CHAT,
        text=stream(tool("c1", "running"), tool("c1", "completed"), chunk(answer), chunk(finish="stop")),
        headers=SSE,
    )
    result = await _say(hass)
    assert _speech(result) == ("Answer. That is all for now." if answer else "Offline. Try again.")


async def test_limit_survives_tool_boundary(hass: HomeAssistant, aioclient_mock: AiohttpClientMocker) -> None:
    await _setup(hass, aioclient_mock, {CONF_MAX_SPOKEN_CHARS: 1})
    aioclient_mock.post(
        CHAT,
        text=stream(
            chunk("First. More."),
            tool("c1", "running"),
            tool("c1", "completed"),
            chunk("Last."),
            chunk(finish="stop"),
        ),
        headers=SSE,
    )
    result = await _say(hass)
    assert _speech(result) == "First. That is all for now."
    assert _assistant_text(hass, result) == "First. More. Last."
