import asyncio
import json
from collections.abc import AsyncIterator

import httpx
import pytest
from pydantic import ValidationError

from veyra.llm import ModelConfig, ModelError, analyze

_EVIDENCE = [{"evidence_id": "EV-001", "classification": "Observation mentions EV-010"}]


def _draft(disposition: str = "corroborated", ids: tuple[str, ...] = ("EV-001",)) -> str:
    return json.dumps(
        {"disposition": disposition, "evidence_ids": ids, "summary": "A defensive draft."}
    )


def _ollama_response(content: str, **message_fields: object) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "done": True,
            "done_reason": "stop",
            "message": {"role": "assistant", "content": content, **message_fields},
        },
    )


def _unexpected_request(request: httpx.Request) -> httpx.Response:
    pytest.fail("A request was sent despite invalid input")


def test_ollama_default_chat_cites_exact_evidence() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "http://127.0.0.1:11434/api/chat"
        assert request.headers["content-type"] == "application/json"
        payload = json.loads(request.content)
        assert payload["model"] == "qwen3:8b"
        assert payload["stream"] is False
        assert "tools" not in payload
        assert payload["options"]["num_ctx"] > payload["options"]["num_predict"] > 0
        schema = payload["format"]
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == {"disposition", "evidence_ids", "summary"}
        assert json.loads(payload["messages"][1]["content"]) == _EVIDENCE
        return _ollama_response(_draft())

    draft = analyze(ModelConfig(), evidence=_EVIDENCE, transport=httpx.MockTransport(handle))

    assert draft.disposition == "corroborated"
    assert draft.evidence_ids == ["EV-001"]
    assert draft.summary == "A defensive draft."


def test_configured_budget_reaches_the_loopback_server() -> None:
    config = ModelConfig(context_length=4096, max_output_tokens=256, temperature=0.2)

    def handle(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["options"] == {
            "num_ctx": 4096, "num_predict": 256, "temperature": 0.2,
        }
        return _ollama_response(_draft())

    analyze(config, evidence=_EVIDENCE, transport=httpx.MockTransport(handle))


def test_openai_compatible_chat_over_ipv6_can_return_insufficient_evidence() -> None:
    config = ModelConfig(provider="openai", base_url="http://[::1]:8080/", model="local-gguf")

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "http://[::1]:8080/v1/chat/completions"
        assert "authorization" not in request.headers
        payload = json.loads(request.content)
        assert payload["model"] == "local-gguf"
        assert payload["stream"] is False
        assert "tools" not in payload
        assert payload["max_tokens"] > 0
        fmt = payload["response_format"]
        assert fmt["type"] == "json_schema"
        assert fmt["json_schema"]["strict"] is True
        assert set(fmt["json_schema"]["schema"]["properties"]["disposition"]["enum"]) == {
            "corroborated",
            "suspected",
            "insufficient_evidence",
            "false_positive",
        }
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": _draft("insufficient_evidence", ()),
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    draft = analyze(config, evidence=[], transport=httpx.MockTransport(handle))

    assert draft.disposition == "insufficient_evidence"
    assert draft.evidence_ids == []


@pytest.mark.parametrize(
    ("disposition", "citation"),
    [
        ("corroborated", "EV-010"),  # Present in text, not an evidence ID.
        ("suspected", "ev-001"),
        ("false_positive", "EV-001 "),
        ("insufficient_evidence", "unrelated-private-id"),
    ],
)
def test_rejects_out_of_scope_citations(disposition: str, citation: str) -> None:
    transport = httpx.MockTransport(
        lambda request: _ollama_response(_draft(disposition, ("EV-001", citation)))
    )

    with pytest.raises(ModelError, match="outside the supplied evidence") as error:
        analyze(ModelConfig(), evidence=_EVIDENCE, transport=transport)

    assert citation not in str(error.value)


@pytest.mark.parametrize("disposition", ["corroborated", "suspected", "false_positive"])
def test_requires_citations_for_substantive_conclusions(disposition: str) -> None:
    transport = httpx.MockTransport(lambda request: _ollama_response(_draft(disposition, ())))
    with pytest.raises(ModelError, match="did not cite evidence"):
        analyze(ModelConfig(), evidence=_EVIDENCE, transport=transport)


@pytest.mark.parametrize(
    "base_url",
    [
        "https://127.0.0.1:11434",
        "http://localhost:11434",
        "http://127.0.0.2",
        "http://127.1",
        "http://2130706433",
        "http://[::ffff:127.0.0.1]",
        "http://[0:0:0:0:0:0:0:1]",
        "http://127.0.0.1.example.invalid",
        "http://127.0.0.1@not-local.example.invalid",
        "http://alice:private-password@127.0.0.1",
        "http://@127.0.0.1",
        "http://127.0.0.1:0",
        "http://127.0.0.1:65536",
        "http://127.0.0.1/path",
        "http://127.0.0.1?",
        "http://127.0.0.1/#",
        "http://127.0.0.1\n",
    ],
)
def test_rejects_nonliteral_or_nonorigin_urls_without_echoing_credentials(base_url: str) -> None:
    with pytest.raises(ValidationError, match="loopback HTTP") as error:
        ModelConfig(base_url=base_url)

    assert "private-password" not in str(error.value)


def test_url_policy_is_revalidated_before_sending_evidence() -> None:
    unsafe_config = ModelConfig().model_copy(update={"base_url": "http://example.invalid"})

    with pytest.raises(ModelError, match="loopback HTTP"):
        analyze(
            unsafe_config, evidence=_EVIDENCE, transport=httpx.MockTransport(_unexpected_request)
        )


def test_rejects_a_known_ollama_cloud_model() -> None:
    with pytest.raises(ValidationError, match="not a cloud model"):
        ModelConfig(model="gpt-oss:120b-cloud")


def test_rejects_redirect_without_contacting_redirect_target() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        return httpx.Response(
            307, headers={"Location": "http://example.invalid/private-location"}
        )

    with pytest.raises(ModelError, match="redirected") as error:
        analyze(ModelConfig(), evidence=_EVIDENCE, transport=httpx.MockTransport(handle))

    assert "private-location" not in str(error.value)


@pytest.mark.parametrize(
    ("text", "error_message"),
    [("🛡" * 2_000, "context budget"), ('"' * 3_200, "request exceeds the size limit")],
)
def test_rejects_oversized_context_and_wire_requests(text: str, error_message: str) -> None:
    evidence = [{"evidence_id": "EV-001", "classification": text}]
    with pytest.raises(ModelError, match=error_message):
        analyze(
            ModelConfig(), evidence=evidence, transport=httpx.MockTransport(_unexpected_request)
        )


def test_rejects_ambiguous_evidence_ids_before_sending_evidence() -> None:
    evidence = [*_EVIDENCE, {"evidence_id": "EV-001", "classification": "Different record"}]
    with pytest.raises(ModelError, match="unique"):
        analyze(
            ModelConfig(), evidence=evidence, transport=httpx.MockTransport(_unexpected_request)
        )


def test_stops_reading_oversized_streamed_response() -> None:
    class OversizedBody(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            page = b" " * 4096
            for _ in range(32):
                yield page
            pytest.fail("Read past the response size limit")

    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=OversizedBody()))
    with pytest.raises(ModelError, match="response exceeded the size limit"):
        analyze(ModelConfig(), evidence=_EVIDENCE, transport=transport)


def test_total_timeout_covers_waiting_for_response_headers() -> None:

    async def never_responds(request: httpx.Request) -> httpx.Response:
        await asyncio.Event().wait()
        pytest.fail("Transport was not cancelled by the deadline")

    with pytest.raises(ModelError, match="timed out"):
        analyze(
            ModelConfig(timeout=0.01), evidence=_EVIDENCE,
            transport=httpx.MockTransport(never_responds),
        )


def test_rejects_tool_requests_even_when_content_looks_valid() -> None:
    transport = httpx.MockTransport(
        lambda request: _ollama_response(
            _draft(), tool_calls=[{"function": {"name": "private-tool-name", "arguments": {}}}]
        )
    )
    with pytest.raises(ModelError, match="requested a tool") as error:
        analyze(ModelConfig(), evidence=_EVIDENCE, transport=transport)

    assert "private-tool-name" not in str(error.value)


def test_rejects_completion_cut_off_by_the_generation_limit() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": _draft()}, "finish_reason": "length"}],
            },
        )
    )
    with pytest.raises(ModelError, match="output token limit"):
        analyze(ModelConfig(provider="openai"), evidence=_EVIDENCE, transport=transport)


@pytest.mark.parametrize(
    ("content", "error_message"),
    [
        ('{"disposition": "corroborated", "summary": "secret"', "not valid JSON"),
        (
            (
                '{"disposition":"corroborated","evidence_ids":["EV-001"],'
                '"summary":"secret","summary":"duplicate"}'
            ),
            "not valid JSON",
        ),
        (
            '{"disposition":"corroborated","evidence_ids":"EV-001","summary":"secret"}',
            "required schema",
        ),
        (
            r'{"disposition":"corroborated","evidence_ids":["EV-001"],"summary":"secret\ud800"}',
            "required schema",
        ),
    ],
)
def test_rejects_invalid_drafts_without_echoing_model_response(
    content: str, error_message: str
) -> None:
    transport = httpx.MockTransport(lambda request: _ollama_response(content))
    with pytest.raises(ModelError, match=error_message) as error:
        analyze(ModelConfig(), evidence=_EVIDENCE, transport=transport)

    assert "secret" not in str(error.value)


def test_reports_backend_error_without_leaking_server_body() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(404, json={"error": "private server detail"})
    )
    with pytest.raises(ModelError, match="HTTP 404.*installed model") as error:
        analyze(ModelConfig(), evidence=_EVIDENCE, transport=transport)

    assert "private server detail" not in str(error.value)
