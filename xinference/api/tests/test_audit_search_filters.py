# CI: linux
# Copyright 2022-2026 XProbe Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
from typing import Any, Dict, List

import pytest

from ..routers.admin import (
    _list_audit_filter_options_from_file,
    _search_audit_from_file,
    search_audit_logs,
)

ENTRIES: List[Dict[str, Any]] = [
    {
        "@timestamp": "2026-08-03T16:24:16.000Z",
        "user": "admin",
        "api_key_name": "robot",
        "model_id": "SenseVoiceSmall",
        "model_name": "SenseVoiceSmall",
        "model_type": "audio",
        "endpoint": "/v1/audio/transcriptions",
        "status": "success",
        "category": "inference",
        "auth_type": "api_key",
        "client_ip": "117.61.88.85",
        "request_id": "0b359038-38eb-4361-ab5a-b82c0472685d",
    },
    {
        "@timestamp": "2026-08-03T16:24:15.000Z",
        "user": "alice",
        "api_key_name": "laptop",
        "model_id": "qwen2.5-instruct-abc123",
        "model_name": "qwen2.5-instruct",
        "model_type": "llm",
        "endpoint": "/v1/chat/completions",
        "status": "error",
        "category": "inference",
        "auth_type": "bearer",
        "client_ip": "10.0.0.7",
        "request_id": "xinf-0b359038-38eb-4361-ab5a-b82c0472685d",
    },
]


async def _search(audit_path, **kwargs) -> Dict[str, Any]:
    params: Dict[str, Any] = dict(
        time_from="",
        time_to="",
        user="",
        api_key_name="",
        model_id="",
        model_name="",
        model_type="",
        category="",
        auth_type="",
        status="",
        client_ip="",
        page_from=0,
        size=50,
    )
    params.update(kwargs)
    resp = await _search_audit_from_file(**params)
    return json.loads(resp.body)


@pytest.fixture
def audit_log(tmp_path, monkeypatch):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    path = log_dir / "audit.log"
    path.write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in ENTRIES) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("xinference.constants.XINFERENCE_LOG_DIR", str(log_dir))
    monkeypatch.delenv("XINFERENCE_ES_URL", raising=False)
    return path


@pytest.mark.asyncio
async def test_no_filter_returns_all(audit_log):
    data = await _search(audit_log)
    assert data["total"] == 2


@pytest.mark.parametrize(
    "field, needle",
    [
        # The exact case reported in the issue: a single-character prefix.
        ("model_id", "S"),
        ("model_name", "S"),
        ("model_id", "SenseVoice"),
        ("model_name", "sensevoicesmall"),  # case-insensitive
        ("model_id", "voice"),  # mid-string substring
        ("user", "adm"),
        ("api_key_name", "rob"),
        ("client_ip", "117.61"),  # IP prefix
    ],
)
@pytest.mark.asyncio
async def test_partial_text_filters_match(audit_log, field, needle):
    """A partial value must surface the matching record instead of nothing.

    Other records may legitimately also match (e.g. a case-insensitive "S"
    also hits the "s" in "qwen2.5-instruct"), so assert on inclusion.
    """
    data = await _search(audit_log, **{field: needle})
    assert data["total"] >= 1, f"{field}={needle!r} should match SenseVoiceSmall"
    assert "SenseVoiceSmall" in [h["model_id"] for h in data["hits"]]


@pytest.mark.asyncio
async def test_exact_value_still_matches(audit_log):
    data = await _search(audit_log, model_id="SenseVoiceSmall")
    assert data["total"] == 1


@pytest.mark.asyncio
async def test_request_id_filter_matches_current_and_legacy_uuid_forms(audit_log):
    data = await _search(audit_log, request_id="0b359038-38eb-4361-ab5a-b82c0472685d")

    assert data["total"] == 2
    assert {item["request_id"] for item in data["hits"]} == {
        "0b359038-38eb-4361-ab5a-b82c0472685d",
        "xinf-0b359038-38eb-4361-ab5a-b82c0472685d",
    }


@pytest.mark.asyncio
async def test_request_id_filter_matches_external_id_exactly(tmp_path, monkeypatch):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    entries = [
        {"@timestamp": "2026-08-03T16:24:16.000Z", "request_id": "external-id"},
        {
            "@timestamp": "2026-08-03T16:24:15.000Z",
            "request_id": "external-id-suffix",
        },
    ]
    (log_dir / "audit.log").write_text(
        "\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr("xinference.constants.XINFERENCE_LOG_DIR", str(log_dir))

    data = await _search(log_dir / "audit.log", request_id="external-id")

    assert data["total"] == 1
    assert data["hits"][0]["request_id"] == "external-id"


@pytest.mark.asyncio
async def test_non_matching_text_filter_returns_nothing(audit_log):
    data = await _search(audit_log, model_id="does-not-exist")
    assert data["total"] == 0
    assert data["hits"] == []


@pytest.mark.asyncio
async def test_text_filters_are_combined_with_and(audit_log):
    data = await _search(audit_log, user="admin", model_id="qwen")
    assert data["total"] == 0


@pytest.mark.asyncio
async def test_enum_filters_remain_exact(audit_log):
    # `llm` must not match via substring against some longer stored value,
    # and the dropdown value is matched case-insensitively.
    assert (await _search(audit_log, model_type="llm"))["total"] == 1
    assert (await _search(audit_log, model_type="LLM"))["total"] == 1
    assert (await _search(audit_log, model_type="l"))["total"] == 0
    assert (await _search(audit_log, status="success"))["total"] == 1
    assert (await _search(audit_log, model_type="llm,audio"))["total"] == 2


@pytest.mark.asyncio
async def test_malformed_entry_does_not_break_search(tmp_path, monkeypatch):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    lines = [
        json.dumps(ENTRIES[0]),
        "not json at all",
        # non-string values previously raised AttributeError -> HTTP 500
        json.dumps({"@timestamp": "2026-08-03T16:00:00.000Z", "status": 500}),
        json.dumps({"@timestamp": "2026-08-03T16:00:00.000Z", "model_id": None}),
        # valid JSON that is not an object: `entry.get(...)` would raise
        "null",
        "[1, 2, 3]",
        '"a bare string"',
        "42",
    ]
    (log_dir / "audit.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr("xinference.constants.XINFERENCE_LOG_DIR", str(log_dir))

    data = await _search(log_dir / "audit.log", model_id="Sense")
    assert data["total"] == 1
    data = await _search(log_dir / "audit.log", status="success")
    assert data["total"] == 1

    # Also exercise the unfiltered path, which reads `@timestamp` off every
    # entry and so trips over non-object lines regardless of any filter.
    data = await _search(log_dir / "audit.log")
    assert [h["model_id"] for h in data["hits"] if h.get("model_id")] == [
        "SenseVoiceSmall"
    ]


@pytest.mark.asyncio
async def test_missing_log_file_returns_empty(tmp_path, monkeypatch):
    monkeypatch.setattr("xinference.constants.XINFERENCE_LOG_DIR", str(tmp_path))
    data = await _search(tmp_path / "audit.log")
    assert data == {"hits": [], "total": 0}


@pytest.mark.asyncio
async def test_es_mode_supports_mixed_audit_index_mappings(monkeypatch):
    """ES mode must support mixed dynamic and explicit string mappings.

    Dynamic mapping creates `text` + `.keyword`, while index templates commonly
    map audit fields directly as `keyword` or `wildcard`. A PIT opened over the
    wildcard index alias can therefore span both mapping shapes.
    """
    captured: Dict[str, Any] = {}

    class _FakeResponse:
        status = 200

        def __init__(self, data):
            self._data = data

        async def json(self):
            return self._data

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    class _FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        def post(self, url, json=None, headers=None, params=None):
            if url.endswith("/_pit"):
                captured["pit_url"] = url
                captured["pit_params"] = params
                return _FakeResponse({"id": "pit-1"})

            captured["body"] = json
            return _FakeResponse(
                {
                    "pit_id": "pit-2",
                    "hits": {"hits": [], "total": {"value": 0}},
                }
            )

        def delete(self, url, json=None, headers=None):
            captured["closed_pit_id"] = json["id"]
            return _FakeResponse({"succeeded": True, "num_freed": 1})

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setenv("XINFERENCE_ES_URL", "http://localhost:9200")
    monkeypatch.setattr(
        "xinference.constants.XINFERENCE_AUDIT_ES_INDEX", "xinference-audit-test-*"
    )
    monkeypatch.setattr("aiohttp.ClientSession", _FakeSession)

    await search_audit_logs(
        model_id="Sense*Voice",
        request_id="0b359038-38eb-4361-ab5a-b82c0472685d",
    )

    assert captured["pit_url"] == ("http://localhost:9200/xinference-audit-test-*/_pit")
    assert captured["pit_params"] == {"keep_alive": "1m"}
    assert captured["closed_pit_id"] == "pit-2"
    clauses = captured["body"]["query"]["bool"]["filter"]
    time_range = clauses[0]["range"]["@timestamp"]
    request_id_candidates = [
        "0b359038-38eb-4361-ab5a-b82c0472685d",
        "xinf-0b359038-38eb-4361-ab5a-b82c0472685d",
    ]
    assert clauses[1] == {
        "bool": {
            "should": [
                {"terms": {"request_id": request_id_candidates}},
                {"terms": {"request_id.keyword": request_id_candidates}},
            ],
            "minimum_should_match": 1,
        }
    }
    assert not time_range["gte"].startswith("now")
    assert not time_range["lte"].startswith("now")
    substring_clauses = [
        clause["bool"]
        for clause in clauses
        if "bool" in clause
        and any("wildcard" in item for item in clause["bool"]["should"])
    ]
    assert len(substring_clauses) == 1
    substring_clause = substring_clauses[0]
    assert substring_clause["minimum_should_match"] == 1

    wildcards = [c["wildcard"] for c in substring_clause["should"]]
    assert [next(iter(clause)) for clause in wildcards] == [
        "model_id",
        "model_id.keyword",
    ]
    for clause in wildcards:
        query = next(iter(clause.values()))
        assert query["case_insensitive"] is True
        # user-typed `*` is escaped rather than treated as a wildcard
        assert query["value"] == r"*Sense\*Voice*"


@pytest.mark.asyncio
async def test_time_range_without_offset_is_read_as_utc(audit_log):
    body = await _search(
        audit_log,
        time_from="2026-08-03T16:24:15.500",
        time_to="2026-08-03T16:25:00",
    )
    assert [hit["user"] for hit in body["hits"]] == ["admin"]


@pytest.mark.asyncio
async def test_time_range_mixes_relative_and_iso_bounds(audit_log):
    body = await _search(audit_log, time_from="2026-08-03T16:24:00", time_to="now")
    assert body["total"] == 2


@pytest.mark.asyncio
async def test_entry_time_without_offset_is_read_as_utc(audit_log):
    audit_log.write_text(
        json.dumps({**ENTRIES[0], "@timestamp": "2026-08-03T16:24:16"}) + "\n",
        encoding="utf-8",
    )
    body = await _search(audit_log, time_from="now-36500d", time_to="now")
    assert body["total"] == 1


@pytest.mark.asyncio
async def test_filter_options_accept_bounds_without_offset(audit_log):
    resp = await _list_audit_filter_options_from_file(
        time_from="2026-08-03T16:24:15.500", time_to="2026-08-03T16:25:00"
    )
    assert json.loads(resp.body)["user"] == ["admin"]
