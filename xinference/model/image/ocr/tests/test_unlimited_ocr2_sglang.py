# CI: linux

import base64
import io
import json
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import islice
from threading import Barrier, Event, Thread
from types import ModuleType, SimpleNamespace

import httpx
import pytest
from PIL import Image

from .....core.exceptions import InvalidModelRequestError
from ....llm.sglang import runtime as runtime_utils
from .. import sglang as adapter
from ..sglang import SGLangUnlimitedOCR2Model

OCR_TEXT = "<PAGE><BLOCK>Invoice 12345<PAGE><BLOCK>Total 90"


@pytest.fixture
def sglang_module(monkeypatch, tmp_path):
    sglang = ModuleType("sglang")
    sglang.__version__ = "1.0.0"
    monkeypatch.setitem(sys.modules, "sglang", sglang)
    monkeypatch.setenv("SGLANG_JIT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(runtime_utils, "XINFERENCE_HOME", str(tmp_path))
    monkeypatch.setattr(
        adapter, "get_model_python_version", lambda *args, **kwargs: (3, 12)
    )
    return sglang


@pytest.fixture
def fake_sglang(monkeypatch, sglang_module):
    calls = {
        "requests": [],
        "response": {"choices": [{"message": {"content": f"  {OCR_TEXT}  "}}]},
    }

    class Runtime:
        url = "http://127.0.0.1:33333"

        def __init__(self, **config):
            calls["config"] = config
            self.server_args = SimpleNamespace(
                served_model_name=config["served_model_name"],
                api_key=config.get("api_key"),
                port=calls.get("runtime_port", config["port"]),
            )

        def shutdown(self):
            calls["shutdown"] = calls.get("shutdown", 0) + 1

    def respond(request):
        payload = json.loads(request.content)
        calls["requests"].append((request, payload))
        return httpx.Response(calls.get("status", 200), json=calls["response"])

    client = httpx.Client
    monkeypatch.setattr(
        adapter.httpx,
        "Client",
        lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs),
    )
    sglang_module.Runtime = Runtime

    return calls


@pytest.fixture
def model(fake_sglang):
    adapter = SGLangUnlimitedOCR2Model("ocr-test", device="cuda")
    yield adapter
    adapter.stop()


def test_sglang_unlimited_ocr2_load_and_stop(fake_sglang):
    model = SGLangUnlimitedOCR2Model(
        "ocr-test",
        "/models/unlimited-ocr2",
        device="cuda",
        model_spec=SimpleNamespace(model_ability=["ocr"], is_builtin=True),
        cpu_offload=True,
        torch_dtype="bfloat16",
        mem_fraction_static=0.6,
    )
    try:
        model.load()
        config = fake_sglang["config"]
        assert config["model_path"] == "/models/unlimited-ocr2"
        assert config["host"] == "127.0.0.1"
        assert config["chat_template"] == "unlimited-ocr"
        assert config["served_model_name"] == "ocr-test"
        assert config["uocr_max_page_tokens"] == 20000
        assert config["trust_remote_code"] is True
        assert config["mem_fraction_static"] == 0.6
        assert not {"torch_dtype", "cpu_offload"} & config.keys()
    finally:
        model.stop()
    model.stop()
    assert fake_sglang["shutdown"] == 1
    assert model._model is None


@pytest.fixture
def available_sglang_port():
    for _ in range(30):
        port = runtime_utils.get_next_port()
        if port < 40000:
            return port
    pytest.fail("No free SGLang port in the test range")


def test_sglang_unlimited_ocr2_preserves_explicit_port(
    fake_sglang, available_sglang_port
):
    port = available_sglang_port
    model = SGLangUnlimitedOCR2Model("ocr-test", device="cuda", port=port)
    try:
        model.load()
        assert fake_sglang["config"]["port"] == port
    finally:
        model.stop()


@pytest.mark.parametrize("port", [40000, 0, True, "32000", 32000.0])
def test_sglang_unlimited_ocr2_rejects_invalid_explicit_port(fake_sglang, port):
    model = SGLangUnlimitedOCR2Model("ocr-test", device="cuda", port=port)
    try:
        with pytest.raises(
            ValueError, match="SGLang port must be an integer between 1 and 39999"
        ):
            model.load()
        assert "config" not in fake_sglang
    finally:
        model.stop()


def test_sglang_unlimited_ocr2_rejects_bound_explicit_port(
    fake_sglang, available_sglang_port
):
    port = available_sglang_port
    model = SGLangUnlimitedOCR2Model("ocr-test", device="cuda", port=port)
    try:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", port))
            listener.listen()
            with pytest.raises(ValueError, match=f"SGLang port {port} is unavailable"):
                model.load()
        assert "config" not in fake_sglang
    finally:
        model.stop()


def test_sglang_unlimited_ocr2_rejects_explicit_port_during_other_replica_startup(
    sglang_module, available_sglang_port
):
    port = available_sglang_port
    started, ready = Event(), Event()
    runtime_calls = []

    class Runtime:
        def __init__(self, *, port, served_model_name, **config):
            self.server_args = SimpleNamespace(port=port)
            runtime_calls.append((served_model_name, port))
            if served_model_name == "ocr-replica-0":
                started.set()
                assert ready.wait(timeout=10)

        def shutdown(self):
            pass

    sglang_module.Runtime = Runtime
    owner = SGLangUnlimitedOCR2Model("ocr-replica-0", device="cuda", port=port)
    contender = SGLangUnlimitedOCR2Model("ocr-replica-1", device="cuda", port=port)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            launched = executor.submit(owner.load)
            try:
                assert started.wait(timeout=10)
                rejected = executor.submit(contender.load)
                with pytest.raises(
                    ValueError,
                    match=f"SGLang port {port} is already reserved by another replica",
                ):
                    rejected.result(timeout=5)
            finally:
                ready.set()
            launched.result(timeout=5)
        assert runtime_calls == [("ocr-replica-0", port)]
    finally:
        owner.stop()
        contender.stop()


def test_sglang_unlimited_ocr2_stops_runtime_that_changes_reserved_port(
    fake_sglang, available_sglang_port
):
    port = available_sglang_port
    fake_sglang["runtime_port"] = port + 1
    model = SGLangUnlimitedOCR2Model("ocr-test", device="cuda", port=port)
    try:
        with pytest.raises(
            ValueError, match=f"SGLang Runtime did not bind to the reserved port {port}"
        ):
            model.load()
        assert fake_sglang["shutdown"] == 1
        assert model._model is None
    finally:
        model.stop()


def test_sglang_unlimited_ocr2_concurrent_replicas_use_their_own_servers(
    monkeypatch, sglang_module
):
    candidates = (runtime_utils.get_next_port() for _ in range(30))
    default_port, retry_port = islice((port for port in candidates if port < 40000), 2)
    # Model two workers selecting the same free candidate before either binds.
    ports = iter((default_port, default_port, retry_port))
    monkeypatch.setattr(runtime_utils, "get_next_port", lambda: next(ports))
    selected_ports = Barrier(2)

    class Runtime:
        def __init__(self, *, host, served_model_name, port=default_port, **config):
            self.server_args = SimpleNamespace(
                served_model_name=served_model_name, api_key=None, port=port
            )

            class Handler(BaseHTTPRequestHandler):
                def reply(self, body):
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps(body).encode())

                def do_GET(self):
                    assert self.path == "/health_generate"
                    self.reply(served_model_name)

                def do_POST(self):
                    assert self.path == "/v1/chat/completions"
                    request = json.loads(
                        self.rfile.read(int(self.headers["Content-Length"]))
                    )
                    assert request["model"] == served_model_name
                    self.reply(
                        {"choices": [{"message": {"content": served_model_name}}]}
                    )

            selected_ports.wait(timeout=10)
            self.server = ThreadingHTTPServer((host, port), Handler)
            self.url = f"http://{host}:{port}"
            self.thread = Thread(target=self.server.serve_forever, daemon=True)
            self.thread.start()
            try:
                response = httpx.get(
                    f"{self.url}/health_generate", trust_env=False, timeout=5
                )
                response.raise_for_status()
                assert response.json() == served_model_name
            except Exception:
                self.shutdown()
                raise

        def shutdown(self):
            self.server.shutdown()
            self.server.server_close()
            self.thread.join(timeout=5)

    sglang_module.Runtime = Runtime
    models = [
        SGLangUnlimitedOCR2Model(uid, device="cuda")
        for uid in ("ocr-replica-0", "ocr-replica-1")
    ]

    def ocr(replica):
        with Image.new("RGB", (8, 8)) as image:
            return replica.ocr(image)

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            assert list(executor.map(ocr, models)) == ["ocr-replica-0", "ocr-replica-1"]
        assert models[0]._model.url != models[1]._model.url
    finally:
        for replica in models:
            replica.stop()


@pytest.mark.parametrize("multi_page", [False, True])
def test_sglang_unlimited_ocr2_document_request(fake_sglang, tmp_path, multi_page):
    api_key = "test-key" if multi_page else None
    model = SGLangUnlimitedOCR2Model("ocr-test", device="cuda", api_key=api_key)
    first_page = Image.new("RGBA", (16, 8))
    second_page = Image.new("L", (8, 16))
    pages = [first_page, second_page] if multi_page else first_page
    save_dir = tmp_path / "client-output"
    try:
        result = model.ocr(
            pages,
            prompt="<image>\nFree OCR.",
            skip_special_tokens=True,
            save_results=True,
            save_dir=str(save_dir),
        )
        assert result == OCR_TEXT
        assert not save_dir.exists()
        ((request, payload),) = fake_sglang["requests"]
        assert str(request.url) == "http://127.0.0.1:33333/v1/chat/completions"
        assert request.headers.get("authorization") == (
            "Bearer test-key" if multi_page else None
        )
        assert payload["model"] == "ocr-test"
        assert payload["images_config"] == {
            "image_mode": "base" if multi_page else "gundam"
        }
        count = 2 if multi_page else 1
        assert payload["max_completion_tokens"] == 8192 * count
        assert payload["temperature"] == 0.0
        assert payload["skip_special_tokens"] is False
        assert "save_dir" not in payload
        assert "save_results" not in payload
        (message,) = payload["messages"]
        assert message["role"] == "user"
        *images, prompt = message["content"]
        assert len(images) == count
        assert prompt == {
            "type": "text",
            "text": "<PAGE><image>" * count + "Multi page parsing.",
        }
        expected_sizes = [(16, 8), (8, 16)] if multi_page else [(16, 8)]
        for item, size in zip(images, expected_sizes):
            assert item["type"] == "image_url"
            tag, _, encoded = item["image_url"]["url"].partition(",")
            assert tag == "data:image/png;base64"
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as rgb:
                assert rgb.mode == "RGB"
                assert rgb.size == size
        assert first_page.mode == "RGBA"
    finally:
        model.stop()


def test_sglang_unlimited_ocr2_request_options(fake_sglang, model):
    pages = Image.new("RGB", (8, 8))
    prompt = "<PAGE><image>Read the invoice."
    model.ocr(
        pages,
        prompt=prompt,
        model_size="small",
        max_new_tokens=64,
        max_tokens=32,
        temperature=0.4,
        top_p=0.8,
        repetition_penalty=1.1,
        max_page_tokens=120,
    )
    _, payload = fake_sglang["requests"][-1]
    assert payload["messages"][0]["content"][-1]["text"] == prompt
    assert payload["images_config"] == {"image_mode": "small"}
    assert payload["max_completion_tokens"] == 32
    assert payload["temperature"] == 0.4
    assert payload["top_p"] == 0.8
    assert payload["repetition_penalty"] == 1.1
    assert payload["doc_split_options"]["max_page_tokens"] == 120

    model.ocr(pages, model_size="gundam", crop_mode=False, max_new_tokens=64)
    _, payload = fake_sglang["requests"][-1]
    assert payload["images_config"] == {"image_mode": "base"}
    assert payload["max_completion_tokens"] == 64


@pytest.mark.parametrize(
    "image, kwargs, message",
    [
        ([], {}, "PIL Image"),
        (Image.new("RGB", (8, 8)), {"model_size": "unsupported"}, "model_size"),
        (Image.new("RGB", (8, 8)), {"crop_mode": "false"}, "crop_mode"),
        (
            Image.new("RGB", (8, 8)),
            {"prompt": "<PAGE><image><PAGE><image>OCR"},
            "one <PAGE><image> per image",
        ),
    ],
)
def test_sglang_unlimited_ocr2_rejects_invalid_input(
    monkeypatch, image, kwargs, message
):
    model = SGLangUnlimitedOCR2Model("ocr-test")
    monkeypatch.setattr(model, "load", lambda: pytest.fail("Unexpected weight loading"))
    with pytest.raises(ValueError, match=message):
        model.ocr(image, **kwargs)


def test_sglang_unlimited_ocr2_rejects_incomplete_document(fake_sglang, model):
    fake_sglang["response"]["metadata"] = {"doc_split_complete": False}
    with pytest.raises(RuntimeError, match="did not complete OCR"):
        model.ocr([Image.new("RGB", (8, 8))] * 2)


@pytest.mark.parametrize(
    "status, error",
    [
        (400, {"error": {"message": "Invalid token limit"}}),
        (422, {"message": "Invalid token limit"}),
    ],
)
def test_sglang_unlimited_ocr2_reports_invalid_options(
    fake_sglang, model, status, error
):
    fake_sglang.update(status=status, response=error)
    with pytest.raises(InvalidModelRequestError, match="Invalid token limit"):
        model.ocr(Image.new("RGB", (8, 8)))


def test_sglang_unlimited_ocr2_surfaces_server_failure(fake_sglang, model):
    fake_sglang.update(status=500, response={"error": {"message": "Generation failed"}})
    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        model.ocr(Image.new("RGB", (8, 8)))
    assert exc_info.value.response.status_code == 500


@pytest.mark.parametrize("version", [(3, 10), (3, 14)])
def test_sglang_unlimited_ocr2_rejects_unsupported_python(monkeypatch, version):
    monkeypatch.setattr(
        adapter, "get_model_python_version", lambda *args, **kwargs: version
    )
    with pytest.raises(ValueError, match="requires Python 3.11 through 3.13"):
        SGLangUnlimitedOCR2Model.preflight(None, "sglang")


def test_sglang_unlimited_ocr2_requires_cuda(fake_sglang):
    model = SGLangUnlimitedOCR2Model("ocr-test", device="cpu")
    with pytest.raises(ValueError, match="requires Linux with NVIDIA CUDA"):
        model.load()
    assert "config" not in fake_sglang
