# Copyright 2022-2026 Xinference Holdings Pte. Ltd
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

# CI: linux

import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from ....core.exceptions import InvalidModelRequestError
from ....thirdparty.dtocr import pipeline
from ....thirdparty.dtocr.layout import detector
from ....thirdparty.dtocr.recognition import cropping
from ..ocr import dt_ocr_document
from ..ocr.dt_ocr_document import DTDocument, format_table
from ..ocr.dt_ocr_layout_worker import LayoutWorker


@pytest.fixture
def layout(monkeypatch):
    regions = [
        {"label": "doc_title", "task_type": "text", "order": 1},
        {"label": "image", "task_type": "skip", "order": None},
        {"label": "display_formula", "task_type": "formula", "order": 2},
        {"label": "table", "task_type": "table", "order": 3},
    ]
    row = dict(
        image_size=[128, 96],
        layout_result=regions,
        layout_shape_mode="auto",
        page_correction=None,
    )
    monkeypatch.setattr(
        detector, "normalize_layout_device", Mock(side_effect=lambda value: value)
    )
    monkeypatch.setattr(
        detector,
        "resolve_layout_device",
        lambda value: "gpu:0" if value == "auto" else value,
    )
    monkeypatch.setattr(detector, "detect", Mock(return_value=[(0, row)]))

    @dataclass
    class Page:
        page_id: int
        blocks: list

    def load(config):
        return SimpleNamespace(
            config=config, detector=(Mock(),), cropper=(Mock(), Mock()), prepare=Mock()
        )

    monkeypatch.setattr(pipeline, "Pipeline", Mock(side_effect=load))
    monkeypatch.setattr(
        pipeline,
        "page_result",
        lambda index, data, **kw: Page(index, data["layout_result"]),
    )
    crop = Mock(side_effect=lambda *a, **kw: Image.new("RGB", (16, 20)))
    monkeypatch.setattr(cropping, "crop_paddlex_region", crop)
    return SimpleNamespace(
        image=Image.new("RGB", (128, 96)),
        load=pipeline.Pipeline,
        detector=detector,
        crop=crop,
        regions=regions,
    )


@pytest.fixture
def inline_document(layout, monkeypatch):
    # Exercise the real page/crop exchange with a mocked PaddleX pipeline.
    document = DTDocument(lambda: "cached")
    worker = LayoutWorker("cached")
    monkeypatch.setattr(
        document, "_detect", lambda d, dev: worker.prepare(Path(d), dev)
    )
    yield document, worker
    worker.close()


def test_image_normalization(inline_document):
    with Image.new("RGBA", (24, 48)) as image:
        image.putpixel((0, 0), (0, 0, 0, 255))
        image.getexif()[274] = 6
        with dt_ocr_document.rgb_frame(image) as frame:
            assert frame.size == (48, 24)
            assert frame.getpixel((0, 0)) == (255, 255, 255)
            assert frame.getpixel((47, 0)) == (0, 0, 0)
        assert image.size == (24, 48)

    document, _ = inline_document
    with Image.new("CMYK", (128, 96)) as image:
        _, crops = document.prepare(image)
        assert len(crops) == 3
        for _, crop in crops:
            crop.close()


@pytest.mark.parametrize("palette", ["RGB", "RGBA"])
def test_transparent_palette_png_gets_a_white_background(palette):
    # Pillow 13.1 reads the transparency into an RGBA palette, older versions
    # into ``info``.
    image = Image.new("P", (2, 1))
    image.putpixel((1, 0), 1)
    if palette == "RGBA":
        image.putpalette([0, 0, 0, 0, 90, 90, 90, 255], "RGBA")
    else:
        image.putpalette([0, 0, 0, 90, 90, 90])
        image.info["transparency"] = bytes([0, 255])

    frame = dt_ocr_document.rgb_frame(image)

    assert frame.mode == "RGB"
    assert frame.getpixel((0, 0)) == (255, 255, 255)
    assert frame.getpixel((1, 0)) == (90, 90, 90)


def test_shared_document_layout_and_crops(layout, inline_document):
    document, worker = inline_document
    page, crops = document.prepare(layout.image)
    assert [task for task, _ in crops] == ["text", "formula", "table"]
    assert all(im.size == (16, 20) for _, im in crops)
    assert layout.crop.call_args.kwargs["page_regions"] == layout.regions
    assert not Path(layout.crop.call_args.args[0]).exists()
    read_rgb, _ = worker._pipeline.cropper
    read_rgb.cache_clear.assert_called_once()

    result = document.finish(page, ["首页", "a+b", "<fcel>x<nl>"], "otsl", page_id=4)
    assert result["page_id"] == 4
    assert [b.get("merged") for b in result["blocks"]] == [
        "首页",
        None,
        "a+b",
        "<fcel>x<nl>",
    ]
    assert result["blocks"][1]["label"] == "image"
    with pytest.raises(ValueError):
        document.finish(page, [])
    document.prepare(layout.image, "gpu:0")
    layout.load.assert_called_once()
    predictor = worker._pipeline.detector[0]
    worker.close()
    worker.close()
    predictor.close.assert_called_once()


def test_layout_auto_falls_back_once(layout, inline_document):
    document, _ = inline_document
    layout.detector.detect.side_effect = [
        RuntimeError("CUDA out of memory"),
        layout.detector.detect.return_value,
        layout.detector.detect.return_value,
        RuntimeError("CUDA unavailable"),
    ]
    document.prepare(layout.image)
    document.prepare(layout.image)
    assert [c.args[0].layout_device for c in layout.load.call_args_list] == [
        "gpu:0",
        "cpu",
    ]
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        document.prepare(layout.image, "gpu:0")


def test_layout_failure_releases_page(layout, inline_document):
    document, worker = inline_document
    layout.detector.normalize_layout_device.side_effect = ValueError(
        "Unsupported device"
    )
    with pytest.raises(InvalidModelRequestError, match="Unsupported device"):
        document.prepare(layout.image, "disk")
    layout.load.assert_not_called()

    layout.detector.normalize_layout_device.side_effect = None
    layout.detector.normalize_layout_device.return_value = "cpu"
    layout.crop.side_effect = RuntimeError("invalid quad")
    with pytest.raises(RuntimeError, match="invalid quad"):
        document.prepare(layout.image, "cpu")
    assert not Path(layout.crop.call_args.args[0]).exists()
    worker._pipeline.cropper[0].cache_clear.assert_called_once()


@pytest.fixture
def layout_process(layout, monkeypatch, tmp_path):
    # Launch the actual worker protocol without importing PaddleX in CI.
    # A conflicting external package must not win in the standalone worker.
    (tmp_path / "dtocr.py").write_text("raise AssertionError('external dtocr')")
    script = tmp_path / "worker.py"
    script.write_text(
        f"""
import importlib.util, os, sys, time
sys.path.insert(0, {str(dt_ocr_document._LAYOUT_WORKER.parent)!r})
from dt_ocr_layout_worker import LayoutWorker, main

def prepare(self, directory, device):
    from pathlib import Path
    assert Path(self._detector.__file__).resolve() == Path({detector.__file__!r}).resolve()
    assert 'xinference' not in sys.modules
    assert importlib.util.find_spec("torch") is None
    os.write(1, b'predictor stdout log')
    if device == "hang":
        time.sleep(60)
    if device == "exit":
        os._exit(7)
    if device == "fail":
        raise ValueError("invalid image")
    return dict(layout_result=[], directory=str(directory))

LayoutWorker.prepare = prepare
main()
"""
    )
    monkeypatch.setattr(dt_ocr_document, "_LAYOUT_WORKER", script)
    path = Mock(return_value="cached")
    document = DTDocument(path)
    yield document, path
    document.close()


def test_layout_worker_reuse_and_cleanup(layout_process, layout):
    document, path = layout_process
    path.assert_not_called()
    page, _ = document.prepare(layout.image)
    assert not Path(page["directory"]).exists()
    process = document._process
    document.prepare(layout.image)
    path.assert_called_once()
    assert document._process is process
    document.close()
    document.close()
    assert process.poll() == 0


def test_layout_worker_exits_on_term_and_eof(layout_process, layout):
    document, _ = layout_process
    document.prepare(layout.image)
    process = document._process
    process.terminate()
    assert process.wait(timeout=5) == 0
    document.prepare(layout.image)
    restarted = document._process
    assert restarted is not process
    restarted.stdin.close()
    assert restarted.wait(timeout=5) == 0


@pytest.mark.parametrize("device", ["hang", "exit", "fail"])
def test_layout_worker_reaped_after_failure(
    layout_process, layout, device, monkeypatch
):
    document, _ = layout_process
    document.prepare(layout.image)
    process = document._process
    if device == "hang":
        monkeypatch.setattr(dt_ocr_document, "_LAYOUT_TIMEOUT", 0.2)
    with pytest.raises(
        (TimeoutError, RuntimeError),
        match="timed out|exited unexpectedly|invalid image",
    ):
        document.prepare(layout.image, device)
    assert document._process is None
    assert process.poll() is not None


def test_table_format_preserves_raw_and_rejects_unknown(monkeypatch):
    raw = "<fcel>费用<lcel><nl><fcel>1<fcel>2<nl>"
    convert = Mock(return_value="<table>...</table>")
    monkeypatch.setitem(
        sys.modules,
        "xinference.thirdparty.dtocr.postprocess.otsl",
        SimpleNamespace(convert_otsl_to_html=convert),
    )
    assert format_table(raw, "otsl") == raw
    convert.assert_not_called()
    assert format_table(raw, "html") == convert.return_value
    convert.assert_called_once_with(raw)
    with pytest.raises(InvalidModelRequestError, match="table_format"):
        format_table(raw, "csv")


def test_official_otsl_and_page_rules(monkeypatch):
    monkeypatch.setitem(sys.modules, "dtocr", None)
    raw = "<fcel>A<lcel><fcel>B<nl><ucel><xcel><fcel>C<nl>"
    html = format_table(raw)
    assert '<td rowspan="2" colspan="2">A</td>' in html
    assert html.count("<tr>") == 2
    region = dict(
        index=0,
        task_type="table",
        label="table",
        order=1,
        score=0.98,
        polygon_px=[[4.1, 8], [60, 8], [60, 80.6], [4.1, 80.6]],
    )
    page = {"layout_result": [region], "crop_geometry": {"image_size": [100, 100]}}
    result = DTDocument.finish(page, [raw], page_id=3)
    assert result["markdown"] == html
    block = result["blocks"][0]
    assert block["bbox"] == [4, 8, 60, 81]
    assert block["reading_order"] == 1
    assert block["content"] == html
