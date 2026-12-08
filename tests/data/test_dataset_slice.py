"""Real-integration dataset slices preserve files from ordinary folders and roots."""

import pytest

from tests._util.dataset import kohya_slice
from tests._util.negative import must_fail

pytestmark = pytest.mark.cpu


def _nonempty(path):
    assert list(path.rglob("*.jpg"))


@pytest.mark.parametrize("folder", ["subject", ""])
def test_slice_keeps_images_and_captions(tmp_path, folder):
    src = tmp_path / "source"
    images = src / folder
    images.mkdir(parents=True)
    for i in range(4):
        (images / f"{i}.jpg").write_bytes(bytes([i]))
        (images / f"{i}.txt").write_text(f"caption {i}", encoding="utf-8")
    dst = kohya_slice(src, tmp_path / "slice", 2)
    copied = sorted(dst.rglob("*.jpg"))
    assert len(copied) == 2
    assert all(p.parent.name == (folder or "1_data") for p in copied)
    for p in copied:
        assert p.read_bytes() == (images / p.name).read_bytes()
        assert (
            p.with_suffix(".txt").read_text()
            == (images / p.with_suffix(".txt").name).read_text()
        )
    _nonempty(dst)
    empty = tmp_path / "empty"
    empty.mkdir()
    must_fail(lambda: _nonempty(empty), "an empty dataset slice")


def test_slice_rejects_empty_source(tmp_path):
    with pytest.raises(ValueError, match="needs images"):
        kohya_slice(tmp_path, tmp_path / "slice", 16)
