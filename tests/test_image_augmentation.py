from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image


def _make_fake_torch_modules() -> dict[str, types.ModuleType]:
    """Build minimal stub torch/torchvision modules for unit testing."""
    torch_mod = types.ModuleType("torch")

    class FakeTensor:
        def __init__(self, data: Any):
            self.data = data

    torch_mod.Tensor = FakeTensor  # type: ignore[attr-defined]

    tv_mod = types.ModuleType("torchvision")
    transforms_mod = types.ModuleType("torchvision.transforms")

    class Compose:
        def __init__(self, ops: list[Any]):
            self.transforms = ops

        def __call__(self, img: Any) -> Any:
            val = img
            for op in self.transforms:
                val = op(val)
            return val

    class Resize:
        def __init__(self, size: tuple[int, int]):
            self.size = size

        def __call__(self, img: Image.Image) -> Image.Image:
            return img.resize(self.size)

    class RandomHorizontalFlip:
        def __init__(self, p: float = 0.5):
            self.p = p

        def __call__(self, img: Image.Image) -> Image.Image:
            return img

    class RandomVerticalFlip:
        def __init__(self, p: float = 0.5):
            self.p = p

        def __call__(self, img: Image.Image) -> Image.Image:
            return img

    class RandomRotation:
        def __init__(self, degrees: float):
            self.degrees = degrees

        def __call__(self, img: Image.Image) -> Image.Image:
            return img

    class ToTensor:
        def __call__(self, img: Image.Image) -> FakeTensor:
            arr = np.asarray(img, dtype=np.float32) / 255.0
            # HWC -> CHW
            return FakeTensor(np.transpose(arr, (2, 0, 1)))

    class Normalize:
        def __init__(self, mean: list[float], std: list[float]):
            self.mean = np.asarray(mean, dtype=np.float32)[:, None, None]
            self.std = np.asarray(std, dtype=np.float32)[:, None, None]

        def __call__(self, tensor: FakeTensor) -> FakeTensor:
            return FakeTensor((tensor.data - self.mean) / self.std)

    transforms_mod.Compose = Compose  # type: ignore[attr-defined]
    transforms_mod.Resize = Resize  # type: ignore[attr-defined]
    transforms_mod.RandomHorizontalFlip = RandomHorizontalFlip  # type: ignore[attr-defined]
    transforms_mod.RandomVerticalFlip = RandomVerticalFlip  # type: ignore[attr-defined]
    transforms_mod.RandomRotation = RandomRotation  # type: ignore[attr-defined]
    transforms_mod.ToTensor = ToTensor  # type: ignore[attr-defined]
    transforms_mod.Normalize = Normalize  # type: ignore[attr-defined]
    tv_mod.transforms = transforms_mod  # type: ignore[attr-defined]

    return {
        "torch": torch_mod,
        "torchvision": tv_mod,
        "torchvision.transforms": transforms_mod,
    }


@pytest.fixture
def augmentation_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Load src.image_augmentation with isolated fake torch/torchvision stubs."""
    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(repo_root))
    for name, mod in _make_fake_torch_modules().items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "src.image_augmentation", raising=False)
    return importlib.import_module("src.image_augmentation")


@pytest.mark.parametrize("bad_size", [0, -1, -224, True, False, 224.5, "224"])
def test_init_rejects_invalid_image_size(
    augmentation_module: Any, bad_size: Any
) -> None:
    with pytest.raises(ValueError, match="image_size"):
        augmentation_module.MedicalImageAugmenter(image_size=bad_size)


@pytest.mark.parametrize(
    "bad_prob",
    [-0.1, 1.1, float("nan"), float("inf"), float("-inf"), 10**400, True, False, "0.5"],
)
def test_init_rejects_invalid_clahe_prob(
    augmentation_module: Any, bad_prob: Any
) -> None:
    with pytest.raises(ValueError, match="clahe_prob"):
        augmentation_module.MedicalImageAugmenter(clahe_prob=bad_prob)


def test_apply_clahe_enhances_luminance_and_preserves_rgb(
    augmentation_module: Any,
) -> None:
    augmenter = augmentation_module.MedicalImageAugmenter()
    # Create an RGB gradient image with moderate contrast
    grad = np.tile(np.linspace(60, 180, 64, dtype=np.uint8), (64, 1))
    rgb_arr = np.stack([grad, grad // 2, np.full_like(grad, 100)], axis=-1)
    img = Image.fromarray(rgb_arr, mode="RGB")

    enhanced = augmenter.apply_clahe(img)

    assert enhanced.mode == "RGB"
    assert enhanced.size == img.size
    # Luminance contrast should strictly increase (higher std dev in Y channel)
    orig_y = np.asarray(img.convert("L"), dtype=np.float32)
    enh_y = np.asarray(enhanced.convert("L"), dtype=np.float32)
    assert enh_y.std() > orig_y.std()


@pytest.mark.parametrize("mode", ["L", "RGBA", "P"])
def test_apply_clahe_handles_non_rgb_modes(
    augmentation_module: Any, mode: str
) -> None:
    augmenter = augmentation_module.MedicalImageAugmenter()
    base = Image.new("RGB", (16, 16), color=(120, 80, 60)).convert(mode)
    result = augmenter.apply_clahe(base)
    assert result.mode == "RGB"
    assert result.size == (16, 16)


def test_apply_clahe_rejects_non_image(augmentation_module: Any) -> None:
    augmenter = augmentation_module.MedicalImageAugmenter()
    with pytest.raises(TypeError, match="PIL.Image.Image"):
        augmenter.apply_clahe("not-an-image")


@pytest.mark.parametrize("size", [(0, 0), (0, 16), (16, 0)])
def test_apply_clahe_rejects_empty_dimensions(
    augmentation_module: Any, size: tuple[int, int]
) -> None:
    augmenter = augmentation_module.MedicalImageAugmenter()
    with pytest.raises(ValueError, match="non-zero width and height"):
        augmenter.apply_clahe(Image.new("RGB", size))


def test_augment_loads_path_and_returns_normalized_tensor(
    augmentation_module: Any, tmp_path: Path
) -> None:
    img_path = tmp_path / "fundus.png"
    Image.new("RGB", (64, 64), color=(180, 90, 60)).save(img_path)

    augmenter = augmentation_module.MedicalImageAugmenter(
        image_size=32, clahe_prob=1.0
    )
    tensor = augmenter.augment(img_path)

    assert tensor.data.shape == (3, 32, 32)
    assert np.isfinite(tensor.data).all()


def test_augment_respects_clahe_prob_zero_and_one(
    augmentation_module: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img_path = tmp_path / "fundus.jpg"
    Image.new("RGB", (32, 32), color=(110, 120, 130)).save(img_path)

    calls = 0

    def spy_clahe(self: Any, image: Image.Image) -> Image.Image:
        nonlocal calls
        calls += 1
        return image

    monkeypatch.setattr(
        augmentation_module.MedicalImageAugmenter, "apply_clahe", spy_clahe
    )

    never_clahe = augmentation_module.MedicalImageAugmenter(
        image_size=16, clahe_prob=0.0
    )
    never_clahe.augment(str(img_path))
    assert calls == 0

    # Even if random.random() returns 0.0, clahe_prob=1.0 must still apply CLAHE
    monkeypatch.setattr(augmentation_module.random, "random", lambda: 0.0)
    always_clahe = augmentation_module.MedicalImageAugmenter(
        image_size=16, clahe_prob=1.0
    )
    always_clahe.augment(str(img_path))
    assert calls == 1


@pytest.mark.parametrize(
    "bad_path", ["", "   ", "\t\n", "fundus\x00.png", None, 123, b"fundus.png"]
)
def test_augment_rejects_invalid_path(
    augmentation_module: Any, bad_path: Any
) -> None:
    augmenter = augmentation_module.MedicalImageAugmenter()
    with pytest.raises(ValueError, match="non-empty"):
        augmenter.augment(bad_path)


def test_augment_clahe_probability_threshold(
    augmentation_module: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img_path = tmp_path / "fundus_prob.jpg"
    Image.new("RGB", (32, 32), color=(110, 120, 130)).save(img_path)

    calls = 0

    def spy_clahe(self: Any, image: Image.Image) -> Image.Image:
        nonlocal calls
        calls += 1
        return image

    monkeypatch.setattr(
        augmentation_module.MedicalImageAugmenter, "apply_clahe", spy_clahe
    )
    augmenter = augmentation_module.MedicalImageAugmenter(image_size=16, clahe_prob=0.5)

    monkeypatch.setattr(augmentation_module.random, "random", lambda: 0.4999)
    augmenter.augment(img_path)
    assert calls == 1

    monkeypatch.setattr(augmentation_module.random, "random", lambda: 0.5)
    augmenter.augment(img_path)
    assert calls == 1


def test_augment_raises_ioerror_with_cause_on_directory_path(
    augmentation_module: Any, tmp_path: Path
) -> None:
    augmenter = augmentation_module.MedicalImageAugmenter()
    with pytest.raises(IOError, match="Failed to load image") as exc_info:
        augmenter.augment(tmp_path)
    assert isinstance(exc_info.value.__cause__, OSError)


def test_augment_raises_ioerror_with_cause_on_missing_or_corrupt_file(
    augmentation_module: Any, tmp_path: Path
) -> None:
    augmenter = augmentation_module.MedicalImageAugmenter()

    missing = tmp_path / "does_not_exist.jpg"
    with pytest.raises(IOError, match="Failed to load image") as exc_info:
        augmenter.augment(str(missing))
    assert isinstance(exc_info.value.__cause__, FileNotFoundError)

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not a real jpeg")
    with pytest.raises(IOError, match="Failed to load image") as corrupt_exc:
        augmenter.augment(str(corrupt))
    assert corrupt_exc.value.__cause__ is not None


def test_augment_evaluates_pathlike_fspath_once(
    augmentation_module: Any, tmp_path: Path
) -> None:
    img_path = tmp_path / "fundus_once.png"
    Image.new("RGB", (32, 32), color=(100, 110, 120)).save(img_path)

    class OneShotPath:
        def __init__(self, target: str) -> None:
            self.target = target
            self.calls = 0

        def __fspath__(self) -> str:
            self.calls += 1
            if self.calls > 1:
                raise AssertionError("__fspath__ called more than once")
            return self.target

    path_obj = OneShotPath(str(img_path))
    augmenter = augmentation_module.MedicalImageAugmenter(image_size=16, clahe_prob=0.0)
    tensor = augmenter.augment(path_obj)
    assert path_obj.calls == 1
    assert tensor.data.shape == (3, 16, 16)


@pytest.mark.parametrize("mode", ["I;16", "I;16L", "I;16B", "I;16N"])
def test_apply_clahe_preserves_dynamic_range_for_16bit_modes(
    augmentation_module: Any, mode: str
) -> None:
    augmenter = augmentation_module.MedicalImageAugmenter()
    # Direct PIL .convert("RGB") clips all values >= 255 to 255 (solid white).
    # Build via frombytes because Pillow's .convert(mode) downgrades I;16L/B/N via L.
    grad = np.tile(np.linspace(1000, 40000, 64, dtype=np.uint16), (64, 1))
    dtype = ">u2" if mode == "I;16B" else "<u2"
    img = Image.frombytes(mode, (64, 64), grad.astype(dtype).tobytes())

    result = augmenter.apply_clahe(img)
    arr = np.asarray(result, dtype=np.float32)

    assert result.mode == "RGB"
    assert result.size == (64, 64)
    assert arr.min() < 20.0
    assert arr.max() < 220.0
    assert arr.std() > 40.0


def test_to_rgb_maps_16bit_endpoints(augmentation_module: Any) -> None:
    low = Image.new("I;16", (4, 4), color=0)
    high = Image.new("I;16", (4, 4), color=65535)
    assert augmentation_module._to_rgb(low).getpixel((0, 0)) == (0, 0, 0)
    assert augmentation_module._to_rgb(high).getpixel((0, 0)) == (255, 255, 255)


@pytest.mark.parametrize("clahe_prob", [0.0, 1.0])
def test_augment_loads_16bit_png_without_clipping(
    augmentation_module: Any, tmp_path: Path, clahe_prob: float
) -> None:
    img_path = tmp_path / "fundus_16bit.png"
    grad = np.tile(np.linspace(1000, 40000, 64, dtype=np.uint16), (64, 1))
    Image.fromarray(grad).save(img_path)

    augmenter = augmentation_module.MedicalImageAugmenter(
        image_size=32, clahe_prob=clahe_prob
    )
    tensor = augmenter.augment(img_path)

    assert tensor.data.shape == (3, 32, 32)
    assert np.isfinite(tensor.data).all()
    assert tensor.data.std() > 0.5
