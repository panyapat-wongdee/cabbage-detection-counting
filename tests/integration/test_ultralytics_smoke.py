from pathlib import Path

import pytest

from cabbage_detection.config import load_config
from cabbage_detection.models.ultralytics_adapter import UltralyticsAdapter


@pytest.mark.integration
@pytest.mark.requires_weights
@pytest.mark.parametrize(
    ("model_name", "config_path", "weight_name"),
    [
        ("yolov8n", "configs/ultralytics/yolov8n.yaml", "yolov8n.pt"),
        ("yolov8m", "configs/ultralytics/yolov8m.yaml", "yolov8m.pt"),
        ("yolo11n", "configs/ultralytics/yolo11n.yaml", "yolo11n.pt"),
        ("yolo11m", "configs/ultralytics/yolo11m.yaml", "yolo11m.pt"),
        ("rt-detr-l", "configs/ultralytics/rt-detr-l.yaml", "rtdetr-l.pt"),
    ],
)
def test_local_weight_smoke(model_name: str, config_path: str, weight_name: str):
    weight = Path(weight_name)
    image = next(Path("prepared/fold1_yolo/train/images").glob("*.png"), None)
    if not weight.is_file() or image is None:
        pytest.skip("local Ultralytics weight and dataset image are not present")
    config = load_config(Path(config_path))
    assert config.model_name == model_name
    torch = pytest.importorskip("torch")
    if config.execution.device != "cpu" and not torch.cuda.is_available():
        pytest.skip("configured CUDA device is not available in this environment")
    if model_name == "rt-detr-l" and weight.name == "rtdetr-l.pt":
        pytest.skip(
            "the base COCO RT-DETR checkpoint is not a fine-tuned one-class "
            "cabbage checkpoint; canonical prediction rejects its non-cabbage "
            "class ids"
        )
    records = UltralyticsAdapter(config).predict(image, weight)
    assert len(records) == 1
    assert records[0].image_id == image.stem
    assert records[0].postprocessing is not None
    expected_nms_owner = "none" if model_name == "rt-detr-l" else "ultralytics"
    assert records[0].postprocessing.nms_owner == expected_nms_owner


@pytest.mark.integration
@pytest.mark.parametrize(
    ("config_name", "architecture"),
    [
        ("yolov8n", "yolov8n.yaml"),
        ("yolo11n", "yolo11n.yaml"),
        ("yolo12n", "yolo12n.yaml"),
        ("yolo26n", "yolo26n.yaml"),
        ("rt-detr-l", "rtdetr-l.yaml"),
    ],
)
def test_installed_ultralytics_predicts_through_the_adapter(tmp_path: Path, config_name: str, architecture: str):
    """Exercise the real framework offline: random one-class weights, one synthetic image."""
    ultralytics = pytest.importorskip("ultralytics")
    from dataclasses import replace

    from PIL import Image
    from ultralytics.nn.tasks import DetectionModel, RTDETRDetectionModel

    config = load_config(Path(f"configs/ultralytics/{config_name}.yaml"))
    config = replace(config, execution=replace(config.execution, device="cpu"))
    is_rtdetr = config_name == "rt-detr-l"
    wrapper = (ultralytics.RTDETR if is_rtdetr else ultralytics.YOLO)(architecture)
    wrapper.model = (RTDETRDetectionModel if is_rtdetr else DetectionModel)(architecture, nc=1, verbose=False)
    checkpoint = tmp_path / "best.pt"
    wrapper.save(checkpoint)
    image = tmp_path / "field.png"
    Image.new("RGB", (640, 480), color=(60, 110, 50)).save(image)

    records = UltralyticsAdapter(config).predict(image, checkpoint)

    assert [record.image_id for record in records] == ["field"]
    assert records[0].postprocessing.nms_owner == config.evaluation.nms_owner
