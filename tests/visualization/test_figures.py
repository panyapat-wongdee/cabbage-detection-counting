import json
import subprocess
import sys
from pathlib import Path

import pytest

from cabbage_detection.visualization.figures import plot_model_comparison

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _record(model, framework, scope, map50_95, f1):
    return {
        "model": model,
        "source": model,
        "framework": framework,
        "study_scope": scope,
        "detection": {"map50_95": map50_95},
        "counting": {"f1": f1},
    }


def test_model_comparison_renders_every_model(tmp_path):
    comparison = tmp_path / "comparison.json"
    comparison.write_text(
        json.dumps(
            {
                "split": "test",
                "image_count": 2,
                "models": [
                    _record("fcos", "torchvision", "paper_model", 0.7, 0.95),
                    _record("yolo11n", "ultralytics", "paper_model", 0.69, 0.95),
                    _record("ssdlite", "torchvision", "supplementary_unreported", 0.47, 0.69),
                ],
            }
        ),
        encoding="utf-8",
    )

    complexity = tmp_path / "complexity.json"
    complexity.write_text(
        json.dumps(
            {
                "models": [
                    {"model": name, "run": name, "params": params, "gflops": gflops,
                     "run_gflops": gflops, "flops_input": [512, 512]}
                    for name, params, gflops in (
                        ("fcos", 32_000_000, 102.7),
                        ("yolo11n", 2_600_000, 4.1),
                        ("ssdlite", 2_200_000, 2.1),
                    )
                ]
            }
        ),
        encoding="utf-8",
    )

    output = plot_model_comparison(comparison, complexity, tmp_path / "figure.png")

    assert output.read_bytes().startswith(b"\x89PNG")
    assert output.with_suffix(".svg").is_file()
    assert not output.with_suffix(".pdf").exists()


def test_model_comparison_refuses_a_model_without_a_complexity_record(tmp_path):
    comparison = tmp_path / "comparison.json"
    comparison.write_text(
        json.dumps({"split": "test", "image_count": 1,
                    "models": [_record("fcos", "torchvision", "paper_model", 0.7, 0.95)]}),
        encoding="utf-8",
    )
    complexity = tmp_path / "complexity.json"
    complexity.write_text(json.dumps({"models": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="no complexity record"):
        plot_model_comparison(comparison, complexity, tmp_path / "figure.png")


def test_make_figures_entrypoint_runs_without_pythonpath():
    completed = subprocess.run(
        [sys.executable, "scripts/make_figures.py", "--help"],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "comparison" in completed.stdout and "detection" in completed.stdout


def _per_image(root: Path, run: str, rows: list[tuple[int, int]]) -> None:
    folder = root / run / "test"
    folder.mkdir(parents=True)
    lines = ["image_id,predicted_count,actual_count,count_error,fdr,fnr,f1"]
    lines += [f"img{index},{predicted},{actual},0,0,0,1" for index, (predicted, actual) in enumerate(rows)]
    (folder / "per_image.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_count_agreement_totals_come_from_the_per_image_rows(tmp_path):
    from cabbage_detection.visualization.figures import plot_count_agreement

    _per_image(tmp_path, "fcos", [(11, 10), (22, 20)])
    _per_image(tmp_path, "ssdlite", [(5, 10), (10, 20)])

    totals = plot_count_agreement(tmp_path, ["fcos", "ssdlite"], tmp_path / "counts.png")

    assert totals == {"fcos": (33, 30), "ssdlite": (15, 30)}
    assert (tmp_path / "counts.png").read_bytes().startswith(b"\x89PNG")


def test_training_curves_are_rendered_from_the_tracked_log(tmp_path):
    from cabbage_detection.visualization.figures import plot_training_curves

    logs = tmp_path / "fcos" / "logs"
    logs.mkdir(parents=True)
    (logs / "training_log.csv").write_text(
        "epoch,train_loss_mean,val_loss,val_map50,val_map50_95\n1,2.0,2.1,0.1,0.05\n2,1.0,1.1,0.5,0.3\n",
        encoding="utf-8",
    )
    (logs / "best_epoch.json").write_text('{"epoch": 2}', encoding="utf-8")

    outputs = plot_training_curves(tmp_path, ["fcos"], tmp_path / "figures")

    assert [path.name for path in outputs] == ["training_loss.png", "validation_map.png"]
    assert all(path.read_bytes().startswith(b"\x89PNG") for path in outputs)
