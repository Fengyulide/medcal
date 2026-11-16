from pathlib import Path

from medcal.config import load_config


def test_load_config_merges_nested_base(tmp_path: Path):
    base = tmp_path / "base.yaml"
    base.write_text("a: 1\nnested:\n  x: 1\n", encoding="utf-8")
    child = tmp_path / "child.yaml"
    child.write_text(
        "_base_: base.yaml\nnested:\n  y: 2\n",
        encoding="utf-8",
    )

    config = load_config(child)

    assert config == {"a": 1, "nested": {"x": 1, "y": 2}}
