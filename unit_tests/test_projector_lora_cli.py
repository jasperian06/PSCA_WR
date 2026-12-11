"""Verify CLI precedence, output isolation and model restrictions without training."""
import sys
from pathlib import Path
import pytest
import yaml
import train

ROOT = Path(__file__).resolve().parents[1]
MAMBA1 = ROOT / "cfg/final/exps/mamba-130m/glue_cola/psca_wr.yaml"

@pytest.mark.parametrize("yaml_flag,flags,expected", [
    (False, [], False), (False, ["--use_lora"], True),
    (True, [], True), (True, ["--no-use_lora"], False),
])
def test_cli_precedence(tmp_path, monkeypatch, yaml_flag, flags, expected):
    cfg = yaml.safe_load(MAMBA1.read_text())
    cfg["use_lora"] = yaml_flag
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    captured = []
    monkeypatch.setattr(train, "run_train", captured.append)
    monkeypatch.setattr(sys, "argv", ["train.py", "--cfg", str(path), *flags])
    train.main()
    args = captured[0]
    assert args.use_lora is expected
    assert args.learning_rate == cfg["learning_rate"]
    assert args.output_dir == (cfg["output_dir"].replace("/psca_wr/", "/psca_wr_lora/") if expected else cfg["output_dir"])


def test_cli_learning_rate_override(monkeypatch):
    captured = []
    monkeypatch.setattr(train, "run_train", captured.append)
    monkeypatch.setattr(sys, "argv", ["train.py", "--cfg", str(MAMBA1), "--use_lora", "--learning_rate", "0.0007"])
    train.main()
    assert captured[0].learning_rate == 0.0007


@pytest.mark.parametrize("path", ["mamba2-130m/glue_cola", "jamba-tiny/glue_cola"])
def test_other_models_reject_lora(monkeypatch, path):
    monkeypatch.setattr(sys, "argv", ["train.py", "--cfg", str(ROOT / "cfg/final/exps" / path / "psca_wr.yaml"), "--use_lora"])
    with pytest.raises(ValueError, match="only for Mamba-1"):
        train.main()
