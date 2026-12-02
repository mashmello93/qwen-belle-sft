# 功能：集中管理路径、数据规模和训练超参数（对应 Notebook 的环境与配置单元格）。
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    project_dir: Path = Path(__file__).resolve().parent.parent
    output_dir: Path | None = None
    model_id: str = "Qwen/Qwen2.5-1.5B"
    seed: int = 42
    sample_size: int = 2000
    val_size: int = 200
    max_chars: int = 800
    max_length: int = 512
    batch_size: int = 1
    grad_accum_steps: int = 8
    epochs: int = 1
    learning_rate: float = 1e-4
    max_grad_norm: float = 1.0
    comparison_tokens: int = 96

    def __post_init__(self):
        self.project_dir = Path(self.project_dir).resolve()
        # 与原 Notebook 分开保存，新实验不会覆盖已有模型和对比结果。
        self.output_dir = Path(self.output_dir).resolve() if self.output_dir else (
            self.project_dir / "outputs/qwen2.5-1.5b-belle-python"
        )
        if not 0 < self.val_size < self.sample_size:
            raise ValueError("需要满足 0 < val_size < sample_size")
        for name in ("max_chars", "max_length", "batch_size", "grad_accum_steps", "epochs", "comparison_tokens"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} 必须大于 0")
        if self.learning_rate <= 0:
            raise ValueError("学习率必须大于 0")

    @property
    def data_path(self):
        return self.project_dir / "data/Belle_open_source_0.5M.json"

    @property
    def model_cache(self):
        return self.project_dir / "hf_cache"

    @property
    def prepared_path(self):
        return self.output_dir / "prepared_data.json"

    @property
    def adapter_dir(self):
        return self.output_dir / "adapter"

    @property
    def original_output_dir(self):
        return self.project_dir / "outputs/qwen2.5-1.5b-belle"

    def data_signature(self):
        return {key: str(getattr(self, key)) if key == "data_path" else getattr(self, key)
                for key in ("data_path", "model_id", "seed", "sample_size", "val_size", "max_chars", "max_length")}


def write_json(path, payload):
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
