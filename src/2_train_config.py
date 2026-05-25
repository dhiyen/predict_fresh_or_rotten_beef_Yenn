from dataclasses import dataclass, field
from pathlib import Path
from typing import List

@dataclass
class TrainConfig:
    data_roots: List[Path]          
    output_root: Path
    model_name: str
    image_size: int
    batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    val_ratio: float
    seed: int
    num_workers: int
    keep_last_runs: int = 5
    generate_markdown_report: bool = True

    @property
    def data_root(self) -> Path:
        """Alias backward-compat: trả về root đầu tiên."""
        return self.data_roots[0]