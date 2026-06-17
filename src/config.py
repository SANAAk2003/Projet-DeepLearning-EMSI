from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class DataConfig:
    dataset_name: str = "cifar10"
    data_dir: str = "./data"
    batch_size: int = 128
    num_workers: int = 4
    pin_memory: bool = True
    image_size: Tuple[int, int] = (32, 32)
    normalize_mean: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
    normalize_std: Tuple[float, float, float] = (0.2023, 0.1994, 0.2010)


@dataclass
class ModelConfig:
    model_name: str = "resnet18"
    num_classes: int = 10
    pretrained: bool = False


@dataclass
class TrainingConfig:
    epochs: int = 50
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adam"
    scheduler: Optional[str] = "cosine"
    device: str = "auto"
    seed: int = 42


@dataclass
class LoggingConfig:
    experiment_dir: str = "./experiments"
    experiment_name: str = "default_experiment"
    log_interval: int = 100
    save_checkpoint: bool = True
    save_best_only: bool = True


@dataclass
class Config:
    data: DataConfig = DataConfig()
    model: ModelConfig = ModelConfig()
    training: TrainingConfig = TrainingConfig()
    logging: LoggingConfig = LoggingConfig()
