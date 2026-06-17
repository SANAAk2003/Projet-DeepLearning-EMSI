import torch
from src.config import Config
from src.data.dataset_manager import DatasetManager
from src.models.model_factory import get_model
from src.utils.utils import set_seed, get_device
from src.utils.trainer import Trainer


def test_components():
    """Test all project components, especially Dataset Manager."""
    print("Testing project components...")
    
    config = Config()
    config.training.epochs = 1
    config.training.seed = 42
    config.data.batch_size = 8
    config.logging.experiment_name = "test"
    
    print("1. Testing Dataset Manager initialization...")
    dataset_manager = DatasetManager(config.data)
    print("   Dataset Manager initialized successfully")
    
    print("2. Testing dataset loading...")
    train_dataset = dataset_manager.load_dataset("train")
    test_dataset = dataset_manager.load_dataset("test")
    print(f"   Train size: {len(train_dataset)}, Test size: {len(test_dataset)}")
    
    print("3. Testing dataset splitting...")
    train_split, val_split, _ = dataset_manager.split_dataset(
        train_dataset, val_ratio=0.1, seed=config.training.seed
    )
    print(f"   Split sizes: Train={len(train_split)}, Val={len(val_split)}")
    
    print("4. Testing DataLoader creation...")
    train_loader = dataset_manager.create_dataloader(train_split, shuffle=True)
    val_loader = dataset_manager.create_dataloader(val_split, shuffle=False)
    test_loader = dataset_manager.create_dataloader(test_dataset, shuffle=False)
    print(f"   Loaders created: Train batches: {len(train_loader)}, Val batches: {len(val_loader)}, Test batches: {len(test_loader)}")
    
    images, labels = next(iter(train_loader))
    print(f"   Image shape: {images.shape}, Labels shape: {labels.shape}")
    
    print("5. Testing model creation...")
    model = get_model(config.model)
    device = get_device()
    model = model.to(device)
    print(f"   Model created and moved to {device}")
    
    print("6. Testing forward pass...")
    with torch.no_grad():
        outputs = model(images.to(device))
    print(f"   Output shape: {outputs.shape}")
    
    print("7. Testing get_dataloaders method...")
    train_loader_dm, val_loader_dm, test_loader_dm = dataset_manager.get_dataloaders(
        val_ratio=0.1, seed=config.training.seed
    )
    print("   get_dataloaders method works!")
    
    print("8. Testing trainer setup...")
    trainer = Trainer(config)
    print("   Trainer initialized successfully")
    
    print("\nAll components test passed!")


if __name__ == "__main__":
    test_components()
