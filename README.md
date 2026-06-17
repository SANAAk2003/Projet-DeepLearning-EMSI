# Deep Learning Image Classification Project

A university-level deep learning project for image classification using CIFAR-10/CIFAR-100 with PyTorch.

## Project Structure

```
projet_DL/
├── data/                # Dataset directory (downloaded automatically)
├── experiments/         # Experiment results (checkpoints, plots)
├── src/
│   ├── data/            # Data loading and preprocessing
│   │   ├── __init__.py
│   │   └── dataloader.py
│   ├── models/          # Model architectures
│   │   ├── __init__.py
│   │   └── model_factory.py
│   ├── utils/           # Utility functions
│   │   ├── __init__.py
│   │   ├── trainer.py
│   │   ├── utils.py
│   │   └── visualization.py
│   ├── __init__.py
│   └── config.py        # Configuration system
├── main.py              # Main training script
├── requirements.txt     # Python dependencies
└── README.md
```

## Features

- **Multiple Model Architectures**: ResNet, EfficientNet, Vision Transformer (ViT)
- **Data Augmentation**: Random cropping, horizontal flipping
- **Training Utilities**: Checkpointing, learning rate scheduling, logging
- **Visualizations**: Training curves, confusion matrix, sample predictions
- **Configuration System**: Easy hyperparameter tuning with dataclasses
- **Reproducibility**: Seeded random number generation

## Installation

1. Create a virtual environment (Python 3.12 recommended)
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Basic Training

To train a model with default configuration:
```bash
python main.py
```

### Custom Configuration

Modify `src/config.py` to change hyperparameters:
- **DataConfig**: Dataset, batch size, image transforms
- **ModelConfig**: Model architecture, number of classes
- **TrainingConfig**: Epochs, learning rate, optimizer
- **LoggingConfig**: Experiment directory, checkpointing

### Available Models

- ResNet: `resnet18`, `resnet34`, `resnet50`, `resnet101`, `resnet152`
- EfficientNet: `efficientnet_b0` to `efficientnet_b4`
- Vision Transformer: `vit_b_16`, `vit_b_32`, `vit_l_16`, `vit_l_32`

## Results

After training, check the `experiments/` directory for:
- `best_model.pth` / `last_model.pth`: Checkpoints
- `metrics_history.pth`: Training metrics
- `training_curves.png`: Loss and accuracy plots
- `confusion_matrix.png`: Confusion matrix
- `sample_predictions.png`: Sample predictions with images

## License

MIT
