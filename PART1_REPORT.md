# Part I: MLP and PyTorch Engineering - Deep Learning Final Project

**Institution**: EMSI Casablanca  
**Program**: Informatique  
**Module**: Deep Learning  
**Academic Year**: 2025-2026  


## 1. Introduction

This report covers Part I of our Deep Learning final project, focusing on Multi-Layer Perceptrons (MLP) and PyTorch fundamentals. We implement and compare two MLP architectures, analyze different weight initialization strategies, and demonstrate PyTorch core concepts.


## 2. Theoretical Background

### 2.1 PyTorch Fundamentals

#### What is `nn.Module`?
`nn.Module` is the base class for all neural network modules in PyTorch. It provides:
- Automatic parameter tracking (`model.parameters()`)
- State dictionary for saving/loading (`model.state_dict()`)
- Device management (`model.to(device)`)
- Forward pass definition (`model.forward()`)

#### Parameters
Parameters are the trainable weights and biases of a model. They are stored in `nn.Parameter` objects, which are tensors with `requires_grad=True` by default.

#### Gradients
Gradients are the partial derivatives of the loss function with respect to each parameter, computed via backpropagation (`loss.backward()`). They are stored in `param.grad`.

#### State Dict
A `state_dict` is a Python dictionary mapping each layer to its parameter tensor. It contains all the information needed to save and restore a model.

#### Device Management
Models and tensors can be moved to CPU/GPU using `.to(device)`, where `device` is typically `torch.device("cuda" if torch.cuda.is_available() else "cpu")`.

#### Forward Propagation
The forward pass (`model.forward(input)`) computes the model's output from input data using the current weights.

#### Backpropagation
Backpropagation computes gradients by applying the chain rule from the loss back through the network, starting with `loss.backward()`.


## 3. Dataset

### 3.1 Choice of Dataset
We use the **Breast Cancer Wisconsin (Diagnostic)** dataset, which is a standard tabular classification dataset.

- **Task**: Binary classification (malignant or benign)
- **Samples**: 569
- **Features**: 30 numeric features (e.g., mean radius, mean texture, etc.)
- **Source**: Scikit-learn datasets

### 3.2 Data Preprocessing
1. **Missing Values**: Checked and handled (no missing values in this dataset)
2. **Normalization**: Standard scaling (mean=0, std=1), fit only on training data
3. **Split**: 70% train, 10% validation, 20% test (stratified)


## 4. Model Architectures

### 4.1 Sequential MLP
Built using `nn.Sequential`:
```
Input (30) → Linear(30→64) → BatchNorm1d → ReLU → Dropout → 
Linear(64→32) → BatchNorm1d → ReLU → Dropout → Linear(32→2)
```

### 4.2 Custom MLP
Built as a custom `nn.Module` subclass:
- Same architecture as Sequential MLP
- Explicit forward pass definition
- Full control over layer operations


## 5. Weight Initialization

### 5.1 Strategies Compared
1. **Normal**: Weights sampled from \( N(0, 0.01) \)
2. **Constant**: All weights initialized to 0.01
3. **Xavier**: Weights initialized using \( \text{Xavier Normal} \) initialization

### 5.2 Initialization Function
We implement an `initialize_weights()` utility that applies initialization recursively to all linear layers in the model.


## 6. Training Setup

### 6.1 Trainer Features
Our `Part1ClassificationTrainer` supports:
- GPU acceleration
- Mixed precision training (FP16)
- Early stopping (patience-based)
- Learning rate scheduling (cosine annealing or reduce on plateau)
- Checkpointing (best and last model)
- TorchMetrics for tracking accuracy, precision, recall, F1
- Training history logging

### 6.2 Hyperparameters
- **Batch Size**: 32
- **Epochs**: 30 (with early stopping)
- **Learning Rate**: 1e-3
- **Optimizer**: Adam (weight decay 1e-4)
- **Dropout**: 0.5
- **Loss**: Cross-Entropy Loss


## 7. Experiments and Results

### 7.1 Parameter Inspection
We inspect both models using:
- `model.named_parameters()`
- `model.state_dict()`
- Parameter count: ~2.5k trainable parameters

### 7.2 Model Comparison
We compare Sequential vs Custom MLP and different initialization strategies. All models use Xavier initialization as default.

### 7.3 Evaluation Metrics
- Accuracy, Precision, Recall, F1-score
- Confusion Matrix
- ROC Curve
- Classification Report


## 8. Visualizations

All figures are saved to `figures/part1/`:
- Training/validation loss curves
- Training/validation accuracy curves
- Confusion matrices
- ROC curves
- Model comparison bar charts


## 9. Scientific Interpretation

### 9.1 Sequential vs Custom MLP
Both models perform comparably, as expected. The custom model offers more flexibility in the forward pass, while the sequential model is more concise.

### 9.2 Weight Initialization
Xavier initialization generally outperforms normal and constant initialization:
- **Constant**: Can lead to symmetry issues and slow convergence
- **Normal**: Can cause vanishing/exploding gradients
- **Xavier**: Keeps gradients stable through layers, leading to faster convergence and better performance

### 9.3 Training Behavior
- Early stopping prevents overfitting
- Dropout provides regularization
- Batch normalization stabilizes training


## 10. Limitations

- Only uses a small MLP architecture
- Limited to a single tabular dataset
- No hyperparameter tuning (fixed architecture)


## 11. Conclusion

In this part, we:
1. Explained PyTorch core concepts (`nn.Module`, parameters, state_dict, forward/backpropagation)
2. Loaded and preprocessed a real tabular dataset (Breast Cancer Wisconsin)
3. Implemented two MLP architectures (Sequential and Custom)
4. Inspected model parameters and state_dict
5. Compared three weight initialization strategies
6. Trained models with GPU acceleration, mixed precision, early stopping, and learning rate scheduling
7. Evaluated using appropriate metrics and generated visualizations
8. Saved and loaded model checkpoints

Our results demonstrate that a well-designed MLP with proper initialization and regularization can effectively solve tabular classification tasks, though it has limitations compared to more specialized models.


## 12. References

1. Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. AISTATS.
2. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. JMLR.
3. PyTorch Documentation: https://pytorch.org/docs/stable/index.html
