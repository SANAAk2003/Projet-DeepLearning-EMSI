# Part II: CNN and Computer Vision - Deep Learning Final Project

**Institution**: EMSI Casablanca  
**Program**: Informatique  
**Module**: Deep Learning  
**Academic Year**: 2025-2026  


## 1. Introduction

This report covers Part II of our Deep Learning final project, focusing on Convolutional Neural Networks (CNNs) and computer vision using the FashionMNIST dataset. We implement manual CNN operations, build LeNet and an improved LeNet, and compare CNNs with MLPs on FashionMNIST.


## 2. Theoretical Background

### 2.1 Why MLP is Unsuitable for Images
- **Loss of spatial information**: MLPs flatten images into vectors, ignoring 2D spatial structure.
- **Too many parameters**: For 28x28 grayscale images, the first hidden layer would require 784*N parameters, which grows rapidly with image size.
- **No translation invariance**: MLPs must re-learn patterns at every position.

### 2.2 Local Receptive Fields
- Convolutional layers connect each neuron to a small local region (receptive field) of the input, preserving spatial locality.

### 2.3 Weight Sharing
- The same filter/kernel is used across the entire image, drastically reducing the number of parameters and enabling translation invariance.

### 2.4 Padding
- Adds pixels around the input to preserve spatial dimensions after convolution.
- Types: Same (pad to keep size), Valid (no padding, shrinks size).

### 2.5 Stride
- Step size of the kernel as it slides across the input. Larger strides reduce output size more.

### 2.6 Pooling
- Reduces spatial dimensions of feature maps while preserving key information.
- **Max pooling**: Takes maximum value in each patch.
- **Average pooling**: Takes average value in each patch.

### 2.7 Multi-Channel Convolution
- Kernels have the same number of channels as the input, combining information across channels.
- Output depth equals the number of kernels used.

### 2.8 1x1 Convolution
- Reduces or increases the number of channels (depth-wise feature transformation) without changing spatial dimensions.

### 2.9 LeNet Architecture
- Classic CNN from 1998, designed for handwritten digit recognition (MNIST).
- Architecture: Conv → Pool → Conv → Pool → FC → FC → FC.


## 3. Methodology

### 3.1 Dataset
- **FashionMNIST**: 70,000 grayscale 28x28 images of 10 clothing items.
- Split: 54k train, 6k val, 10k test.
- Preprocessing: Normalization with mean 0.2860, std 0.3530.

### 3.2 Manual CNN Operations
- **Cross-correlation 2D**: Manual implementation to understand the core operation.
- **Max pooling**: Manual implementation to reduce spatial dimensions.
- **Average pooling**: Manual implementation.
- **Comparison**: Verify our manual implementations match PyTorch's built-in functions.

### 3.3 Models
1. **MLP**: Baseline model for comparison.
2. **LeNet**: Classic architecture adapted for FashionMNIST.
3. **Improved LeNet**: LeNet with batch norm, more channels, 1x1 convolution, dropout.


## 4. Experiments

### 4.1 MLP vs CNN Comparison
- Compare training time, accuracy, F1, parameter count between MLP, LeNet, and Improved LeNet.

### 4.2 Ablation Studies
- Padding, stride, pooling, number of filters, kernel sizes, 1x1 convolution, depth.

### 4.3 Feature Visualization
- Visualize learned kernels from convolutional layers.
- Visualize feature maps to see what patterns each kernel detects.


## 5. Results and Visualizations

All figures are saved to `figures/part2/`:
- Training/validation loss curves.
- Training/validation accuracy curves.
- Confusion matrices for each model.
- Kernel visualizations.
- Feature map visualizations.
- Model comparison charts.


## 6. Scientific Interpretation

### 6.1 CNN Advantages over MLP
- **Better accuracy**: CNNs leverage spatial structure, outperforming MLPs on image tasks.
- **Fewer parameters**: Weight sharing reduces parameter count drastically.
- **Translation invariance**: CNNs recognize patterns regardless of position.

### 6.2 Improved LeNet Benefits
- **Batch normalization**: Stabilizes training and speeds convergence.
- **Dropout**: Reduces overfitting.
- **1x1 convolution**: Enables efficient channel-wise transformations.


## 7. Limitations
- Only tested on FashionMNIST.
- No data augmentation.
- Limited hyperparameter search.
- No modern architectures (e.g., ResNet, VGG).


## 8. Conclusion

In this part, we:
1. Explained CNN fundamentals (receptive fields, weight sharing, pooling, padding, stride, etc.).
2. Implemented manual cross-correlation, max pooling, average pooling, and compared with PyTorch.
3. Built LeNet and an improved LeNet.
4. Compared MLP vs CNN on FashionMNIST.
5. Visualized learned kernels and feature maps.

CNNs clearly outperform MLPs on image tasks, demonstrating the effectiveness of leveraging spatial structure and weight sharing.


## 9. References
- LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. Proceedings of the IEEE.
- PyTorch Documentation: https://pytorch.org/docs/stable/index.html
- Xiao, H., Rasul, K., & Vollgraf, R. (2017). Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.
