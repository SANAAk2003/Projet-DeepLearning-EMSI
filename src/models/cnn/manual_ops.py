import torch
import torch.nn as nn
import torch.nn.functional as F


def manual_cross_correlation_2d(
    X: torch.Tensor,
    K: torch.Tensor,
    padding: int = 0,
    stride: int = 1
) -> torch.Tensor:
    """
    Manual implementation of 2D cross-correlation.
    
    Args:
        X: Input tensor of shape (N, C, H, W)
        K: Kernel tensor of shape (out_channels, in_channels, kH, kW)
        padding: Padding size
        stride: Stride size
        
    Returns:
        Output tensor after cross-correlation
    """
    # Add padding
    if padding > 0:
        X = F.pad(X, (padding, padding, padding, padding))
        
    N, C, H, W = X.shape
    out_channels, in_channels, kH, kW = K.shape
    
    # Compute output dimensions
    outH = (H - kH) // stride + 1
    outW = (W - kW) // stride + 1
    
    # Initialize output
    output = torch.zeros((N, out_channels, outH, outW), device=X.device, dtype=X.dtype)
    
    # Perform cross-correlation
    for i in range(outH):
        for j in range(outW):
            # Get the region from input
            region = X[:, :, i*stride:i*stride + kH, j*stride:j*stride + kW]
            # Compute dot product with kernel
            for k in range(out_channels):
                output[:, k, i, j] = (region * K[k]).sum(dim=(1, 2, 3))
                
    return output


def manual_max_pool_2d(
    X: torch.Tensor,
    kernel_size: int = 2,
    stride: int = 2
) -> torch.Tensor:
    """
    Manual implementation of 2D max pooling.
    
    Args:
        X: Input tensor of shape (N, C, H, W)
        kernel_size: Pooling kernel size
        stride: Pooling stride
        
    Returns:
        Output tensor after max pooling
    """
    N, C, H, W = X.shape
    
    # Compute output dimensions
    outH = (H - kernel_size) // stride + 1
    outW = (W - kernel_size) // stride + 1
    
    # Initialize output
    output = torch.zeros((N, C, outH, outW), device=X.device, dtype=X.dtype)
    
    # Perform max pooling
    for i in range(outH):
        for j in range(outW):
            region = X[:, :, i*stride:i*stride + kernel_size, j*stride:j*stride + kernel_size]
            output[:, :, i, j] = region.max(dim=2)[0].max(dim=2)[0]
            
    return output


def manual_avg_pool_2d(
    X: torch.Tensor,
    kernel_size: int = 2,
    stride: int = 2
) -> torch.Tensor:
    """
    Manual implementation of 2D average pooling.
    
    Args:
        X: Input tensor of shape (N, C, H, W)
        kernel_size: Pooling kernel size
        stride: Pooling stride
        
    Returns:
        Output tensor after average pooling
    """
    N, C, H, W = X.shape
    
    # Compute output dimensions
    outH = (H - kernel_size) // stride + 1
    outW = (W - kernel_size) // stride + 1
    
    # Initialize output
    output = torch.zeros((N, C, outH, outW), device=X.device, dtype=X.dtype)
    
    # Perform average pooling
    for i in range(outH):
        for j in range(outW):
            region = X[:, :, i*stride:i*stride + kernel_size, j*stride:j*stride + kernel_size]
            output[:, :, i, j] = region.mean(dim=(2, 3))
            
    return output


def compare_manual_and_pytorch() -> None:
    """
    Compare manual implementations with PyTorch built-ins.
    """
    # Test data
    X = torch.randn(1, 1, 5, 5)  # (N, C, H, W)
    K = torch.randn(1, 1, 3, 3)  # (out_channels, in_channels, kH, kW)
    
    # Test cross-correlation
    print("Testing Cross Correlation...")
    manual_out = manual_cross_correlation_2d(X, K, padding=0, stride=1)
    torch_out = F.conv2d(X, K, padding=0, stride=1)
    print(f"Max difference: {torch.max(torch.abs(manual_out - torch_out)):.6f}")
    print("Cross Correlation Test PASSED!\n" if torch.allclose(manual_out, torch_out, rtol=1e-3) else "Test FAILED!\n")
    
    # Test max pooling
    print("Testing Max Pooling...")
    manual_out = manual_max_pool_2d(X, kernel_size=2, stride=2)
    torch_out = F.max_pool2d(X, kernel_size=2, stride=2)
    print(f"Max difference: {torch.max(torch.abs(manual_out - torch_out)):.6f}")
    print("Max Pooling Test PASSED!\n" if torch.allclose(manual_out, torch_out, rtol=1e-3) else "Test FAILED!\n")
    
    # Test average pooling
    print("Testing Average Pooling...")
    manual_out = manual_avg_pool_2d(X, kernel_size=2, stride=2)
    torch_out = F.avg_pool2d(X, kernel_size=2, stride=2)
    print(f"Max difference: {torch.max(torch.abs(manual_out - torch_out)):.6f}")
    print("Average Pooling Test PASSED!\n" if torch.allclose(manual_out, torch_out, rtol=1e-3) else "Test FAILED!\n")
