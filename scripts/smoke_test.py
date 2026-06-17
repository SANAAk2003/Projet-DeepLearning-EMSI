import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tempfile
import torch
import warnings

warnings.filterwarnings("ignore")


def test_part1():
    print("\n=== Testing Part I: MLP & PyTorch Engineering ===\n")
    
    # 1. Import test
    from src.data.tabular import TabularDataManager
    from src.models.mlp import SequentialMLP, CustomMLP
    from src.trainers import Part1ClassificationTrainer
    from src.utils import inspect_parameters, initialize_weights
    print("✅ Part I: Imports successful!")
    
    # 2. Dataset test
    data_manager = TabularDataManager(
        dataset_name="breast_cancer",
        test_size=0.5,
        val_size=0.25,
        random_state=42
    )
    data_manager.preprocess()
    train_loader, val_loader, test_loader = data_manager.get_dataloaders(batch_size=4)
    print("✅ Part I: Data loading and preprocessing successful!")
    
    # 3. Model initialization test
    input_dim = data_manager.datasets["train"].X.shape[1]
    hidden_dims = [8]
    output_dim = 2
    model = SequentialMLP(input_dim, hidden_dims, output_dim, dropout=0.1)
    state_dict, total_params, trainable_params = inspect_parameters(model, print_summary=False)
    print("✅ Part I: Model initialization and parameter inspection successful!")
    
    # 4. Weight initialization test
    initialize_weights(model, "xavier")
    print("✅ Part I: Weight initialization successful!")
    
    # 5. Trainer test
    config = {
        "batch_size": 4,
        "epochs": 1,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "use_mixed_precision": False,
        "grad_clip": 1.0,
        "early_stopping_patience": 1,
        "scheduler": "cosine",
        "seed": 42,
        "device": "cpu",
        "num_classes": 2,
        "experiment_dir": tempfile.mkdtemp(),
        "experiment_name": "smoke_test_part1"
    }
    
    trainer = Part1ClassificationTrainer(model, config)
    trainer.train(train_loader, val_loader)
    trainer.evaluate(test_loader)
    print("✅ Part I: Training, validation, evaluation successful!")
    
    return True


def test_part2():
    print("\n=== Testing Part II: CNN & Computer Vision ===\n")
    
    # 1. Import test
    from src.data.fashion_mnist_manager import FashionMNISTManager
    from src.models.cnn import LeNet, ImprovedLeNet, compare_manual_and_pytorch
    print("✅ Part II: Imports successful!")
    
    # 2. Manual operations test
    compare_manual_and_pytorch()
    print("✅ Part II: Manual CNN operations test successful!")
    
    # 3. Dataset test
    data_manager = FashionMNISTManager(
        data_dir="./data",
        batch_size=4,
        num_workers=0,
        download=True
    )
    data_manager.load_data()
    train_loader, val_loader, test_loader = data_manager.get_dataloaders()
    print("✅ Part II: FashionMNIST data loading successful!")
    
    # 4. Model initialization test
    model = LeNet(num_classes=10)
    print("✅ Part II: LeNet initialization successful!")
    
    # 5. Quick forward pass
    X, _ = next(iter(train_loader))
    outputs = model(X)
    print("✅ Part II: Model forward pass successful!")
    
    return True


def test_part3():
    print("\n=== Testing Part III: RNN & Seq2Seq ===\n")
    
    # 1. Import test
    from src.data.imdb_dataset_manager import IMDBDatasetManager
    from src.models.rnn import RNNClassifier
    print("✅ Part III: Imports successful!")
    
    # 2. Dataset test
    data_manager = IMDBDatasetManager(
        min_freq=100,
        max_seq_len=10,
        max_samples=10
    )
    data_manager.load_and_preprocess()
    train_loader, val_loader, test_loader = data_manager.get_dataloaders(batch_size=2)
    print("✅ Part III: IMDb data loading successful!")
    
    # 3. Model initialization test
    model = RNNClassifier(
        vocab_size=len(data_manager.vocab),
        embed_dim=8,
        hidden_size=8,
        num_classes=2,
        cell_type="pytorch_lstm",
        dropout=0.1,
        bidirectional=False
    )
    print("✅ Part III: RNNClassifier initialization successful!")
    
    # 4. Quick forward pass
    X, lengths, y = next(iter(train_loader))
    outputs = model(X, lengths)
    print("✅ Part III: Model forward pass successful!")
    
    return True


def main():
    print("\n" + "="*70)
    print("Running Deep Learning Project Smoke Tests")
    print("="*70 + "\n")
    
    all_passed = True
    
    try:
        all_passed &= test_part1()
    except Exception as e:
        print(f"❌ Part I failed: {str(e)}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    try:
        all_passed &= test_part2()
    except Exception as e:
        print(f"❌ Part II failed: {str(e)}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    try:
        all_passed &= test_part3()
    except Exception as e:
        print(f"❌ Part III failed: {str(e)}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    print("\n" + "="*70)
    if all_passed:
        print("✅ ALL SMOKE TESTS PASSED!")
    else:
        print("❌ SOME SMOKE TESTS FAILED!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
