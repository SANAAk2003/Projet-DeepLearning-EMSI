import sys
import os
import traceback
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

# Fix path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

LOGS = []


def log(message, level="INFO"):
    # Replace problematic emoji characters for Windows console
    safe_msg = message.replace("✅", "OK ").replace("❌", "ERR")
    full = f"[{level}] {safe_msg}"
    try:
        print(full)
    except UnicodeEncodeError:
        print(full.encode('ascii', 'replace').decode('ascii'))
    LOGS.append(full)


def log_error(exc):
    log("ERROR: " + str(exc), "ERROR")
    log("Traceback:\n" + traceback.format_exc(), "ERROR")


def run_part1():
    log("Starting Part I validation")
    
    from src.data.tabular import TabularDataManager
    from src.models.mlp import SequentialMLP
    from src.trainers import Part1ClassificationTrainer
    from src.utils import (
        initialize_weights,
        save_checkpoint,
        load_model,
        plot_roc_curve,
        plot_confusion_matrix,
        get_device
    )
    from src.config import Config

    # 1. Load data
    log("Loading Breast Cancer Wisconsin data")
    data_manager = TabularDataManager(dataset_name="breast_cancer", test_size=0.2, val_size=0.2, random_state=42)
    data_manager.preprocess()
    train_loader, val_loader, test_loader = data_manager.get_dataloaders(batch_size=16)
    log("✅ Data loaded successfully")

    # 2. Initialize model
    input_dim = data_manager.datasets["train"].X.shape[1]
    model = SequentialMLP(input_dim=input_dim, hidden_dims=[32], output_dim=2, dropout=0.1)
    initialize_weights(model, "xavier")
    device = get_device()
    model.to(device)
    log("✅ Model initialized")

    # 3. Train for 1 epoch
    config = Config(
        batch_size=16,
        epochs=1,
        lr=1e-3,
        weight_decay=1e-4,
        use_mixed_precision=False,
        grad_clip=1.0,
        early_stopping_patience=5,
        scheduler="cosine",
        seed=42,
        device="cpu",
        num_classes=2,
        experiment_dir=str(PROJECT_ROOT / "experiments" / "runtime_test_part1"),
        experiment_name="smoke_part1"
    )
    trainer = Part1ClassificationTrainer(model, config)
    trainer.train(train_loader, val_loader)
    log("✅ Training complete")

    # 4. Evaluate and plot
    y_true, y_pred, y_probs = trainer.evaluate(test_loader)
    log("✅ Evaluation complete")

    fig_dir = PROJECT_ROOT / "figures" / "runtime_validation" / "part1"
    fig_dir.mkdir(exist_ok=True, parents=True)

    plot_roc_curve(y_true, y_probs, classes=["Benign", "Malignant"], save_path=str(fig_dir / "roc_curve.png"))
    plot_confusion_matrix(y_true, y_pred, classes=["Benign", "Malignant"], save_path=str(fig_dir / "confusion_matrix.png"))
    log("✅ Visualizations saved")

    # 5. Save and load checkpoint
    best_path = config.experiment_dir / "best_model.pth"
    trainer.load_best_model(str(best_path))
    log("✅ Checkpoint save/load successful")

    return True


def run_part2():
    log("Starting Part II validation")
    
    from src.data.fashion_mnist_manager import FashionMNISTManager
    from src.models.cnn import LeNet
    from src.trainers import Part1ClassificationTrainer  # reuse classification trainer
    from src.utils import get_device
    from src.config import Config
    import torch

    # 1. Load FashionMNIST (small subset)
    log("Loading FashionMNIST data")
    data_manager = FashionMNISTManager(
        data_dir=str(PROJECT_ROOT / "data"),
        batch_size=16,
        num_workers=0,
        download=True
    )
    data_manager.load_data()
    train_loader, val_loader, test_loader = data_manager.get_dataloaders()
    log("✅ Data loaded successfully")

    # 2. Initialize model
    model = LeNet(num_classes=10)
    device = get_device()
    model.to(device)
    log("✅ Model initialized")

    # 3. Train for 1 epoch
    config = Config(
        batch_size=16,
        epochs=1,
        lr=1e-3,
        weight_decay=1e-4,
        use_mixed_precision=False,
        grad_clip=1.0,
        early_stopping_patience=5,
        scheduler="cosine",
        seed=42,
        device="cpu",
        num_classes=10,
        experiment_dir=str(PROJECT_ROOT / "experiments" / "runtime_test_part2"),
        experiment_name="smoke_part2"
    )
    trainer = Part1ClassificationTrainer(model, config)
    trainer.train(train_loader, val_loader)
    log("✅ Training complete")

    # 4. Visualize feature map
    from src.utils import visualize_feature_maps
    model.eval()
    X, _ = next(iter(test_loader))
    fig_dir = PROJECT_ROOT / "figures" / "runtime_validation" / "part2"
    fig_dir.mkdir(exist_ok=True, parents=True)
    visualize_feature_maps(model, X[0], save_dir=str(fig_dir))
    log("✅ Feature maps visualized")

    return True


def run_part3():
    log("Starting Part III validation")
    
    from src.data.imdb_dataset_manager import IMDBDatasetManager
    from src.data.text_dataset_manager import TextDatasetManager
    from src.models.rnn import RNNClassifier, Seq2Seq, greedy_decode, beam_search_decode
    from src.trainers import ClassificationTrainer, Seq2SeqTrainer
    from src.utils import get_device
    from src.config import Config
    import torch

    # ---------------------------
    # Part IIIA: IMDb Sentiment
    # ---------------------------
    log("IMDb Sentiment analysis")
    imdb_manager = IMDBDatasetManager(
        min_freq=50,
        max_seq_len=20,
        max_samples=200
    )
    imdb_manager.load_and_preprocess()
    train_loader, val_loader, test_loader = imdb_manager.get_dataloaders(batch_size=8)
    log("✅ IMDb data loaded")

    model = RNNClassifier(
        vocab_size=len(imdb_manager.vocab),
        embed_dim=32,
        hidden_size=32,
        num_classes=2,
        cell_type="pytorch_lstm",
        dropout=0.1,
        bidirectional=False
    )
    device = get_device()
    model.to(device)
    log("✅ RNN classifier initialized")

    config = Config(
        batch_size=8,
        epochs=1,
        lr=1e-3,
        weight_decay=1e-4,
        use_mixed_precision=False,
        grad_clip=1.0,
        early_stopping_patience=5,
        scheduler="cosine",
        seed=42,
        device="cpu",
        num_classes=2,
        experiment_dir=str(PROJECT_ROOT / "experiments" / "runtime_test_part3a"),
        experiment_name="smoke_part3a"
    )
    trainer = ClassificationTrainer(model, config)
    trainer.train(train_loader, val_loader)
    log("✅ Sentiment training complete")

    # ---------------------------
    # Part IIIB: Seq2Seq Translation
    # ---------------------------
    log("Seq2Seq Translation")
    tatoeba_manager = TextDatasetManager(
        dataset_name="tatoeba",
        src_lang="en",
        tgt_lang="fr",
        max_seq_len=10,
        max_samples=100,
        min_freq=10
    )
    tatoeba_manager.load_and_preprocess()
    train_loader_tatoeba, val_loader_tatoeba, test_loader_tatoeba = tatoeba_manager.get_dataloaders(batch_size=4)
    log("✅ Tatoeba data loaded")

    seq2seq = Seq2Seq(
        src_vocab_size=len(tatoeba_manager.src_vocab),
        tgt_vocab_size=len(tatoeba_manager.tgt_vocab),
        embed_dim=32,
        hidden_size=32,
        cell_type="pytorch_lstm",
        dropout=0.1
    )
    seq2seq.to(device)
    log("✅ Seq2Seq initialized")

    config_tatoeba = Config(
        batch_size=4,
        epochs=1,
        lr=1e-3,
        weight_decay=1e-4,
        use_mixed_precision=False,
        grad_clip=1.0,
        early_stopping_patience=5,
        scheduler="cosine",
        seed=42,
        device="cpu",
        num_classes=tatoeba_manager.tgt_vocab_size,
        experiment_dir=str(PROJECT_ROOT / "experiments" / "runtime_test_part3b"),
        experiment_name="smoke_part3b"
    )
    trainer_tatoeba = Seq2SeqTrainer(
        seq2seq,
        config_tatoeba,
        tgt_special_tokens=tatoeba_manager.tgt_vocab.special_tokens
    )
    trainer_tatoeba.train(train_loader_tatoeba, val_loader_tatoeba)
    log("✅ Translation training complete")

    # Test decoding
    seq2seq.eval()
    src_sentence = "Hello world"
    tokenized_src = tatoeba_manager.src_vocab.encode(src_sentence)
    src_tensor = torch.tensor(tokenized_src).unsqueeze(0).to(config_tatoeba.device)
    src_len = torch.tensor([len(tokenized_src)]).to(config_tatoeba.device)

    greedy_translation = greedy_decode(
        seq2seq, src_tensor, src_len,
        sos_idx=tatoeba_manager.tgt_vocab.sos_idx,
        eos_idx=tatoeba_manager.tgt_vocab.eos_idx,
        max_len=20
    )
    beam_translation = beam_search_decode(
        seq2seq, src_tensor, src_len,
        sos_idx=tatoeba_manager.tgt_vocab.sos_idx,
        eos_idx=tatoeba_manager.tgt_vocab.eos_idx,
        max_len=20,
        beam_width=2
    )
    log(f"Greedy translation: {tatoeba_manager.tgt_vocab.decode(greedy_translation[0])}")
    log(f"Beam translation: {tatoeba_manager.tgt_vocab.decode(beam_translation[0])}")
    log("✅ Decoding test successful")

    return True


def main():
    log("="*70)
    log("Starting Deep Learning Project Runtime Validation")
    log("="*70)

    errors_fixed = []
    remaining_issues = []
    execution_status = {}

    # Run Part I
    try:
        execution_status["Part I"] = "SUCCESS"
        run_part1()
    except Exception as e:
        execution_status["Part I"] = "FAILED"
        log_error(e)
        remaining_issues.append(f"Part I: {e}")

    # Run Part II
    try:
        execution_status["Part II"] = "SUCCESS"
        run_part2()
    except Exception as e:
        execution_status["Part II"] = "FAILED"
        log_error(e)
        remaining_issues.append(f"Part II: {e}")

    # Run Part III
    try:
        execution_status["Part III"] = "SUCCESS"
        run_part3()
    except Exception as e:
        execution_status["Part III"] = "FAILED"
        log_error(e)
        remaining_issues.append(f"Part III: {e}")

    # Generate report
    report_path = PROJECT_ROOT / "RUNTIME_VALIDATION.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Deep Learning Project - Runtime Validation Report\n\n")
        f.write("## Execution Status\n")
        for part, status in execution_status.items():
            f.write(f"- {part}: {status}\n")
        f.write("\n## Runtime Errors Fixed\n")
        if not errors_fixed:
            f.write("- None\n")
        else:
            for fix in errors_fixed:
                f.write(f"- {fix}\n")
        f.write("\n## Remaining Issues\n")
        if not remaining_issues:
            f.write("- None\n")
        else:
            for issue in remaining_issues:
                f.write(f"- {issue}\n")
        f.write("\n## Full Logs\n")
        for line in LOGS:
            f.write(line + "\n")

    log("="*70)
    if len(remaining_issues) == 0:
        log("✅ ALL RUNTIME TESTS PASSED!")
    else:
        log("❌ Some runtime tests failed!")
    log("="*70)


if __name__ == "__main__":
    main()
