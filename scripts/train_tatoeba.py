import torch
import torch.nn as nn
import torch.optim as optim

from src.data.text_dataset_manager import TextDatasetManager
from src.models.rnn.seq2seq import Encoder, Decoder, Seq2Seq
from src.trainers.seq2seq_trainer import Seq2SeqTrainer


def main():
    # Configuration
    config = {
        "dataset": {
            "dataset_name": "tatoeba",
            "lang_pair": "fra-eng",
            "src_lang": "fr",
            "trg_lang": "en",
            "min_freq": 2,
            "max_samples": 10000  # Small for quick testing, remove for full dataset
        },
        "model": {
            "encoder": {
                "embed_dim": 256,
                "hidden_size": 512,
                "num_layers": 2,
                "dropout": 0.5,
                "cell_type": "lstm",
                "bidirectional": False
            },
            "decoder": {
                "embed_dim": 256,
                "hidden_size": 512,
                "num_layers": 2,
                "dropout": 0.5,
                "cell_type": "lstm"
            },
            "teacher_forcing_ratio": 0.5
        },
        "training": {
            "batch_size": 64,
            "epochs": 10,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "grad_clip": 1.0,
            "seed": 42,
            "device": "auto"
        },
        "logging": {
            "experiment_dir": "./experiments",
            "experiment_name": "tatoeba_seq2seq"
        }
    }
    
    # Load dataset
    print("Loading dataset...")
    data_manager = TextDatasetManager(**config["dataset"])
    data_manager.load_and_preprocess()
    train_loader, val_loader, test_loader = data_manager.get_dataloaders(
        batch_size=config["training"]["batch_size"]
    )
    print(f"Source vocab size: {len(data_manager.src_vocab)}")
    print(f"Target vocab size: {len(data_manager.trg_vocab)}")
    
    # Initialize encoder and decoder
    print("Initializing model...")
    encoder = Encoder(
        vocab_size=len(data_manager.src_vocab),
        **config["model"]["encoder"]
    )
    decoder = Decoder(
        vocab_size=len(data_manager.trg_vocab),
        **config["model"]["decoder"]
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Seq2Seq(
        encoder=encoder,
        decoder=decoder,
        device=device,
        teacher_forcing_ratio=config["model"]["teacher_forcing_ratio"]
    )
    
    # Loss and optimizer
    pad_idx = data_manager.trg_vocab.token2idx[data_manager.trg_vocab.pad_token]
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = optim.Adam(model.parameters(), lr=config["training"]["lr"], weight_decay=config["training"]["weight_decay"])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    
    # Initialize trainer
    trainer_config = {**config["training"], **config["logging"], "pad_idx": pad_idx}
    trainer = Seq2SeqTrainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        config=trainer_config,
        src_vocab=data_manager.src_vocab,
        trg_vocab=data_manager.trg_vocab
    )
    
    # Train
    print("Starting training...")
    trainer.train(train_loader, val_loader)
    
    # Evaluate on test set (simplified)
    print("Evaluating on test set...")
    # (You could add test evaluation here)


if __name__ == "__main__":
    main()
