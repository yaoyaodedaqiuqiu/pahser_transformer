"""Configuration for tensor phase transition experiments."""

CONFIG = {
    # Model
    "n_layers": 6,
    "d_model": 256,
    "n_heads": 4,
    "d_ff": 1024,
    "vocab_size": 50257,
    "context_length": 512,

    # Training
    "batch_size": 32,
    "lr": 3e-4,
    "total_steps": 20000,
    "warmup_steps": 1000,

    # Analysis
    "analyze_every": 200,  # analyze every N steps
    "save_dir": "results/",

    # Tensor reshape configs — use 4-site decomposition for more balanced bonds
    # d_model=256 = 4 * 4 * 4 * 4
    "reshape_256": [4, 4, 4, 4],
    # d_ff=1024 = 4 * 4 * 4 * 16
    "reshape_1024": [4, 4, 4, 16],
}
