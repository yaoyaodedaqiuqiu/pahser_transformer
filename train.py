"""Training script with periodic tensor structure analysis."""

import os
import time
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from datasets import load_dataset
from transformers import GPT2TokenizerFast

from config import CONFIG
from model import SmallGPT
from tensor_analysis import analyze_layer


def get_lr_scheduler(optimizer, warmup_steps, total_steps):
    """Linear warmup then cosine decay."""
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + __import__("math").cos(__import__("math").pi * progress))
    return LambdaLR(optimizer, lr_lambda)


def load_wikitext2(tokenizer, context_length, split="train"):
    """Load and tokenize WikiText-2."""
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n".join([t for t in dataset["text"] if t.strip()])
    tokens = tokenizer.encode(text)
    tokens = torch.tensor(tokens, dtype=torch.long)
    # Chunk into sequences of context_length
    n_chunks = len(tokens) // (context_length + 1)
    tokens = tokens[: n_chunks * (context_length + 1)]
    tokens = tokens.view(n_chunks, context_length + 1)
    return tokens


def run_analysis(model, step, all_metrics):
    """Run tensor structure analysis on all linear layers."""
    print(f"  [Analysis] Running MPO analysis at step {step}...")
    t0 = time.time()

    layers = model.get_linear_layers()
    step_metrics = {}

    for name, weight in layers.items():
        shape_in, shape_out = model.get_reshape_config(name)
        metrics = analyze_layer(weight, shape_in, shape_out)
        step_metrics[name] = metrics

    all_metrics[step] = step_metrics

    # Save checkpoint
    save_path = os.path.join(CONFIG["save_dir"], f"metrics_step_{step}.pt")
    torch.save(all_metrics, save_path)

    dt = time.time() - t0
    print(f"  [Analysis] Done in {dt:.1f}s. Saved to {save_path}")


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(CONFIG["save_dir"], exist_ok=True)

    # Tokenizer
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

    # Data
    print("Loading WikiText-2...")
    train_data = load_wikitext2(tokenizer, CONFIG["context_length"], split="train")
    print(f"Training data: {train_data.shape[0]} sequences of length {CONFIG['context_length']}")

    # Model
    model = SmallGPT().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # Optimizer
    optimizer = AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=0.01)
    scheduler = get_lr_scheduler(optimizer, CONFIG["warmup_steps"], CONFIG["total_steps"])

    # Metrics storage
    all_metrics = {}

    # Initial analysis (step 0)
    model.eval()
    with torch.no_grad():
        run_analysis(model, 0, all_metrics)
    model.train()

    # Training loop
    batch_size = CONFIG["batch_size"]
    step = 0
    epoch = 0

    while step < CONFIG["total_steps"]:
        epoch += 1
        # Shuffle data each epoch
        perm = torch.randperm(train_data.shape[0])
        train_data_shuffled = train_data[perm]

        for i in range(0, len(train_data_shuffled) - batch_size + 1, batch_size):
            if step >= CONFIG["total_steps"]:
                break

            batch = train_data_shuffled[i : i + batch_size].to(device)
            x = batch[:, :-1]
            y = batch[:, 1:]

            logits, loss = model(x, y)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            step += 1

            if step % 100 == 0:
                print(
                    f"Step {step}/{CONFIG['total_steps']} | "
                    f"Loss: {loss.item():.4f} | "
                    f"LR: {scheduler.get_last_lr()[0]:.2e}"
                )

            # Periodic analysis
            if step % CONFIG["analyze_every"] == 0:
                model.eval()
                with torch.no_grad():
                    run_analysis(model, step, all_metrics)
                model.train()

    # Final save
    final_path = os.path.join(CONFIG["save_dir"], "metrics_final.pt")
    torch.save(all_metrics, final_path)
    print(f"Training complete. Final metrics saved to {final_path}")

    # Save model
    model_path = os.path.join(CONFIG["save_dir"], "model_final.pt")
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    train()
