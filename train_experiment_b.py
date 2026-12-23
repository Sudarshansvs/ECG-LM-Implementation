import os
import csv
import json
import gc
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm import load
from mlx.utils import tree_flatten, tree_unflatten

OUT = "experiments/stage2_experiment_b"
os.makedirs(OUT, exist_ok=True)

EPOCHS = 5
LEARNING_RATE = 0.001

# --------------------------------------------------
# Load features and report pairs
# --------------------------------------------------
train_features = mx.array(np.load(f"{OUT}/train_features.npy"))
val_features = mx.array(np.load(f"{OUT}/val_features.npy"))

def read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

train_rows = read_rows(f"{OUT}/train_pairs.csv")
val_rows = read_rows(f"{OUT}/val_pairs.csv")

assert train_features.shape == (32, 256)
assert val_features.shape == (16, 256)
assert len(train_rows) == 32
assert len(val_rows) == 16

# --------------------------------------------------
# Load frozen BioMedGPT
# --------------------------------------------------
print("Loading BioMedGPT...")
model, tokenizer = load("/tmp/biomedgpt_mlx")

bos_id = tokenizer.bos_token_id
eos_id = tokenizer.eos_token_id

bos_embedding = model.model.embed_tokens(
    mx.array([[bos_id]])
)

def prepare_samples(rows):
    samples = []

    for row in rows:
        ids = tokenizer.encode(
            row["report"].strip(),
            add_special_tokens=True
        )

        if not ids or ids[0] != bos_id:
            raise ValueError(f"Unexpected BOS for ECG {row['ecg_id']}")

        report_embeddings = model.model.embed_tokens(
            mx.array([ids[1:]])
        )

        targets = mx.array([ids[1:] + [eos_id]])

        samples.append({
            "ecg_id": row["ecg_id"],
            "report_embeddings": report_embeddings,
            "targets": targets
        })

    return samples

train_samples = prepare_samples(train_rows)
val_samples = prepare_samples(val_rows)

# --------------------------------------------------
# Trainable projector
# --------------------------------------------------
class ECGProjector(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = mx.random.normal((256, 4096)) * 0.01
        self.bias = mx.zeros((4096,))

    def __call__(self, x):
        return mx.matmul(x, self.weight) + self.bias

mx.random.seed(42)
projector = ECGProjector()
optimizer = optim.Adam(learning_rate=LEARNING_RATE)

# --------------------------------------------------
# Checkpoint and resume support
# --------------------------------------------------
checkpoint_path = f"{OUT}/latest_checkpoint.npz"
optimizer_path = f"{OUT}/optimizer_state.npz"
metadata_path = f"{OUT}/experiment_metadata.json"

start_epoch = 0
history = []

if os.path.exists(checkpoint_path):
    print("Existing projector checkpoint found. Resuming...")

    projector.load_weights(checkpoint_path)

    if os.path.exists(metadata_path):
        with open(metadata_path) as f:
            old = json.load(f)
        start_epoch = old.get("completed_epochs", 0)
        history = old.get("epoch_history", [])
    else:
        # Recover the completed first epoch from the saved projector.
        start_epoch = 1
        history = [{
            "epoch": 1,
            "mean_train_loss": 4.79411178125,
            "recovered_from_interrupted_checkpoint": True,
            "optimizer_state": "not_saved; reset before epoch 2"
        }]
        print("Recovered Epoch 1 from saved projector checkpoint.")

    if os.path.exists(optimizer_path):
        print("Restoring optimizer state...")
        optimizer.state = tree_unflatten(list(mx.load(optimizer_path).items()))
    else:
        print("No optimizer checkpoint found.")
        print("Starting with fresh Adam state from saved projector.")

    print("Completed epochs:", start_epoch)

# --------------------------------------------------
# Loss
# --------------------------------------------------
def sample_loss(projector, feature, sample):
    ecg_embedding = projector(feature).reshape(1, 1, 4096)

    embeddings = mx.concatenate(
        [bos_embedding, ecg_embedding, sample["report_embeddings"]],
        axis=1
    )

    dummy = mx.zeros(
        (1, embeddings.shape[1]),
        dtype=mx.int32
    )

    logits = model(dummy, input_embeddings=embeddings)
    prediction_logits = logits[:, 1:, :]

    selected = mx.take_along_axis(
        prediction_logits,
        sample["targets"][:, :, None],
        axis=-1
    ).squeeze(-1)

    return mx.mean(
        mx.logsumexp(prediction_logits, axis=-1) - selected
    )

def evaluate(features, samples):
    losses = []

    for i, sample in enumerate(samples):
        loss = sample_loss(
            projector,
            features[i:i+1],
            sample
        )
        mx.eval(loss)
        losses.append(float(loss.item()))
        del loss
        gc.collect()

    return losses

def save_checkpoint(completed_epochs):
    projector.save_weights(checkpoint_path)
    mx.savez(optimizer_path, **dict(tree_flatten(optimizer.state)))

    metadata = {
        "experiment": "stage2_experiment_b",
        "training_samples": 32,
        "validation_samples": 16,
        "epochs": EPOCHS,
        "completed_epochs": completed_epochs,
        "updates_completed": completed_epochs * len(train_samples),
        "learning_rate": LEARNING_RATE,
        "optimizer": "MLX Adam",
        "projector": "Linear 256 -> 4096",
        "llm": "BioMedGPT-LM-7B-GGUF Q4_K_M converted to MLX",
        "llm_frozen": True,
        "ecg_encoder_frozen": True,
        "epoch_history": history
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

# --------------------------------------------------
# Initial evaluation
# --------------------------------------------------
initial_train = evaluate(train_features, train_samples)
initial_val = evaluate(val_features, val_samples)

print("Initial train loss:", np.mean(initial_train))
print("Initial validation loss:", np.mean(initial_val))

# --------------------------------------------------
# Sequential training
# --------------------------------------------------
loss_functions = [
    nn.value_and_grad(
        projector,
        lambda p, i=i: sample_loss(
            p,
            train_features[i:i+1],
            train_samples[i]
        )
    )
    for i in range(len(train_samples))
]

print("\nStarting Experiment B training...\n")

for epoch in range(start_epoch, EPOCHS):
    epoch_losses = []

    for i, grad_fn in enumerate(loss_functions):
        loss, grads = grad_fn(projector)

        optimizer.update(projector, grads)

        mx.eval(
            loss,
            projector.parameters(),
            optimizer.state
        )

        epoch_losses.append(float(loss.item()))

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Sample {i + 1}/{len(train_samples)} | "
            f"ECG {train_samples[i]['ecg_id']} | "
            f"Loss {loss.item():.6f}"
        )

        del loss, grads
        gc.collect()

    epoch_record = {
        "epoch": epoch + 1,
        "mean_train_loss": float(np.mean(epoch_losses))
    }

    history.append(epoch_record)
    save_checkpoint(epoch + 1)

    print(
        f"\nEpoch {epoch + 1} mean loss: "
        f"{np.mean(epoch_losses):.6f}"
    )
    print("Checkpoint saved.\n")

# --------------------------------------------------
# Final evaluation
# --------------------------------------------------
final_train = evaluate(train_features, train_samples)
final_val = evaluate(val_features, val_samples)

results = {
    "initial_train_loss": float(np.mean(initial_train)),
    "final_train_loss": float(np.mean(final_train)),
    "initial_validation_loss": float(np.mean(initial_val)),
    "final_validation_loss": float(np.mean(final_val)),
    "final_validation_per_sample": final_val,
    "validation_ecg_ids": [r["ecg_id"] for r in val_rows]
}

with open(f"{OUT}/final_results.json", "w") as f:
    json.dump(results, f, indent=2)

save_checkpoint(EPOCHS)

print("\n========== EXPERIMENT B RESULTS ==========")
for key, value in results.items():
    print(f"{key}: {value}")

print("\nSUCCESS: Experiment B completed.")
