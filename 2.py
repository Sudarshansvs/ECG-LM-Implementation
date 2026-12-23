import os
import csv
import json
import gc
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm import load

OUT = "experiments/stage2_multisample"
os.makedirs(OUT, exist_ok=True)

# 1. Load features and reports
train_features = mx.array(np.load(f"{OUT}/train_features.npy"))
val_features = mx.array(np.load(f"{OUT}/val_features.npy"))

def read_reports(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

train_rows = read_reports(f"{OUT}/train_pairs.csv")
val_rows = read_reports(f"{OUT}/val_pairs.csv")

# 2. Load BioMedGPT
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

# 3. Shared projector
class ECGProjector(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = mx.random.normal((256, 4096)) * 0.01
        self.bias = mx.zeros((4096,))

    def __call__(self, x):
        return mx.matmul(x, self.weight) + self.bias

mx.random.seed(42)
projector = ECGProjector()
optimizer = optim.Adam(learning_rate=0.001)

# Save initial state before training.
weights_path = f"{OUT}/projector_4sample_sequential.safetensors"
projector.save_weights(weights_path)

# 4. Single-sample autoregressive loss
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

# 5. Initial evaluation
initial_train = evaluate(train_features, train_samples)
initial_val = evaluate(val_features, val_samples)

print("Initial train loss:", np.mean(initial_train))
print("Initial validation loss:", np.mean(initial_val))

# 6. Sequential training
history = []
loss_and_grad_functions = [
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

print("\nStarting sequential training...\n")

for epoch in range(5):
    epoch_losses = []

    for i, grad_fn in enumerate(loss_and_grad_functions):
        loss, grads = grad_fn(projector)

        optimizer.update(projector, grads)

        mx.eval(
            loss,
            projector.parameters(),
            optimizer.state
        )

        value = float(loss.item())
        epoch_losses.append(value)
        history.append(value)

        # Save after every update.
        projector.save_weights(weights_path)

        print(
            f"Epoch {epoch + 1}/5 | "
            f"Sample {i + 1}/4 | "
            f"ECG ID {train_samples[i]['ecg_id']} | "
            f"Loss {value:.6f}"
        )

        del loss, grads
        gc.collect()

    print(
        f"Epoch {epoch + 1} mean loss: "
        f"{np.mean(epoch_losses):.6f}\n"
    )

# 7. Final evaluation
final_train = evaluate(train_features, train_samples)
final_val = evaluate(val_features, val_samples)

metadata = {
    "experiment": "stage2_multisample_4train_2val_sequential",
    "training_ecg_ids": [r["ecg_id"] for r in train_rows],
    "validation_ecg_ids": [r["ecg_id"] for r in val_rows],
    "epochs": 5,
    "updates": 20,
    "batch_size": 1,
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "llm_frozen": True,
    "ecg_encoder_frozen": True,
    "initial_train_loss": float(np.mean(initial_train)),
    "final_train_loss": float(np.mean(final_train)),
    "initial_validation_loss": float(np.mean(initial_val)),
    "final_validation_loss": float(np.mean(final_val)),
    "training_loss_history": history,
    "final_validation_losses_per_sample": final_val,
    "weights_file": os.path.basename(weights_path)
}

with open(f"{OUT}/sequential_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\n========== FINAL RESULTS ==========")
print("Initial train:", np.mean(initial_train))
print("Final train:", np.mean(final_train))
print("Initial validation:", np.mean(initial_val))
print("Final validation:", np.mean(final_val))
print("Validation per sample:", final_val)
print("\nSUCCESS: Sequential experiment completed.")