import json
import time
import resource
from pathlib import Path

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm import load


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_PATH = "/tmp/biomedgpt_mlx"
EMBEDDING_DIR = Path("data/processed/ecg_embeddings")
TOKEN_DIR = Path("data/processed/stage2_tokenized")
OUT = Path("experiments/stage2_multi_record_pilot")

SEED = 42
TRAIN_RECORDS = 32
VAL_RECORDS = 8
EPOCHS = 3
ACCUMULATION_STEPS = 4
LEARNING_RATE = 0.0001

OUT.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load model and datasets
# --------------------------------------------------

print("Loading BioMedGPT...")
model, tokenizer = load(MODEL_PATH)

train_ids = np.load(
    EMBEDDING_DIR / "train_ids.npy", allow_pickle=True
)
train_features = np.load(EMBEDDING_DIR / "train_embeddings.npy")

val_ids = np.load(
    EMBEDDING_DIR / "val_ids.npy", allow_pickle=True
)
val_features = np.load(EMBEDDING_DIR / "val_embeddings.npy")


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


train_rows = load_jsonl(TOKEN_DIR / "train.jsonl")
val_rows = load_jsonl(TOKEN_DIR / "val.jsonl")

assert len(train_ids) == len(train_features) == len(train_rows)
assert len(val_ids) == len(val_features) == len(val_rows)

for i, row in enumerate(train_rows):
    assert str(train_ids[i]) == str(row["ecg_id"])

for i, row in enumerate(val_rows):
    assert str(val_ids[i]) == str(row["ecg_id"])


# --------------------------------------------------
# Deterministic sample selection
# --------------------------------------------------

rng = np.random.default_rng(SEED)

train_indices = rng.choice(
    len(train_rows), size=TRAIN_RECORDS, replace=False
).tolist()

val_indices = rng.choice(
    len(val_rows), size=VAL_RECORDS, replace=False
).tolist()

selected_train_ids = [
    str(train_rows[i]["ecg_id"]) for i in train_indices
]
selected_val_ids = [
    str(val_rows[i]["ecg_id"]) for i in val_indices
]

assert not set(selected_train_ids).intersection(selected_val_ids)

print("\nSelected training ECG IDs:", selected_train_ids)
print("Selected validation ECG IDs:", selected_val_ids)


# --------------------------------------------------
# Projector
# --------------------------------------------------

class ECGProjector(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = mx.random.normal((256, 4096)) * 0.01
        self.bias = mx.zeros((4096,))

    def __call__(self, x):
        return mx.matmul(x, self.weight) + self.bias


mx.random.seed(SEED)
projector = ECGProjector()

bos_id = tokenizer.bos_token_id
eos_id = tokenizer.eos_token_id

report_prefix_ids = tokenizer.encode(
    " The ECG report indicates", add_special_tokens=False
)
general_prefix_ids = tokenizer.encode(
    " The anomalies in general", add_special_tokens=False
)

lead_names = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
]


def embed(token_ids):
    return model.model.embed_tokens(
        mx.array([token_ids], dtype=mx.int32)
    )


# --------------------------------------------------
# Prepare one ECG example
# --------------------------------------------------

def prepare_example(index, rows, features):
    row = rows[index]

    feature = mx.array(
        features[index:index + 1], dtype=mx.float32
    )

    demo_ids = row["demographic_ids"]
    report_ids = row["report_ids"]
    general_ids = row["general_ids"]

    if not demo_ids or not report_ids or not general_ids:
        raise ValueError(
            f"Empty text section for ECG {row['ecg_id']}"
        )

    sections = [
        ("report_prefix", report_prefix_ids, False),
        ("report", report_ids, True),
        ("general_prefix", general_prefix_ids, False),
        ("general", general_ids, False),
    ]

    for lead_name in lead_names:
        lead_ids = row["lead_ids"][lead_name]

        if not lead_ids:
            raise ValueError(
                f"Missing lead {lead_name} for ECG {row['ecg_id']}"
            )

        prefix_ids = tokenizer.encode(
            f" lead {lead_name}:",
            add_special_tokens=False,
        )

        sections.append((f"{lead_name}_prefix", prefix_ids, False))
        sections.append((f"{lead_name}_description", lead_ids, True))

    bos = embed([bos_id])
    demo = embed(demo_ids)

    section_embeddings = [
        embed(token_ids)
        for _, token_ids, _ in sections
    ]

    targets = demo_ids[1:] + [bos_id]
    mask = [0] * len(demo_ids)

    targets.append(sections[0][1][0])
    mask.append(0)

    for i, (name, token_ids, trainable) in enumerate(sections):
        if i + 1 < len(sections):
            next_ids = sections[i + 1][1]
            next_trainable = sections[i + 1][2]
            next_token = next_ids[0]
        else:
            next_trainable = True
            next_token = eos_id

        targets.extend(token_ids[1:] + [next_token])

        mask.extend(
            ([1 if trainable else 0] * (len(token_ids) - 1))
            + [1 if next_trainable else 0]
        )

    sequence_length = (
        1 + len(demo_ids) + 1
        + sum(len(ids) for _, ids, _ in sections)
    )

    assert len(targets) == sequence_length - 1
    assert len(mask) == sequence_length - 1
    assert sum(mask) > 0

    return {
        "ecg_id": str(row["ecg_id"]),
        "feature": feature,
        "bos": bos,
        "demo": demo,
        "sections": section_embeddings,
        "targets": mx.array([targets], dtype=mx.int32),
        "mask": mx.array([mask], dtype=mx.float32),
        "sequence_length": sequence_length,
        "active_tokens": sum(mask),
    }


# --------------------------------------------------
# Loss function
# --------------------------------------------------

def loss_fn(
    p, feature, bos, demo, section_embeddings, targets, mask
):
    projected_ecg = p(feature).reshape(1, 1, 4096)

    inputs = mx.concatenate(
        [bos, demo, projected_ecg] + section_embeddings,
        axis=1,
    )

    dummy_tokens = mx.zeros(
        (1, inputs.shape[1]), dtype=mx.int32
    )

    logits = model(
        dummy_tokens,
        input_embeddings=inputs,
    )

    prediction_logits = logits[:, 1:, :]

    selected = mx.take_along_axis(
        prediction_logits,
        targets[:, :, None],
        axis=-1,
    ).squeeze(-1)

    token_losses = (
        mx.logsumexp(prediction_logits, axis=-1) - selected
    )

    return mx.sum(token_losses * mask) / mx.maximum(
        mx.sum(mask), 1
    )


grad_fn = nn.value_and_grad(projector, loss_fn)


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate(indices, rows, features, label):
    results = []

    print(f"\nEvaluating {label}...")

    for index in indices:
        example = prepare_example(index, rows, features)

        loss = loss_fn(
            projector,
            example["feature"],
            example["bos"],
            example["demo"],
            example["sections"],
            example["targets"],
            example["mask"],
        )

        mx.eval(loss)
        value = float(loss.item())

        if not np.isfinite(value):
            raise RuntimeError(
                f"Non-finite evaluation loss for ECG {example['ecg_id']}"
            )

        results.append({
            "ecg_id": example["ecg_id"],
            "loss": value,
            "sequence_length": example["sequence_length"],
            "active_loss_tokens": example["active_tokens"],
        })

        print(
            f"ECG {example['ecg_id']} | "
            f"Length {example['sequence_length']} | "
            f"Loss {value:.6f}"
        )

    mean_loss = float(np.mean([r["loss"] for r in results]))
    print(f"{label} mean loss: {mean_loss:.6f}")

    return results, mean_loss


# --------------------------------------------------
# Training
# --------------------------------------------------

optimizer = optim.Adam(learning_rate=LEARNING_RATE)

print("\n=== MULTI-RECORD STAGE 2 PILOT ===")
print("Training records:", TRAIN_RECORDS)
print("Validation records:", VAL_RECORDS)
print("Epochs:", EPOCHS)
print("Gradient accumulation:", ACCUMULATION_STEPS)
print("Learning rate:", LEARNING_RATE)

initial_val_results, initial_val_loss = evaluate(
    val_indices, val_rows, val_features, "Initial validation"
)

best_val_loss = initial_val_loss
best_checkpoint = OUT / "projector_best.npz"
last_checkpoint = OUT / "projector_last.npz"

projector.save_weights(str(best_checkpoint))
projector.save_weights(str(last_checkpoint))

history = [{
    "epoch": 0,
    "train_mean_loss": None,
    "validation_mean_loss": initial_val_loss,
    "validation_records": initial_val_results,
    "checkpoint": str(best_checkpoint),
}]

start_time = time.time()

for epoch in range(1, EPOCHS + 1):
    print(f"\n========== EPOCH {epoch}/{EPOCHS} ==========")

    epoch_order = list(train_indices)
    rng.shuffle(epoch_order)

    epoch_losses = []

    for group_start in range(
        0, len(epoch_order), ACCUMULATION_STEPS
    ):
        group = epoch_order[
            group_start:group_start + ACCUMULATION_STEPS
        ]

        if len(group) != ACCUMULATION_STEPS:
            raise RuntimeError("Incomplete gradient accumulation group")

        accumulated_weight = mx.zeros_like(projector.weight)
        accumulated_bias = mx.zeros_like(projector.bias)

        group_losses = []

        for index in group:
            example = prepare_example(
                index, train_rows, train_features
            )

            loss, grads = grad_fn(
                projector,
                example["feature"],
                example["bos"],
                example["demo"],
                example["sections"],
                example["targets"],
                example["mask"],
            )

            mx.eval(loss, grads)

            loss_value = float(loss.item())

            if not np.isfinite(loss_value):
                raise RuntimeError(
                    f"Non-finite training loss for ECG {example['ecg_id']}"
                )

            accumulated_weight = (
                accumulated_weight
                + grads["weight"] / ACCUMULATION_STEPS
            )

            accumulated_bias = (
                accumulated_bias
                + grads["bias"] / ACCUMULATION_STEPS
            )

            mx.eval(accumulated_weight, accumulated_bias)
            group_losses.append(loss_value)

        accumulated_grads = {
            "weight": accumulated_weight,
            "bias": accumulated_bias,
        }

        optimizer.update(projector, accumulated_grads)
        mx.eval(projector.parameters(), optimizer.state)

        epoch_losses.extend(group_losses)

        print(
            f"Epoch {epoch} | "
            f"Records {group_start + len(group)}/{TRAIN_RECORDS} | "
            f"Group mean loss {np.mean(group_losses):.6f}"
        )

    train_mean = float(np.mean(epoch_losses))

    val_results, val_mean = evaluate(
        val_indices, val_rows, val_features,
        f"Epoch {epoch} validation"
    )

    last_checkpoint = OUT / "projector_last.npz"
    projector.save_weights(str(last_checkpoint))

    improved = val_mean < best_val_loss

    if improved:
        best_val_loss = val_mean
        projector.save_weights(str(best_checkpoint))
        print("New best validation checkpoint saved.")

    history.append({
        "epoch": epoch,
        "train_mean_loss": train_mean,
        "validation_mean_loss": val_mean,
        "validation_records": val_results,
        "best_checkpoint_updated": improved,
    })

    print(
        f"\nEpoch {epoch} summary | "
        f"Train: {train_mean:.6f} | "
        f"Validation: {val_mean:.6f} | "
        f"Best validation: {best_val_loss:.6f}"
    )

    with open(OUT / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)


# --------------------------------------------------
# Final metadata
# --------------------------------------------------

metadata = {
    "experiment": "stage2_multi_record_pilot",
    "seed": SEED,
    "training_ecg_ids": selected_train_ids,
    "validation_ecg_ids": selected_val_ids,
    "training_records": TRAIN_RECORDS,
    "validation_records": VAL_RECORDS,
    "epochs": EPOCHS,
    "gradient_accumulation_steps": ACCUMULATION_STEPS,
    "learning_rate": LEARNING_RATE,
    "optimizer": "MLX Adam",
    "projector": "Linear 256 -> 4096",
    "language_model": MODEL_PATH,
    "language_model_frozen": True,
    "initial_validation_loss": initial_val_loss,
    "best_validation_loss": best_val_loss,
    "best_checkpoint": str(best_checkpoint),
    "last_checkpoint": str(last_checkpoint),
    "elapsed_minutes": (time.time() - start_time) / 60,
    "peak_process_memory_gb": (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024 ** 3)
    ),
}

with open(OUT / "pilot_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\n========== PILOT COMPLETED ==========")
print("Initial validation loss:", f"{initial_val_loss:.6f}")
print("Best validation loss:", f"{best_val_loss:.6f}")
print("Best checkpoint:", best_checkpoint)
print("Elapsed minutes:", f"{metadata['elapsed_minutes']:.2f}")
print("Peak process memory GB:", f"{metadata['peak_process_memory_gb']:.2f}")
