import json
import resource
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import load

print("Loading BioMedGPT...")
model, tokenizer = load("/tmp/biomedgpt_mlx")

embedding_dir = "data/processed/ecg_embeddings"
token_path = "data/processed/stage2_tokenized/train.jsonl"

ids = np.load(f"{embedding_dir}/train_ids.npy", allow_pickle=True)
features = np.load(f"{embedding_dir}/train_embeddings.npy")

with open(token_path) as f:
    rows = [json.loads(line) for line in f]

# Select ECG ID 1, used in the earlier single-sample test.
index = next(i for i, row in enumerate(rows) if str(row["ecg_id"]) == "1")
row = rows[index]
assert str(ids[index]) == str(row["ecg_id"])

feature = mx.array(features[index:index + 1], dtype=mx.float32)

print("ECG ID:", row["ecg_id"])
print("Feature shape:", feature.shape)

class ECGProjector(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = mx.random.normal((256, 4096)) * 0.01
        self.bias = mx.zeros((4096,))

    def __call__(self, x):
        return mx.matmul(x, self.weight) + self.bias

mx.random.seed(42)
projector = ECGProjector()

bos_id = tokenizer.bos_token_id
eos_id = tokenizer.eos_token_id

demo_ids = row["demographic_ids"]
report_ids = row["report_ids"]
general_ids = row["general_ids"]

assert demo_ids and report_ids and general_ids

report_prefix_ids = tokenizer.encode(
    " The ECG report indicates", add_special_tokens=False
)
general_prefix_ids = tokenizer.encode(
    " The anomalies in general", add_special_tokens=False
)

def lead_prefix(lead_name):
    return tokenizer.encode(
        f" lead {lead_name}:", add_special_tokens=False
    )

def embed(token_ids):
    return model.model.embed_tokens(
        mx.array([token_ids], dtype=mx.int32)
    )

# Text sections after the continuous ECG embedding.
# The boolean indicates whether tokens in that section receive loss.
sections = [
    ("report_prefix", report_prefix_ids, False),
    ("report", report_ids, True),
    ("general_prefix", general_prefix_ids, False),
    ("general", general_ids, False),
]

for lead_name in ["I", "II", "III", "aVR", "aVL", "aVF",
                  "V1", "V2", "V3", "V4", "V5", "V6"]:
    lead_ids = row["lead_ids"][lead_name]
    assert lead_ids, f"Missing tokens for lead {lead_name}"

    prefix_ids = lead_prefix(lead_name)
    sections.append((f"{lead_name}_prefix", prefix_ids, False))
    sections.append((f"{lead_name}_description", lead_ids, True))

print("\nFull token lengths:")
print("Demographics:", len(demo_ids))
print("Report:", len(report_ids))
print("General:", len(general_ids))
print("Lead descriptions:", sum(
    len(row["lead_ids"][name])
    for name in ["I", "II", "III", "aVR", "aVL", "aVF",
                 "V1", "V2", "V3", "V4", "V5", "V6"]
))

# Construct input embeddings.
bos = embed([bos_id])
demo = embed(demo_ids)
ecg = projector(feature).reshape(1, 1, 4096)

section_embeddings = [
    embed(token_ids) for _, token_ids, _ in sections
]

sequence = mx.concatenate(
    [bos, demo, ecg] + section_embeddings,
    axis=1,
)

# Construct next-token targets and matching loss mask.
# Demographics predict the continuous ECG embedding: masked.
targets = demo_ids[1:] + [bos_id]
mask = [0] * len(demo_ids)

# ECG embedding predicts the first report-prefix token: masked.
targets.append(sections[0][1][0])
mask.append(0)

for i, (name, token_ids, trainable) in enumerate(sections):
    if i + 1 < len(sections):
        next_ids = sections[i + 1][1]
        next_trainable = sections[i + 1][2]
        next_token = next_ids[0]
    else:
        next_trainable = True  # EOS is a training target.
        next_token = eos_id

    targets.extend(token_ids[1:] + [next_token])

    mask.extend(
        ([1 if trainable else 0] * (len(token_ids) - 1))
        + [1 if next_trainable else 0]
    )

expected_length = sequence.shape[1] - 1

assert len(targets) == expected_length, (
    len(targets), expected_length
)
assert len(mask) == expected_length, (
    len(mask), expected_length
)

active_tokens = sum(mask)

print("\nSequence shape:", sequence.shape)
print("Target length:", len(targets))
print("Mask length:", len(mask))
print("Active loss tokens:", active_tokens)
print("Total sequence tokens:", sequence.shape[1])

target_array = mx.array([targets], dtype=mx.int32)
mask_array = mx.array([mask], dtype=mx.float32)

def loss_fn(p):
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
        target_array[:, :, None],
        axis=-1,
    ).squeeze(-1)

    token_losses = (
        mx.logsumexp(prediction_logits, axis=-1) - selected
    )

    return mx.sum(token_losses * mask_array) / mx.maximum(
        mx.sum(mask_array), 1
    )


from pathlib import Path

OUT = Path("experiments/stage2_full_pilot")
OUT.mkdir(parents=True, exist_ok=True)

LEARNING_RATE = 0.001
UPDATES = 5

optimizer = optim.Adam(learning_rate=LEARNING_RATE)
grad_fn = nn.value_and_grad(projector, loss_fn)

print("\n=== STAGE 2 FULL-LENGTH TRAINING PILOT ===")
print("Optimizer: Adam")
print("Learning rate:", LEARNING_RATE)
print("Updates:", UPDATES)
print("Checkpoint directory:", OUT)

# Initial loss and gradients
loss, grads = grad_fn(projector)
mx.eval(loss, grads)

initial_loss = float(loss.item())
loss_history = [initial_loss]

print(f"Initial loss: {initial_loss:.6f}")

assert np.isfinite(initial_loss)

for step in range(1, UPDATES + 1):
    loss, grads = grad_fn(projector)
    mx.eval(loss, grads)

    grad_norm_sq = sum(
        mx.sum(gradient * gradient)
        for _, gradient in tree_flatten(grads)
    )
    grad_norm = mx.sqrt(grad_norm_sq)
    mx.eval(grad_norm)

    loss_value = float(loss.item())
    grad_value = float(grad_norm.item())

    if not np.isfinite(loss_value) or not np.isfinite(grad_value):
        raise RuntimeError(f"Non-finite loss or gradient at update {step}")

    optimizer.update(projector, grads)
    mx.eval(projector.parameters(), optimizer.state)

    updated_loss = loss_fn(projector)
    mx.eval(updated_loss)
    updated_value = float(updated_loss.item())

    if not np.isfinite(updated_value):
        raise RuntimeError(f"Non-finite updated loss at step {step}")

    loss_history.append(updated_value)

    print(
        f"Update {step}/{UPDATES} | "
        f"Loss before update: {loss_value:.6f} | "
        f"Loss after update: {updated_value:.6f} | "
        f"Gradient norm: {grad_value:.6f}"
    )

checkpoint_path = OUT / "projector_full_pilot.npz"
projector.save_weights(str(checkpoint_path))

metadata = {
    "experiment": "stage2_full_length_single_ecg_pilot",
    "ecg_id": str(row["ecg_id"]),
    "sequence_length": int(sequence.shape[1]),
    "active_loss_tokens": int(active_tokens),
    "projector": "Linear 256 -> 4096",
    "optimizer": "MLX Adam",
    "learning_rate": LEARNING_RATE,
    "updates": UPDATES,
    "initial_loss": initial_loss,
    "final_loss": loss_history[-1],
    "loss_history": loss_history,
    "checkpoint": str(checkpoint_path),
}

with open(OUT / "pilot_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\n=== PILOT RESULTS ===")
print("Initial loss:", f"{initial_loss:.6f}")
print("Final loss:", f"{loss_history[-1]:.6f}")
print("Loss decreased:", loss_history[-1] < initial_loss)
print("Checkpoint:", checkpoint_path)
print("Peak process memory:", round(peak_memory_gb(), 2), "GB")
print("\nSTAGE 2 FULL-LENGTH TRAINING PILOT COMPLETED")
