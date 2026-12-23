import json
import resource
import numpy as np
import mlx.core as mx
import mlx.nn as nn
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

def peak_memory_gb():
    # macOS reports ru_maxrss in bytes.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 3)

print("\nPeak memory before backward:", round(peak_memory_gb(), 2), "GB")
print("Running full-length forward and backward pass...")

loss, grads = nn.value_and_grad(projector, loss_fn)(projector)
mx.eval(loss, grads)

grad_norm_sq = sum(
    mx.sum(gradient * gradient)
    for _, gradient in tree_flatten(grads)
)
grad_norm = mx.sqrt(grad_norm_sq)
mx.eval(grad_norm)

loss_value = float(loss.item())
gradient_value = float(grad_norm.item())

print("\n=== FULL-LENGTH SMOKE TEST RESULTS ===")
print("ECG ID:", row["ecg_id"])
print("Sequence length:", sequence.shape[1])
print("Active loss tokens:", active_tokens)
print("Loss:", loss_value)
print("Projector gradient norm:", gradient_value)
print("Loss finite:", np.isfinite(loss_value))
print("Gradient finite:", np.isfinite(gradient_value))
print("Peak process memory:", round(peak_memory_gb(), 2), "GB")

assert np.isfinite(loss_value)
assert np.isfinite(gradient_value)
assert gradient_value > 0

print("\nSTAGE 2 FULL-LENGTH GRADIENT TEST PASSED")
