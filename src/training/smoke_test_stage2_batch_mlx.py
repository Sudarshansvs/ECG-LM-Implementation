import json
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

# Fixed lengths keep this first batch test free of padding.
D, R, G, L = 20, 24, 20, 24

selected = []
for i, row in enumerate(rows):
    if (
        len(row["demographic_ids"]) >= D
        and len(row["report_ids"]) >= R
        and len(row["general_ids"]) >= G
        and len(row["lead_ids"]["I"]) >= L
    ):
        assert str(ids[i]) == str(row["ecg_id"])
        selected.append(i)
    if len(selected) == 2:
        break

if len(selected) != 2:
    raise RuntimeError("Could not find two records with sufficient token lengths.")

batch_rows = [rows[i] for i in selected]
feature = mx.array(features[selected], dtype=mx.float32)
batch_size = len(selected)

print("Selected ECG IDs:", [str(r["ecg_id"]) for r in batch_rows])
print("Feature batch shape:", feature.shape)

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

report_prefix_ids = tokenizer.encode(
    " The ECG report indicates", add_special_tokens=False
)
general_prefix_ids = tokenizer.encode(
    " The anomalies in general", add_special_tokens=False
)
lead_prefix_ids = tokenizer.encode(
    " lead I:", add_special_tokens=False
)

def embed_batch(token_lists):
    return model.model.embed_tokens(
        mx.array(token_lists, dtype=mx.int32)
    )

demo_ids_batch = [r["demographic_ids"][:D] for r in batch_rows]
report_ids_batch = [r["report_ids"][:R] for r in batch_rows]
general_ids_batch = [r["general_ids"][:G] for r in batch_rows]
lead_ids_batch = [r["lead_ids"]["I"][:L] for r in batch_rows]

bos = embed_batch([[bos_id]] * batch_size)
demo = embed_batch(demo_ids_batch)
report_prefix = embed_batch([report_prefix_ids] * batch_size)
report = embed_batch(report_ids_batch)
general_prefix = embed_batch([general_prefix_ids] * batch_size)
general = embed_batch(general_ids_batch)
lead_prefix = embed_batch([lead_prefix_ids] * batch_size)
lead = embed_batch(lead_ids_batch)

targets_batch = []
masks_batch = []

for demo_ids, report_ids, general_ids, lead_ids in zip(
    demo_ids_batch,
    report_ids_batch,
    general_ids_batch,
    lead_ids_batch,
):
    targets = (
        demo_ids[1:]
        + [bos_id]
        + report_prefix_ids
        + [report_ids[0]]
        + report_ids[1:]
        + [general_prefix_ids[0]]
        + general_prefix_ids[1:]
        + [general_ids[0]]
        + general_ids[1:]
        + [lead_prefix_ids[0]]
        + lead_prefix_ids[1:]
        + [lead_ids[0]]
        + lead_ids[1:]
        + [eos_id]
    )

    mask = (
        [0] * len(demo_ids)
        + [0]  # ECG embedding predicts report prefix
        + [0] * (len(report_prefix_ids) - 1)
        + [1]  # First report token
        + [1] * (len(report_ids) - 1)
        + [0]  # Report-to-general transition
        + [0] * len(general_prefix_ids)
        + [0] * len(general_ids)
        + [0] * (len(lead_prefix_ids) - 1)
        + [1]  # First lead token
        + [1] * len(lead_ids)
    )

    targets_batch.append(targets)
    masks_batch.append(mask)

sequence = mx.concatenate(
    [
        bos,
        demo,
        projector(feature).reshape(batch_size, 1, 4096),
        report_prefix,
        report,
        general_prefix,
        general,
        lead_prefix,
        lead,
    ],
    axis=1,
)

expected_length = sequence.shape[1] - 1

assert all(len(t) == expected_length for t in targets_batch)
print("\\n--- Batch Alignment Debug ---")
print("Expected sequence targets:", expected_length)
for i, (t, m) in enumerate(zip(targets_batch, masks_batch)):
    print(f"Sample {i}: targets={len(t)}, mask={len(m)}, active={sum(m)}")
print("Sequence length:", sequence.shape[1])
assert all(len(m) == expected_length for m in masks_batch)

target_array = mx.array(targets_batch, dtype=mx.int32)
mask_array = mx.array(masks_batch, dtype=mx.float32)

print("Sequence batch shape:", sequence.shape)
print("Target batch shape:", target_array.shape)
print("Loss-mask batch shape:", mask_array.shape)
print("Active loss tokens per sample:", [sum(m) for m in masks_batch])

def loss_fn(p):
    ecg = p(feature).reshape(batch_size, 1, 4096)

    inputs = mx.concatenate(
        [
            bos,
            demo,
            ecg,
            report_prefix,
            report,
            general_prefix,
            general,
            lead_prefix,
            lead,
        ],
        axis=1,
    )

    dummy_tokens = mx.zeros(
        (batch_size, inputs.shape[1]), dtype=mx.int32
    )
    logits = model(dummy_tokens, input_embeddings=inputs)
    prediction_logits = logits[:, 1:, :]

    selected_logits = mx.take_along_axis(
        prediction_logits,
        target_array[:, :, None],
        axis=-1,
    ).squeeze(-1)

    token_losses = (
        mx.logsumexp(prediction_logits, axis=-1) - selected_logits
    )

    return mx.sum(token_losses * mask_array) / mx.maximum(
        mx.sum(mask_array), 1
    )

print("Running batch forward and backward pass...")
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

print("\n=== BATCH SMOKE TEST RESULTS ===")
print("Batch size:", batch_size)
print("Loss:", loss_value)
print("Projector gradient norm:", gradient_value)
print("Loss finite:", np.isfinite(loss_value))
print("Gradient finite:", np.isfinite(gradient_value))

assert np.isfinite(loss_value)
assert np.isfinite(gradient_value)
assert gradient_value > 0

print("\nSTAGE 2 BATCH GRADIENT SMOKE TEST PASSED")
