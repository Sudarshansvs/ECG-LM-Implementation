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

index = next(i for i, row in enumerate(rows) if row["ecg_id"] == "1")
row = rows[index]
assert str(ids[index]) == "1"

feature = mx.array(features[index:index+1], dtype=mx.float32)

def token_embeddings(token_ids):
    return model.model.embed_tokens(
        mx.array([token_ids], dtype=mx.int32)
    )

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

# Short sections for the first gradient test.
demo_ids = row["demographic_ids"][:20]
report_ids = row["report_ids"][:24]
general_ids = row["general_ids"][:20]
lead_ids = row["lead_ids"]["I"][:24]

report_prefix_ids = tokenizer.encode(
    " The ECG report indicates", add_special_tokens=False
)
general_prefix_ids = tokenizer.encode(
    " The anomalies in general", add_special_tokens=False
)
lead_prefix_ids = tokenizer.encode(
    " lead I:", add_special_tokens=False
)

bos = token_embeddings([bos_id])
demo = token_embeddings(demo_ids)
report_prefix = token_embeddings(report_prefix_ids)
report = token_embeddings(report_ids)
general_prefix = token_embeddings(general_prefix_ids)
general = token_embeddings(general_ids)
lead_prefix = token_embeddings(lead_prefix_ids)
lead = token_embeddings(lead_ids)

def loss_fn(p):
    ecg = p(feature).reshape(1, 1, 4096)

    sequence = mx.concatenate(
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

    # Every text position after the ECG token has a next-token target.
    targets = (
        demo_ids
        + report_prefix_ids
        + report_ids
        + general_prefix_ids
        + general_ids
        + lead_prefix_ids
        + lead_ids
        + [eos_id]
    )

    # Loss only on report, lead I description and EOS.
    mask = (
        [0] * len(demo_ids)
        + [0] * len(report_prefix_ids)
        + [1] * len(report_ids)
        + [0] * len(general_prefix_ids)
        + [0] * len(general_ids)
        + [0] * len(lead_prefix_ids)
        + [1] * len(lead_ids)
        + [1]
    )

    assert len(targets) == sequence.shape[1] - 1
    print("\\n--- Alignment Debug ---")
    print("Sequence length:", sequence.shape[1])
    print("Expected targets:", sequence.shape[1] - 1)
    print("Actual targets:", len(targets))
    print("Actual mask:", len(mask))
    print("Demographics:", len(demo_ids))
    print("Report prefix/report:", len(report_prefix_ids), len(report_ids))
    print("General prefix/general:", len(general_prefix_ids), len(general_ids))
    print("Lead prefix/lead:", len(lead_prefix_ids), len(lead_ids))
    assert len(mask) == len(targets)

    logits = model(
        mx.zeros((1, sequence.shape[1]), dtype=mx.int32),
        input_embeddings=sequence,
    )

    prediction_logits = logits[:, 1:, :]
    target_array = mx.array([targets], dtype=mx.int32)
    mask_array = mx.array([mask], dtype=mx.float32)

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

print("Running forward and backward pass...")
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

print("\n=== SMOKE TEST RESULTS ===")
print("Loss:", loss_value)
print("Projector gradient norm:", gradient_value)
print("Loss finite:", np.isfinite(loss_value))
print("Gradient finite:", np.isfinite(gradient_value))

assert np.isfinite(loss_value)
assert np.isfinite(gradient_value)
assert gradient_value > 0

print("\nSTAGE 2 GRADIENT SMOKE TEST PASSED")
