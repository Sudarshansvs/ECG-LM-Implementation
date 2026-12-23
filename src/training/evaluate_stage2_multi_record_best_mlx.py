import json
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load

MODEL_PATH = "/tmp/biomedgpt_mlx"
PROJECTOR_PATH = "experiments/stage2_multi_record_pilot/projector_best.npz"
EMBEDDING_DIR = "data/processed/ecg_embeddings"
TOKEN_PATH = "data/processed/stage2_tokenized/val.jsonl"

print("Loading BioMedGPT...")
model, tokenizer = load(MODEL_PATH)

val_ids = np.load(f"{EMBEDDING_DIR}/val_ids.npy", allow_pickle=True)
val_features = np.load(f"{EMBEDDING_DIR}/val_embeddings.npy")

with open(TOKEN_PATH) as f:
    rows = [json.loads(line) for line in f]

assert len(val_ids) == len(val_features) == len(rows)
for i, row in enumerate(rows):
    assert str(val_ids[i]) == str(row["ecg_id"])


metadata_path = "experiments/stage2_multi_record_pilot/pilot_metadata.json"
with open(metadata_path) as f:
    pilot_metadata = json.load(f)

evaluation_ids = pilot_metadata["validation_ecg_ids"]
index_by_id = {str(row["ecg_id"]): i for i, row in enumerate(rows)}
evaluation_indices = [index_by_id[ecg_id] for ecg_id in evaluation_ids]

assert len(evaluation_indices) == 8
print("Evaluating recorded validation IDs:", evaluation_ids)



class ECGProjector(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = mx.random.normal((256, 4096)) * 0.01
        self.bias = mx.zeros((4096,))

    def __call__(self, x):
        return mx.matmul(x, self.weight) + self.bias

# Match the pilot's original random initialization.
mx.random.seed(42)
projector = ECGProjector()
mx.eval(projector.parameters())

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

def evaluate_record(index):
    row = rows[index]
    feature = mx.array(
        val_features[index:index + 1], dtype=mx.float32
    )

    demo_ids = row["demographic_ids"]
    report_ids = row["report_ids"]
    general_ids = row["general_ids"]

    if not demo_ids or not report_ids or not general_ids:
        raise ValueError(f"Empty required token section for ECG {row['ecg_id']}")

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
            f" lead {lead_name}:", add_special_tokens=False
        )
        sections.append((f"{lead_name}_prefix", prefix_ids, False))
        sections.append((f"{lead_name}_description", lead_ids, True))

    bos = embed([bos_id])
    demo = embed(demo_ids)
    section_embeddings = [
        embed(token_ids) for _, token_ids, _ in sections
    ]

    sequence = mx.concatenate(
        [bos, demo, projector(feature).reshape(1, 1, 4096)]
        + section_embeddings,
        axis=1,
    )

    targets = demo_ids[1:] + [bos_id]
    mask = [0] * len(demo_ids)
    target_groups = ["context"] * len(targets)

    targets.append(sections[0][1][0])
    mask.append(0)
    target_groups.append(sections[0][0])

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
        target_groups.extend(
            [name] * (len(token_ids) - 1)
            + [sections[i + 1][0] if i + 1 < len(sections) else "eos"]
        )

    expected_length = sequence.shape[1] - 1
    assert len(targets) == expected_length
    assert len(mask) == expected_length
    assert len(target_groups) == expected_length

    target_array = mx.array([targets], dtype=mx.int32)
    mask_array = mx.array([mask], dtype=mx.float32)

    dummy_tokens = mx.zeros(
        (1, sequence.shape[1]), dtype=mx.int32
    )

    logits = model(dummy_tokens, input_embeddings=sequence)
    prediction_logits = logits[:, 1:, :]

    selected = mx.take_along_axis(
        prediction_logits,
        target_array[:, :, None],
        axis=-1,
    ).squeeze(-1)

    token_losses = (
        mx.logsumexp(prediction_logits, axis=-1) - selected
    )

    loss = mx.sum(token_losses * mask_array) / mx.maximum(
        mx.sum(mask_array), 1
    )

    mx.eval(loss, token_losses)

    section_losses = {}
    for group in ["report", "general"] + [f"{lead}_description" for lead in lead_names]:
        indices = [j for j, label in enumerate(target_groups) if label == group]
        if indices:
            values = token_losses[:, indices]
            section_losses[group] = float(mx.mean(values).item())

    return {
        "ecg_id": str(row["ecg_id"]),
        "sequence_length": int(sequence.shape[1]),
        "active_loss_tokens": int(sum(mask)),
        "loss": float(loss.item()),
        "section_losses": section_losses,
    }



def evaluate_all():
    return [evaluate_record(i) for i in evaluation_indices]

print("\\nEvaluating random projector...")
baseline = evaluate_all()

print("Loading trained projector...")
projector.load_weights(PROJECTOR_PATH)
mx.eval(projector.parameters())

print("Evaluating trained projector...")
trained = evaluate_all()

groups = ["report", "general"] + [f"{lead}_description" for lead in lead_names]

print("\\n=== SECTION-WISE VALIDATION LOSS ===")
print(f"{'Section':<22} {'Random':>12} {'Trained':>12} {'Change %':>12}")

summary = {}
for group in groups:
    random_values = [r["section_losses"][group] for r in baseline]
    trained_values = [r["section_losses"][group] for r in trained]

    random_mean = float(np.mean(random_values))
    trained_mean = float(np.mean(trained_values))
    change = (trained_mean - random_mean) / random_mean * 100

    summary[group] = {
        "random_mean_loss": random_mean,
        "trained_mean_loss": trained_mean,
        "change_percent": change,
    }

    print(f"{group:<22} {random_mean:>12.6f} {trained_mean:>12.6f} {change:>11.2f}%")

output = "experiments/stage2_full_pilot/multi_record_best_section_analysis.json"
with open(output, "w") as f:
    json.dump({
        "baseline_records": baseline,
        "trained_records": trained,
        "section_summary": summary,
    }, f, indent=2)

print("\\nSaved:", output)
