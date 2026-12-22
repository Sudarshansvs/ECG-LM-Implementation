import torch
import torch.nn.functional as F


def multi_positive_contrastive_loss(
    ecg_embeddings,
    text_embeddings,
    report_ids,
    temperature=0.07,
):
    logits = (
        ecg_embeddings @ text_embeddings.T
    ) / temperature

    positive_mask = (
        report_ids[:, None] == report_ids[None, :]
    )

    positive_mask = positive_mask.to(logits.device)

    def direction_loss(scores, mask):
        log_prob = F.log_softmax(scores, dim=1)

        # Average log probability across all valid positives.
        positive_log_prob = log_prob.masked_fill(
            ~mask, 0.0
        )

        positive_count = mask.sum(dim=1).clamp_min(1)

        return -(
            positive_log_prob.sum(dim=1) / positive_count
        ).mean()

    loss_ecg_to_text = direction_loss(
        logits, positive_mask
    )

    loss_text_to_ecg = direction_loss(
        logits.T, positive_mask.T
    )

    return (loss_ecg_to_text + loss_text_to_ecg) / 2
