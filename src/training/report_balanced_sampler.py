import random
from collections import defaultdict

from torch.utils.data import Sampler


class ReportBalancedBatchSampler(Sampler):
    def __init__(
        self,
        report_ids,
        batch_size=32,
        samples_per_report=2,
        seed=42,
    ):
        self.report_ids = list(map(int, report_ids))
        self.batch_size = batch_size
        self.samples_per_report = samples_per_report
        self.seed = seed
        self.epoch = 0

        self.groups = defaultdict(list)

        for index, report_id in enumerate(self.report_ids):
            self.groups[report_id].append(index)

        self.report_keys = list(self.groups.keys())

        self.groups_per_batch = max(
            2, batch_size // samples_per_report
        )

    def __len__(self):
        return max(1, len(self.report_ids) // self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1

        for _ in range(len(self)):
            selected_groups = rng.sample(
                self.report_keys,
                min(self.groups_per_batch, len(self.report_keys)),
            )

            batch = []

            for report_id in selected_groups:
                members = self.groups[report_id]

                count = min(
                    self.samples_per_report,
                    len(members),
                )

                batch.extend(rng.sample(members, count))

            remaining_groups = [
                key for key in self.report_keys
                if key not in selected_groups
            ]
            rng.shuffle(remaining_groups)

            for report_id in remaining_groups:
                if len(batch) >= self.batch_size:
                    break

                batch.append(rng.choice(self.groups[report_id]))

            rng.shuffle(batch)
            yield batch[:self.batch_size]
