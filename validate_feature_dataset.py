from collections import Counter
from src.data.feature_extractor import PTBXLPlusFeatureExtractor

extractor = PTBXLPlusFeatureExtractor()

record_count = 0
ecg_ids = set()
duplicate_ids = []
missing_counts = Counter()
non_numeric_counts = Counter()
total_values = Counter()

for record in extractor.iter_records():
    record_count += 1

    ecg_id = str(record["ecg_id"])

    if ecg_id in ecg_ids:
        duplicate_ids.append(ecg_id)
    ecg_ids.add(ecg_id)

    for feature, item in record["global"].items():
        value = item["value"]
        total_values[feature] += 1

        if value is None:
            missing_counts[feature] += 1
        elif isinstance(value, str):
            non_numeric_counts[feature] += 1

    for lead, features in record["leads"].items():
        for feature, item in features.items():
            name = f"{feature[:-1]}{lead}" if feature.endswith("_X") else feature
            value = item["value"]
            total_values[name] += 1

            if value is None:
                missing_counts[name] += 1
            elif isinstance(value, str):
                non_numeric_counts[name] += 1

print("\n=== FULL DATASET VALIDATION ===")
print("Records processed:", record_count)
print("Unique ECG IDs:", len(ecg_ids))
print("Duplicate ECG IDs:", len(duplicate_ids))
print("Total extracted feature columns:", len(total_values))
print("Total missing values:", sum(missing_counts.values()))
print("Total non-numeric values:", sum(non_numeric_counts.values()))

print("\n=== HIGHEST MISSING VALUE FEATURES ===")
for feature, count in missing_counts.most_common(20):
    total = total_values[feature]
    percentage = count / total * 100 if total else 0
    print(f"{feature:30} {count:6}/{total:<6} ({percentage:6.2f}%)")

print("\n=== NON-NUMERIC FEATURES ===")
for feature, count in non_numeric_counts.most_common(20):
    print(f"{feature:30} {count}")

print("\n=== LEAD COVERAGE ===")
for lead in extractor.summary()["leads"]:
    count = sum(
        1 for feature in total_values
        if feature.endswith("_" + lead)
    )
    print(f"{lead:5}: {count} feature columns")

print("\n=== VALIDATION STATUS ===")
print("Record count correct:", record_count == 21799)
print("No duplicate ECG IDs:", len(duplicate_ids) == 0)
