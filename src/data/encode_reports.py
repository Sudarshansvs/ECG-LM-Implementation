from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path("data/processed")
PAIR_DIR = ROOT / "text_pairs"
OUTPUT_DIR = ROOT / "text_embeddings"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading ECG report pairs...")

pairs = {
    split: pd.read_csv(PAIR_DIR / f"{split}_pairs.csv")
    for split in ["train", "val", "test"]
}

train_reports = pairs["train"]["report"].fillna("").astype(str).tolist()

print("Training reports:", len(train_reports))
print("Unique training reports:", len(set(train_reports)))

print("\nFitting character-level TF-IDF...")

vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(2, 5),
    min_df=2,
    max_features=10000,
    sublinear_tf=True,
    lowercase=True,
    dtype=np.float32,
)

X_train_tfidf = vectorizer.fit_transform(train_reports)

print("TF-IDF shape:", X_train_tfidf.shape)

n_components = min(128, X_train_tfidf.shape[0] - 1,
                   X_train_tfidf.shape[1] - 1)

if n_components < 2:
    raise ValueError("Not enough features for SVD.")

print("\nFitting Truncated SVD:", n_components)

svd = TruncatedSVD(
    n_components=n_components,
    n_iter=7,
    random_state=42,
)

train_embeddings = svd.fit_transform(X_train_tfidf)
train_embeddings = normalize(train_embeddings).astype(np.float32)

np.save(OUTPUT_DIR / "train_text.npy", train_embeddings)

print("Explained variance:", round(
    float(svd.explained_variance_ratio_.sum()), 4
))

for split in ["val", "test"]:
    reports = pairs[split]["report"].fillna("").astype(str).tolist()

    tfidf = vectorizer.transform(reports)
    embeddings = svd.transform(tfidf)
    embeddings = normalize(embeddings).astype(np.float32)

    np.save(OUTPUT_DIR / f"{split}_text.npy", embeddings)

    print(f"{split} embeddings:", embeddings.shape)

joblib.dump(vectorizer, OUTPUT_DIR / "tfidf_vectorizer.joblib")
joblib.dump(svd, OUTPUT_DIR / "text_svd.joblib")

print("\n===== TEXT EMBEDDING SUMMARY =====")
for split in ["train", "val", "test"]:
    data = np.load(OUTPUT_DIR / f"{split}_text.npy")
    print(split, data.shape, "dtype:", data.dtype)

print("\nText encoding completed.")
