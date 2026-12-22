from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

ROOT = Path("data/processed/full")
PAIR_DIR = ROOT / "text_pairs"
OUTPUT = ROOT / "text_embeddings"

OUTPUT.mkdir(parents=True, exist_ok=True)

pairs = {}

for split in ["train", "val", "test"]:
    pairs[split] = pd.read_csv(
        PAIR_DIR / f"{split}_pairs.csv"
    )

print("Pair counts:")
for split, df in pairs.items():
    print(split, len(df))

train_reports = pairs["train"]["report"].tolist()

print("\nFitting character-level TF-IDF...")

vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(2, 5),
    max_features=10000,
    min_df=2,
    sublinear_tf=True,
)

train_tfidf = vectorizer.fit_transform(train_reports)

print("TF-IDF shape:", train_tfidf.shape)

print("\nFitting Truncated SVD...")

svd = TruncatedSVD(
    n_components=128,
    n_iter=7,
    random_state=42,
)

train_embeddings = svd.fit_transform(train_tfidf)
train_embeddings = normalize(train_embeddings).astype(np.float32)

np.save(
    OUTPUT / "train_text.npy",
    train_embeddings
)

for split in ["val", "test"]:
    reports = pairs[split]["report"].tolist()

    tfidf = vectorizer.transform(reports)
    embeddings = svd.transform(tfidf)
    embeddings = normalize(embeddings).astype(np.float32)

    np.save(
        OUTPUT / f"{split}_text.npy",
        embeddings
    )

    print(f"{split} embeddings:", embeddings.shape)

joblib.dump(
    vectorizer,
    OUTPUT / "tfidf_vectorizer.joblib"
)

joblib.dump(
    svd,
    OUTPUT / "text_svd.joblib"
)

print("\n===== FINAL EMBEDDING VERIFICATION =====")

for split in ["train", "val", "test"]:
    embeddings = np.load(
        OUTPUT / f"{split}_text.npy"
    )

    assert embeddings.shape[0] == len(pairs[split])
    assert embeddings.shape[1] == 128
    assert np.isfinite(embeddings).all()

    print(
        split,
        embeddings.shape,
        "Mean norm:",
        round(float(np.linalg.norm(
            embeddings, axis=1
        ).mean()), 4)
    )

print("\nFull text encoding completed.")
