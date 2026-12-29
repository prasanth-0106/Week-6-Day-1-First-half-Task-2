"""
Week 6 Day 1 - Task 2: Meaning in Vectors

Run:
    py task2_similarity.py

Creates similarity_matrix.csv and similarity_plot.png in this folder.
"""
from itertools import combinations
import csv

import matplotlib.pyplot as plt
import numpy as np
from sentence_transformers import SentenceTransformer, util
from sklearn.decomposition import PCA

SENTENCES = [
    "How do I reset my password?",
    "I forgot my login credentials",
    "What is the leave policy?",
    "How many casual leaves do I get?",
    "The weather in Chennai is hot",
    "Office timings are 9 to 6",
]


def main():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(SENTENCES, convert_to_tensor=True)

    similarity = util.cos_sim(embeddings, embeddings).cpu().numpy()
    print("6 x 6 cosine similarity matrix:")
    print(np.round(similarity, 4))

    pairs = [
        (float(similarity[i, j]), i, j)
        for i, j in combinations(range(len(SENTENCES)), 2)
    ]
    pairs.sort(key=lambda item: item[0], reverse=True)

    print("\n3 most similar pairs:")
    for score, i, j in pairs[:3]:
        print(f"{score:.4f} | {SENTENCES[i]!r} <-> {SENTENCES[j]!r}")

    score, i, j = pairs[-1]
    print("\nLeast similar pair:")
    print(f"{score:.4f} | {SENTENCES[i]!r} <-> {SENTENCES[j]!r}")

    print("\nExample with no shared meaningful content words:")
    print(f"{SENTENCES[0]!r} <-> {SENTENCES[1]!r}")
    print(
        "They are semantically related because both concern account access "
        "and login recovery, even though their key content words differ."
    )

    with open("similarity_matrix.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Sentence"] + [f"S{i + 1}" for i in range(len(SENTENCES))])
        for i, row in enumerate(similarity):
            writer.writerow([f"S{i + 1}: {SENTENCES[i]}"] + [f"{v:.6f}" for v in row])

    points_2d = PCA(n_components=2).fit_transform(
        embeddings.cpu().numpy()
    )

    plt.figure(figsize=(10, 7))
    plt.scatter(points_2d[:, 0], points_2d[:, 1])
    for i, (x, y) in enumerate(points_2d):
        plt.annotate(
            f"S{i + 1}: {SENTENCES[i]}",
            (x, y),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
        )
    plt.title("Sentence Embeddings Visualized with PCA")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("similarity_plot.png", dpi=200)
    plt.show()

    print("\nSaved: similarity_matrix.csv")
    print("Saved: similarity_plot.png")


if __name__ == "__main__":
    main()
