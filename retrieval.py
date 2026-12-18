import pickle
import re

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

load_dotenv()

# =====================================
# 1. Load saved document chunks
# =====================================

print("Loading document chunks...")

with open("vectorstore/chunks.pkl", "rb") as f:
    documents = pickle.load(f)

print("Total documents:", len(documents))


# =====================================
# 2. Load embedding model
# =====================================

print("Loading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# =====================================
# 3. Load FAISS database
# =====================================

print("Loading FAISS database...")

vector_db = FAISS.load_local(
    "vectorstore/faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)


# =====================================
# 4. Create BM25 index
# =====================================

print("Creating BM25 index...")

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


tokenized_docs = [
    tokenize(doc.page_content)
    for doc in documents
]

bm25 = BM25Okapi(tokenized_docs)

print("BM25 index created successfully!")


# =====================================
# 5. Hybrid Search Function
# =====================================

def hybrid_search(query, top_k=5):

    # 1. BM25 keyword retrieval
    print("\nSearching with BM25...")

    tokenized_query = tokenize(query)

    bm25_scores = bm25.get_scores(tokenized_query)

    bm25_indices = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:top_k]

    print("BM25 search completed.")

    # 2. FAISS semantic retrieval
    print("Searching with FAISS...")

    faiss_results = vector_db.similarity_search(
        query,
        k=top_k
    )

    print("FAISS search completed.")

    # 3. Reciprocal Rank Fusion (RRF)
    print("Combining results using RRF...")

    rrf_scores = {}
    doc_map = {}

    # BM25 results
    for rank, index in enumerate(bm25_indices):

        doc = documents[index]

        key = (
            doc.metadata.get("page"),
            doc.page_content
        )

        doc_map[key] = doc

        rrf_scores[key] = rrf_scores.get(key, 0) + (
            1 / (60 + rank + 1)
        )

    # FAISS results
    for rank, doc in enumerate(faiss_results):

        key = (
            doc.metadata.get("page"),
            doc.page_content
        )

        doc_map[key] = doc

        rrf_scores[key] = rrf_scores.get(key, 0) + (
            1 / (60 + rank + 1)
        )

    # 4. Sort combined results
    ranked_keys = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )

    results = [
        (doc_map[key], rrf_scores[key])
        for key in ranked_keys[:top_k]
    ]

    return results


# =====================================
# 6. Test Hybrid Retrieval
# =====================================

if __name__ == "__main__":

    question = input("\nEnter your question: ")

    results = hybrid_search(question)

    print("\n========== HYBRID SEARCH RESULTS ==========")

    for i, (doc, score) in enumerate(results, 1):

        print(f"\nResult {i}")

        print("RRF Score:", round(score, 5))

        page = doc.metadata.get("page")

        print(
            "Page:",
            page + 1 if isinstance(page, int) else "Unknown"
        )

        print("\nContent:")
        print(doc.page_content)

        print("------------------------------------------")
