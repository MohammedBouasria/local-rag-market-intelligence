
import json
from pathlib import Path

import chromadb
from ollama import embed


# Configuration
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DB_PATH = ROOT_DIR / "chroma_db"

EMBEDDING_MODEL = "embeddinggemma"
COLLECTION_NAME = "market_sources_v1"


def load_documents():
    """Charge les documents JSON pour l'indexation."""

    documents = []

    # Détection automatique des fichiers JSON
    files = sorted(DATA_DIR.glob("*.json"))

    for path in files:
        filename = path.name

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for index, item in enumerate(data):
            documents.append({
                "id": f"{path.stem}_{index}",
                "source": filename,
                "text": json.dumps(
                    item,
                    ensure_ascii=False
                ),
                "metadata": item
            })

    return documents


def retrieve_documents(query, top_k=3, max_distance=0.95):
    """Recherche les documents pertinents dans ChromaDB."""

    if top_k < 1:
        raise ValueError("top_k doit être supérieur à zéro")

    # 1. Connexion à la base locale
    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    # 2. Récupération de la collection
    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=None
    )

    count = collection.count()

    if count == 0:
        return []

    # 3. Embedding de la question uniquement
    query_vector = embed(
        model=EMBEDDING_MODEL,
        input=query
    ).embeddings[0]

    # 4. Recherche des documents les plus proches
    results = collection.query(
        query_embeddings=[list(query_vector)],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"]
    )

    # 5. Structuration des résultats
    
    documents = []

    for i, doc_id in enumerate(results["ids"][0]):
        distance = float(results["distances"][0][i])

        # Exclure les documents trop éloignés
        if distance > max_distance:
            continue

        metadata = results["metadatas"][0][i] or {}

        documents.append({
            "id": doc_id,
            "source": metadata.get("source", "unknown"),
            "text": results["documents"][0][i],
            "distance": distance
        })

    return documents

