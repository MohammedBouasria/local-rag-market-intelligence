
from pathlib import Path
import chromadb
from ollama import embed
from retrieval import load_documents

# Configuration
ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "chroma_db"

EMBEDDING_MODEL = "embeddinggemma"
COLLECTION_NAME = "market_sources_v1"


def index_documents():

    # 1.Charger les documents JSON
    documents = load_documents()

    if not documents:
        print("Aucun document à indexer.")
        return

    # 2.Connexion à la base ChromaDB locale
    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    # 3.Créer ou récupérer la collection
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None
    )

    # 4.Générer les embeddings
    texts = [doc["text"] for doc in documents]

    vectors = embed(
        model=EMBEDDING_MODEL,
        input=texts
    ).embeddings

    # 5.Enregistrer dans ChromaDB
    collection.upsert(
        ids=[doc["id"] for doc in documents],
        documents=texts,
        embeddings=[list(v) for v in vectors],
        metadatas=[
            {"source": doc["source"]}
            for doc in documents
        ]
    )

    print(f"Documents indexés : {collection.count()}")
    print(f"Base enregistrée : {DB_PATH}")


if __name__ == "__main__":
    index_documents()
