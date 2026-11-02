from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "Data/Qdrant"
COLLECTION_NAME = "government_schemes"
MODEL_NAME = "intfloat/multilingual-e5-large"
TOP_K = 5

SC_POST_MATRIC_SOURCE = "PMS_for_SCs_Scheme_Guidelines.txt"


def main():
    client = QdrantClient(path=str(DB_DIR))
    model = TextEmbedding(model_name=MODEL_NAME)

    question = input("Enter your scholarship question: ").strip()

    if not question:
        print("Please enter a question.")
        client.close()
        return

    query_vector = list(
        model.query_embed("query: " + question)
    )[0].tolist()

    filter_conditions = None

    if "post-matric" in question.lower() and "sc" in question.lower():
        filter_conditions = models.Filter(
            must=[
                models.FieldCondition(
                    key="source",
                    match=models.MatchValue(value=SC_POST_MATRIC_SOURCE),
                )
            ]
        )

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=filter_conditions,
        limit=TOP_K,
        with_payload=True,
    ).points

    print("\nMost relevant passages:\n")

    for rank, result in enumerate(results, start=1):
        payload = result.payload or {}
        print(f"{rank}. Score: {result.score:.4f}")
        print(f"   Source: {payload.get('source', 'Unknown')}")
        print(f"   Chunk ID: {payload.get('chunk_id', 'Unknown')}")
        print(f"   Text: {payload.get('text', '')[:1000]}")
        print("-" * 70)

    client.close()


if __name__ == "__main__":
    main()
