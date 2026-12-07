import json
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "Evaluation" / "government_scheme_evaluation_dataset_v2.jsonl"
QDRANT_PATH = BASE_DIR / "Data" / "Qdrant"

COLLECTION_NAME = "government_schemes_page_aware"
MODEL_NAME = "intfloat/multilingual-e5-large"

TOP_K = 10


def load_dataset():
    with DATASET_PATH.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def normalize_page(page):
    if page is None:
        return None
    try:
        return int(page)
    except (ValueError, TypeError):
        return page


def main():
    print("Loading evaluation dataset...")
    test_cases = load_dataset()
    print(f"Test cases loaded: {len(test_cases)}")

    answerable_cases = [
        case for case in test_cases
        if case["answerability"] == "answerable"
        and case["expected_sources"]
    ]
    print(f"Answerable cases: {len(answerable_cases)}")

    print("Loading embedding model...")
    model = TextEmbedding(model_name=MODEL_NAME)

    print("Connecting to Qdrant...")
    client = QdrantClient(path=str(QDRANT_PATH))

    try:
        if not client.collection_exists(COLLECTION_NAME):
            raise RuntimeError(
                f"Collection '{COLLECTION_NAME}' does not exist."
            )

        results = []

        for index, case in enumerate(answerable_cases, start=1):
            query = "query: " + case["question"]

            vector = list(model.query_embed(query))[0].tolist()

            hits = client.query_points(
                collection_name=COLLECTION_NAME,
                query=vector,
                limit=TOP_K,
                with_payload=True
            ).points

            expected = case["expected_sources"]
            relevant_ranks = []

            retrieved_sources = []

            for rank, hit in enumerate(hits, start=1):
                payload = hit.payload or {}

                source = payload.get("source")
                page = normalize_page(payload.get("page"))

                retrieved_sources.append({
                    "rank": rank,
                    "source": source,
                    "page": page,
                    "score": hit.score
                })

                for expected_source in expected:
                    expected_document = expected_source["document"]
                    expected_page = normalize_page(expected_source["page"])

                    if source == expected_document and page == expected_page:
                        relevant_ranks.append(rank)
                        break

            first_rank = min(relevant_ranks) if relevant_ranks else None

            results.append({
                "id": case["id"],
                "question": case["question"],
                "expected_sources": expected,
                "first_relevant_rank": first_rank,
                "recall_at_5": any(rank <= 5 for rank in relevant_ranks),
                "recall_at_10": bool(relevant_ranks),
                "retrieved_sources": retrieved_sources
            })

            status = (
                f"FOUND at rank {first_rank}"
                if first_rank else "NOT FOUND"
            )

            print(
                f"[{index}/{len(answerable_cases)}] "
                f"{case['id']}: {status}"
            )

        total = len(results)

        if total == 0:
            raise RuntimeError("No answerable test cases found.")

        recall_5 = sum(r["recall_at_5"] for r in results) / total
        recall_10 = sum(r["recall_at_10"] for r in results) / total

        mrr = sum(
            1 / r["first_relevant_rank"]
            if r["first_relevant_rank"] else 0
            for r in results
        ) / total

        summary = {
            "collection": COLLECTION_NAME,
            "embedding_model": MODEL_NAME,
            "top_k": TOP_K,
            "total_answerable_questions": total,
            "recall_at_5": round(recall_5, 4),
            "recall_at_10": round(recall_10, 4),
            "mrr": round(mrr, 4),
            "results": results
        }

        output_path = BASE_DIR / "Evaluation" / "retrieval_results.json"
        output_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )

        print("\n========== RETRIEVAL EVALUATION ==========")
        print(f"Questions evaluated: {total}")
        print(f"Recall@5:  {recall_5:.2%}")
        print(f"Recall@10: {recall_10:.2%}")
        print(f"MRR:       {mrr:.4f}")
        print(f"\nResults saved to: {output_path}")

    finally:
        client.close()


if __name__ == "__main__":
    main()
