
import json
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = (
    BASE_DIR
    / "Evaluation"
    / "government_scheme_evaluation_dataset_v2.jsonl"
)

DB_DIR = BASE_DIR / "Data" / "Qdrant"

COLLECTION_NAME = "government_schemes_hybrid_v2"

MODEL_NAME = "intfloat/multilingual-e5-large"

TOP_K = 10


# --------------------------------------------------
# LOAD EVALUATION DATASET
# --------------------------------------------------

def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


# --------------------------------------------------
# CHECK WHETHER A RESULT IS RELEVANT
# --------------------------------------------------

def is_relevant(payload, expected_sources):
    source = payload.get("source")
    page = payload.get("page")

    for expected in expected_sources:
        if (
            source == expected["document"]
            and page == expected["page"]
        ):
            return True

    return False


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    print("=" * 60)
    print("GOVERNMENT SCHEME ASSISTANCE")
    print("RETRIEVAL EVALUATION")
    print("=" * 60)

    # Load dataset
    print("\nLoading evaluation dataset...")

    test_cases = load_dataset()

    answerable_cases = [
        case for case in test_cases
        if case.get("answerability") == "answerable"
        and case.get("expected_sources")
    ]

    print(f"Total test cases: {len(test_cases)}")
    print(f"Answerable questions: {len(answerable_cases)}")

    if not answerable_cases:
        raise RuntimeError(
            "No answerable test cases found."
        )

    # Load embedding model
    print("\nLoading embedding model...")

    model = TextEmbedding(
        model_name=MODEL_NAME
    )

    # Connect to Qdrant
    print("\nConnecting to Qdrant...")

    if not DB_DIR.exists():
        raise FileNotFoundError(
            f"Qdrant database directory not found: {DB_DIR}"
        )

    client = QdrantClient(
        path=str(DB_DIR)
    )

    try:

        if not client.collection_exists(COLLECTION_NAME):
            raise RuntimeError(
                f"Collection not found: {COLLECTION_NAME}"
            )

        collection_info = client.get_collection(
            COLLECTION_NAME
        )

        print(
            f"Collection: {COLLECTION_NAME}"
        )

        print(
            f"Stored vectors: "
            f"{collection_info.points_count}"
        )

        results = []

        # Process questions
        print("\nStarting retrieval evaluation...\n")

        for index, case in enumerate(
            answerable_cases,
            start=1
        ):

            question = case["question"]

            # Use the same query embedding approach
            # as search_qdrant.py
            query = "query: " + question

            query_vector = list(
                model.query_embed(query)
            )[0].tolist()

            # Retrieve top K passages
            hits = client.query_points(
                collection_name=COLLECTION_NAME,
                query=query_vector,
                limit=TOP_K,
                with_payload=True
            ).points

            expected_sources = case["expected_sources"]

            relevant_ranks = []

            retrieved_sources = []

            for rank, hit in enumerate(
                hits,
                start=1
            ):

                payload = hit.payload or {}

                if is_relevant(
                    payload,
                    expected_sources
                ):
                    relevant_ranks.append(rank)

                retrieved_sources.append({
                    "rank": rank,
                    "source": payload.get("source"),
                    "page": payload.get("page"),
                    "score": hit.score
                })

            first_rank = (
                min(relevant_ranks)
                if relevant_ranks
                else None
            )

            result = {
                "id": case["id"],
                "question": question,
                "expected_sources": expected_sources,
                "first_relevant_rank": first_rank,
                "recall_at_5": any(
                    rank <= 5
                    for rank in relevant_ranks
                ),
                "recall_at_10": bool(relevant_ranks),
                "retrieved_sources": retrieved_sources
            }

            results.append(result)

            status = (
                f"FOUND at rank {first_rank}"
                if first_rank
                else "NOT FOUND"
            )

            print(
                f"[{index}/{len(answerable_cases)}] "
                f"{case['id']}: {status}"
            )

        # --------------------------------------------------
        # CALCULATE METRICS
        # --------------------------------------------------

        total = len(results)

        recall_at_5 = sum(
            result["recall_at_5"]
            for result in results
        ) / total

        recall_at_10 = sum(
            result["recall_at_10"]
            for result in results
        ) / total

        reciprocal_ranks = [
            1 / result["first_relevant_rank"]
            if result["first_relevant_rank"]
            else 0
            for result in results
        ]

        mrr = sum(reciprocal_ranks) / total

        # --------------------------------------------------
        # SAVE RESULTS
        # --------------------------------------------------

        summary = {
            "collection_name": COLLECTION_NAME,
            "embedding_model": MODEL_NAME,
            "total_answerable_questions": total,
            "top_k": TOP_K,
            "recall_at_5": round(recall_at_5, 4),
            "recall_at_10": round(recall_at_10, 4),
            "mrr": round(mrr, 4),
            "results": results
        }

        output_path = (
            BASE_DIR
            / "Evaluation"
            / "retrieval_results_hybrid_v2.json"
        )

        output_path.write_text(
            json.dumps(
                summary,
                indent=2,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        # --------------------------------------------------
        # DISPLAY FINAL REPORT
        # --------------------------------------------------

        print("\n")
        print("=" * 60)
        print("RETRIEVAL EVALUATION REPORT")
        print("=" * 60)

        print(
            f"Questions evaluated: {total}"
        )

        print(
            f"Recall@5:  {recall_at_5:.2%}"
        )

        print(
            f"Recall@10: {recall_at_10:.2%}"
        )

        print(
            f"MRR:       {mrr:.4f}"
        )

        print("\nDetailed results saved to:")
        print(output_path)

        print("=" * 60)

    finally:
        client.close()


if __name__ == "__main__":
    main()
