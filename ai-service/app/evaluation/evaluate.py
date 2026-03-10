import json
from app.rag.vector_store import search
from app.rag.generator import generate_answer

# Test dataset
test_cases = [
    {
        "question": "Explain Section 420 IPC",
        "expected_keyword": "cheating"
    },
    {
        "question": "What is Article 21?",
        "expected_keyword": "life"
    },
    {
        "question": "Who is eligible for PMAY?",
        "expected_keyword": "EWS"
    }
]

correct_retrieval = 0
confidence_scores = []

for case in test_cases:
    q = case["question"]
    expected = case["expected_keyword"].lower()

    retrieved = search(q, k=3)
    context = [item["content"] for item in retrieved]

    # Retrieval check
    joined_context = " ".join(context).lower()
    if expected in joined_context:
        correct_retrieval += 1

    result = generate_answer(q, context)
    confidence_scores.append(result["confidence"])

retrieval_accuracy = correct_retrieval / len(test_cases)
avg_confidence = sum(confidence_scores) / len(confidence_scores)

print("Retrieval Accuracy:", retrieval_accuracy)
print("Average Confidence:", round(avg_confidence, 3))