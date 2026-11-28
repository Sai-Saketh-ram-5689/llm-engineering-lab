
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "datasets" / "evaluation_dataset.jsonl"

dataset = []


def add(category, question, answer, scoring="exact"):

    dataset.append({
        "id": f"Q{len(dataset) + 1:03d}",
        "category": category,
        "question": question,
        "expected_answer": str(answer),
        "scoring": scoring,
    })


# ==========================================
# 1. FACTUAL KNOWLEDGE
# ==========================================

category = "knowledge"

add(category, "What is the capital of Japan?", "Tokyo")
add(category, "Which planet is known as the Red Planet?", "Mars")
add(category, "What is the chemical symbol for gold?", "Au")
add(category, "How many continents are commonly recognized?", 7, "numeric")
add(category, "Who wrote Hamlet?", "William Shakespeare")
add(category, "What is the largest planet in our solar system?", "Jupiter")
add(category, "What is the chemical formula for water?", "H2O")
add(category, "Which organ pumps blood around the human body?", "heart")
add(category, "What is the smallest prime number?", 2, "numeric")
add(category, "Which gas makes up most of Earth's atmosphere?", "nitrogen")


# ==========================================
# 2. AI AND MACHINE LEARNING
# ==========================================

category = "ai_ml"

add(
    category,
    "What does LoRA stand for?\n"
    "A. Local Robustness\n"
    "B. Low-Rank Adaptation\n"
    "C. Linear Regression Algorithm\n"
    "D. Low-Rank Autoencoder",
    "B",
    "choice",
)

add(
    category,
    "Which technique commonly reduces model weight storage?\n"
    "A. Tokenization\n"
    "B. Data augmentation\n"
    "C. Quantization\n"
    "D. Cross-validation",
    "C",
    "choice",
)

add(
    category,
    "What does RAG stand for?\n"
    "A. Retrieval-Augmented Generation\n"
    "B. Random Attention Graph\n"
    "C. Recursive Activation Gradient\n"
    "D. Regression Analysis Generator",
    "A",
    "choice",
)

add(
    category,
    "Which algorithm is commonly used for clustering?\n"
    "A. Linear regression\n"
    "B. Logistic regression\n"
    "C. Binary search\n"
    "D. K-means",
    "D",
    "choice",
)

add(
    category,
    "What does a KV cache store in transformer inference?\n"
    "A. Training labels\n"
    "B. Attention keys and values\n"
    "C. Optimizer gradients\n"
    "D. Raw training images",
    "B",
    "choice",
)

add(
    category,
    "Which technique helps reduce neural network overfitting?\n"
    "A. Dropout\n"
    "B. Increasing label noise\n"
    "C. Removing validation data\n"
    "D. Duplicating test examples",
    "A",
    "choice",
)

add(
    category,
    "Which loss is commonly used for multi-class classification?\n"
    "A. Cosine similarity\n"
    "B. Euclidean distance\n"
    "C. Cross-entropy\n"
    "D. Accuracy",
    "C",
    "choice",
)

add(
    category,
    "What does QLoRA combine?\n"
    "A. Clustering and regression\n"
    "B. Reinforcement learning and search\n"
    "C. Tokenization and stemming\n"
    "D. Quantized base weights and low-rank adapters",
    "D",
    "choice",
)

add(
    category,
    "Which learning approach uses labeled training examples?\n"
    "A. Supervised learning\n"
    "B. Unsupervised learning\n"
    "C. Random search\n"
    "D. Clustering",
    "A",
    "choice",
)

add(
    category,
    "What is the primary purpose of backpropagation?\n"
    "A. Compress training data\n"
    "B. Generate tokens\n"
    "C. Compute gradients\n"
    "D. Shuffle model parameters",
    "C",
    "choice",
)


# ==========================================
# 3. PYTHON CODE OUTPUT PREDICTION
# ==========================================

category = "python"

add(category, "What does print(2 ** 5) output?", 32, "numeric")
add(category, "What does print(len([1, 2, 3])) output?", 3, "numeric")
add(category, "What does print(17 // 5) output?", 3, "numeric")
add(category, "What does print(17 % 5) output?", 2, "numeric")
add(category, "What does print(sum(range(5))) output?", 10, "numeric")
add(category, "What does print('AI' * 3) output?", "AIAIAI")
add(category, "What does print(len(set([1, 1, 2, 3]))) output?", 3, "numeric")
add(category, "What does print([10, 20, 30][-1]) output?", 30, "numeric")
add(category, "What does print('python'.upper()) output?", "PYTHON", "case_sensitive")
add(category, "What does print(max([4, 9, 2])) output?", 9, "numeric")


# ==========================================
# 4. MATHEMATICAL REASONING
# ==========================================

category = "reasoning"

add(category, "What is 15 percent of 200?", 30, "numeric")
add(category, "What is the square root of 144?", 12, "numeric")
add(category, "What is the average of 10, 20 and 30?", 20, "numeric")
add(category, "Solve 3x + 5 = 20 for x.", 5, "numeric")
add(category, "A car travels 120 km in 2 hours. What is its speed in km/h?", 60, "numeric")
add(category, "What is 7 factorial?", 5040, "numeric")
add(category, "How many bytes are required to store one FP16 parameter?", 2, "numeric")
add(category, "How many bytes are needed for 500 million FP16 parameters? Answer in bytes.", 1000000000, "numeric")
add(category, "A GPU has 4096 MiB of memory. A model uses 1024 MiB. How many MiB remain?", 3072, "numeric")
add(category, "A model generates 240 tokens in 12 seconds. What is its throughput in tokens per second?", 20, "numeric")


# ==========================================
# 5. INSTRUCTION FOLLOWING
# ==========================================

category = "instruction"

add(category, "Return only the word HELLO in uppercase.", "HELLO", "case_sensitive")
add(category, "Return only the word python in lowercase.", "python", "case_sensitive")
add(category, "Return exactly these characters: A,B,C", "A,B,C", "case_sensitive")
add(category, "Return the word cat three times separated by spaces.", "cat cat cat", "case_sensitive")
add(category, "Reverse the string ABCD. Return only the reversed string.", "DCBA", "case_sensitive")
add(category, "Return the numbers 1 through 5 separated by commas without spaces.", "1,2,3,4,5", "case_sensitive")
add(category, "Return exactly the word YES.", "YES", "case_sensitive")
add(category, "Return the word apple surrounded by square brackets.", "[apple]", "case_sensitive")
add(category, "Return exactly two lowercase words: machine learning", "machine learning", "case_sensitive")
add(category, "Return exactly the characters 007, preserving leading zeros.", "007", "case_sensitive")


# ==========================================
# DATASET VALIDATION AND EXPORT
# ==========================================

assert len(dataset) == 50

assert len({item["id"] for item in dataset}) == 50

counts = Counter(
    item["category"] for item in dataset
)

assert len(counts) == 5
assert all(count == 10 for count in counts.values())

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

with OUTPUT.open("w", encoding="utf-8") as file:

    for item in dataset:

        file.write(
            json.dumps(item, ensure_ascii=False) + "\n"
        )

print("===== EVALUATION DATASET CREATED =====")

for category, count in counts.items():

    print(f"{category}: {count}")

print(f"\nTotal questions: {len(dataset)}")
print(f"Output: {OUTPUT}")
