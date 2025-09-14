import pandas as pd
import json
import re
from sentence_transformers import SentenceTransformer, util
from agents.pdf_agent import PDFAgent
from agents.evaluator_agent import auto_eval

# Initialize embedding model once
EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")

def normalize_answer(ans: str) -> str:
    ans = ans.strip().lower()
    ans = re.sub(r'[^\w\s]', '', ans)
    return ans

def is_answer_correct(expected: str, actual: str, threshold=0.7) -> bool:
    actual_emb = EMBEDDER.encode(actual, convert_to_tensor=True)

    # Handle multi-label expected answers separated by "|"
    expected_answers = [ans.strip() for ans in expected.split("|")]

    for expected_ans in expected_answers:
        expected_clean = expected_ans.strip().lower()
        actual_clean = actual.strip().lower()

        if expected_clean == actual_clean:
            return True

        expected_emb = EMBEDDER.encode(expected_ans, convert_to_tensor=True)
        sim = util.cos_sim(expected_emb, actual_emb).item()

        if sim >= threshold:
            return True

    return False

file_path = "C:/Users/tiwar/Desktop/Lang_web_pdf/ScienceQA/test.csv"
df = pd.read_csv(file_path).head(30)  # ✅ sirf first 30 samples test karne ke liye

agent = PDFAgent()
results = []
correct_count = 0

for idx, row in df.iterrows():
    question = row["Question"]
    context = row["Context"]
    expected_answer = row["Answer"]

    print(f"\nTesting sample {idx+1}:")
    print(f"Question: {question}")
    print(f"Expected Answer: {expected_answer}")

    agent_answer = agent.answer(question, context)
    print(f"Agent Answer: {agent_answer}")

    metrics = auto_eval(agent_answer, question, [{"page_content": context}])

    print(f"Auto-eval metrics: {metrics}")

    # ✅ Human feedback hata diya — auto eval ka result hi use hoga
    is_correct = is_answer_correct(expected_answer, agent_answer)
    print(f"Auto-detected correctness: {'Correct' if is_correct else 'Incorrect'}")

    if is_correct:
        correct_count += 1
    else:
        # ✅ Log error for analysis
        with open("error_log.txt", "a", encoding="utf-8") as f:
            f.write(f"Sample {idx+1}\nQuestion: {question}\nExpected: {expected_answer}\nGot: {agent_answer}\n---\n")

    results.append({
        "example": idx + 1,
        "question": question,
        "expected_answer": expected_answer,
        "agent_answer": agent_answer,
        "is_correct": is_correct,
        "metrics": metrics
    })

total_count = len(results)
accuracy = correct_count / total_count * 100

print(f"\n✅ ScienceQA Testing Completed!")
print(f"Total Samples: {total_count}")
print(f"Correct Answers: {correct_count}")
print(f"Accuracy: {accuracy:.2f}%")

with open("scienceqa_test_results_1000.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4, ensure_ascii=False)

print("Results saved in 'scienceqa_test_results_1000.json'")
print("Errors saved in 'error_log.txt'")
