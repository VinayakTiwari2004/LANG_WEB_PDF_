from datasets import load_dataset
import json
from agents.pdf_agent import PDFAgent
from agents.evaluator_agent import auto_eval

# ✅ 1. Dataset load karo – test split ka 50 samples lo
scienceqa_dataset = load_dataset("armanc/ScienceQA")["test"][:50]

# ✅ 2. PDF Agent initialize karo
agent = PDFAgent()

results = []
correct_count = 0

# ✅ 3. Har sample par test karo
for idx, sample in enumerate(scienceqa_dataset, start=1):
    question = sample["question"]
    context = sample["context"]
    expected_answer = sample["answer"]

    print(f"Testing sample {idx}...")

    # ✅ LLM se answer lo
    agent_answer = agent.answer(question, context)

    # ✅ auto evaluation metrics calculate karo
    metrics = auto_eval(agent_answer, question, [{"page_content": context}])

    # ✅ Exact match ya partial match check karo (case-insensitive)
    is_correct = expected_answer.lower() in agent_answer.lower()

    if is_correct:
        correct_count += 1

    # ✅ Result store karo
    results.append({
        "example": idx,
        "question": question,
        "expected_answer": expected_answer,
        "agent_answer": agent_answer,
        "is_correct": is_correct,
        "metrics": metrics
    })

# ✅ 4. Accuracy calculate karo
total_count = len(results)
accuracy = correct_count / total_count * 100

print(f"\n✅ ScienceQA Testing Completed!")
print(f"Total Samples: {total_count}")
print(f"Correct Answers: {correct_count}")
print(f"Accuracy: {accuracy:.2f}%")

# ✅ 5. Results ko JSON file me save karo
with open("scienceqa_test_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4, ensure_ascii=False)

print("Results saved in 'scienceqa_test_results.json'")
