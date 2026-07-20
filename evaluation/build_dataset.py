import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "data" / "eval_questions.json"
OUTPUT_PATH = PROJECT_ROOT / "evaluation" / "data" / "ragas_eval_dataset.json"


def load_questions() -> list[dict]:
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def merge_sample(item: dict, result: dict) -> dict:
    """
    目标：把人工题库 item 和项目运行结果 result 合并成 RAGAS 单条样本。
    """
    return {
        "user_input": item["user_input"],
        "reference": item["reference"],
        "response": result["response"],
        "retrieved_contexts": result["retrieved_contexts"],
    }


def build_eval_dataset() -> list[dict]:
    from backend.services.rag_service import RagService

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rag_service = RagService()
    questions = load_questions()

    samples = []
    for item in questions:
        result = rag_service.ask_for_eval(item["user_input"])
        sample = merge_sample(item, result)
        samples.append(sample)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    return samples


if __name__ == "__main__":
    dataset = build_eval_dataset()
    print(f"已生成 {len(dataset)} 条评估样本: {OUTPUT_PATH}")
