import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from langchain_community.chat_models import ChatTongyi
from ragas.dataset_schema import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerCorrectness, ContextPrecision, ContextRecall, Faithfulness
from ragas.metrics.base import MetricWithLLM
from ragas.run_config import RunConfig

from backend.core import config

DATA_DIR = PROJECT_ROOT / "evaluation" / "data"
RESULT_DIR = PROJECT_ROOT / "evaluation" / "results"
DATASET_PATH = DATA_DIR / "ragas_eval_dataset.json"
RESULT_CSV_PATH = RESULT_DIR / "ragas_eval_result.csv"
RESULT_JSON_PATH = RESULT_DIR / "ragas_eval_result.json"


def load_eval_dataset() -> list[dict]:
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_metrics():
    return [
        Faithfulness(),
        ContextPrecision(),
        ContextRecall(),
        AnswerCorrectness(weights=[1.0, 0.0]),
    ]


def init_metric(metric, evaluator_llm, run_config: RunConfig):
    if isinstance(metric, MetricWithLLM):
        metric.llm = evaluator_llm
    metric.init(run_config)


def score_sample(metric, sample: dict) -> float:
    return metric.single_turn_score(SingleTurnSample(**sample), callbacks=[])


def run_eval():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    samples = load_eval_dataset()
    run_config = RunConfig(timeout=180, max_retries=1, max_workers=1)
    evaluator_llm = LangchainLLMWrapper(
        ChatTongyi(model=config.chat_model_name),
        run_config=run_config,
    )

    metrics = build_metrics()
    for metric in metrics:
        init_metric(metric, evaluator_llm, run_config)

    rows = []
    for sample in samples:
        row = dict(sample)
        for metric in metrics:
            try:
                row[metric.name] = score_sample(metric, sample)
            except Exception as exc:
                row[metric.name] = None
                row[f"{metric.name}_error"] = str(exc)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(RESULT_CSV_PATH, index=False, encoding="utf-8-sig")
    df.to_json(RESULT_JSON_PATH, orient="records", force_ascii=False, indent=2)
    return df


if __name__ == "__main__":
    result_df = run_eval()
    print(result_df)
    print(f"已生成评估结果 CSV: {RESULT_CSV_PATH}")
    print(f"已生成评估结果 JSON: {RESULT_JSON_PATH}")
