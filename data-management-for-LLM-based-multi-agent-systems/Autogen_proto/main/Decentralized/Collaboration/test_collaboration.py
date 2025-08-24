import deepeval
import time
from deepeval import assert_test, evaluate
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.metrics import GEval
from deepeval.dataset import EvaluationDataset
from decentralized_collaboration import main
import pytest
import os
import asyncio
from datasets import load_dataset
os.environ["OPENAI_API_KEY"] = "YOUR API KEY"
ds = load_dataset("openai/gsm8k", "main")

i = 0
durees = []
benchmark = []
while i < 2:
    start_time = time.perf_counter()
    result = asyncio.run(main(ds["test"][i]["question"]))
    end_time = time.perf_counter()
    durees.append(end_time - start_time)
    test_case = LLMTestCase(
    input= ds["test"][i]["question"],
    # Remove [FINAL ANSWER] in string
    actual_output= result[14:],
    expected_output= ds["test"][i]["answer"]
    )
    benchmark.append(test_case)
    i+=1

dataset = EvaluationDataset(benchmark)
correctness_metric = GEval(
    name="Correctness",
    model="gpt-4o-mini",
    evaluation_steps=[
        "Check whether the facts in 'actual output' contradicts any facts in 'expected output'",
        "Vague language, or contradicting OPINIONS, are OK",
        "If the 'actual output' have the same result as the 'expected output', that is a big plus, even if the explaining of the result is not the same."
    ],
    evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
    threshold=0.60
)

mean = sum(durees)/len(durees)
print("durée moyenne de réponse du système multi-agents: ",mean, " seconds")
evaluate(dataset, [correctness_metric])
