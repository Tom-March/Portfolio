import deepeval
import time
from deepeval import assert_test, evaluate
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.metrics import GEval
from deepeval.dataset import EvaluationDataset
from decentralized_debate import main
import pytest
import os
import asyncio
from datasets import load_dataset
os.environ["OPENAI_API_KEY"] = "YOUR API KEY"
ds = load_dataset("openai/gsm8k", "main")

i = 0
benchmark = []
durees = []
#api = []
while i < 3:
    start_time = time.perf_counter()
    result = asyncio.run(main(ds["test"][i]["question"]))
    end_time = time.perf_counter()
    if result[1] is not None:
        api_calls = result[1]
    if result[0] == None:
        answer = "0"
    else:
        answer = result[0]
    
    durees.append(end_time - start_time)
    
    test_case = LLMTestCase(
    input= ds["test"][i]["question"],
    # Remove [FINAL ANSWER] in string
    actual_output= answer,
    expected_output= ds["test"][i]["answer"].splitlines()[-1].split(" ")[1]
    )
    benchmark.append(test_case)
    #api.append(api_calls)
    i+=1

dataset = EvaluationDataset(benchmark)
correctness_metric = GEval(
    name="Correctness",
    model="gpt-4o-mini",
    criteria="Determine if the final value given in the answer 'actual output' is the same as given on the 'expected output'.",
    evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
    threshold=0.75
)

mean = sum(durees)/len(durees)
mean_api = api_calls / i
print("durée moyenne de réponse du système multi-agents: ",mean, " seconds")
print(f"\n nombre total d'appels API en moyenne : {mean_api}")
evaluate(dataset, [correctness_metric])
