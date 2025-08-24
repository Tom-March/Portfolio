import openai
import pandas as pd
from autogen import AssistantAgent, UserProxyAgent
import os
import re
import google.generativeai as genai
import json
import requests

# Charger la clé API OpenAI depuis le fichier .env
# Changer clé API en fonction du modèle utiliser
api_key = os.environ["OPENAI_API_KEY"]
model = genai.GenerativeModel("gemini-1.5-flash")

config = {
    "config_list": [
        {
            "model": "gpt-4o-mini",  # ou "gpt-4", "gpt-3.5-turbo"
            "api_key": api_key,
        }
    ],
    "temperature": 0
}

# Prompt envoyé à l'agent
prompt = """You are a Research Assistant specializing in **Software Engineering (SE)** and **Foundation Models (FM)**, including **Large Language Models (LLMs)** and **Generative AI (GenAI)**. A researcher is conducting a survey on technical blogs covering activities related to SE for FM/LLM/GenAI.

Your task is to **categorize the extracted text** from a blog post based on the categories listed below. The blog post may cover one or more activities related to SE for FM/LLM/GenAI. If the blog post does not fit any category, categorize it as **Others**.

---

## Activity Categories

1. **Requirements Engineering for FM/LLM/GenAI**
**Focus:** Methods for specifying requirements for FM/LLM/GenAI models.
**Method Categories:**
   1.1. Model Requirements Specification
   1.2. Data Requirements Specification

2. **SE for FM/LLM/GenAI Data Management**
**Focus:** Methods for managing data used specifically for FM/LLM/GenAI models, **not** general data management.
**Method Categories:**
   2.1. Dataset Collection
   2.2. Dataset Cleaning and Preparation
   2.3. Dataset Labeling and Annotation
   2.4. Feature Engineering
   2.5. Specialized Databases for FM/LLM/GenAI (e.g., embeddings and vector databases)
   2.6. RAG for FM/LLM/GenAI

3. **Foundation Model Fine-Tuning**
**Focus:** Methods for fine-tuning pre-trained Foundation Models, **not** for general machine learning.
**Method Categories:**
   3.1. Full Parameter Fine-Tuning of a Pre-Trained Model (**not** general model training)
   3.2. Low-Rank Adaptation (LoRA) for Foundation Models
   3.3. Reinforcement Learning from Human Feedback (RLHF)

4. **FM/LLM/GenAI Model Evaluation and Quality Assurance**
**Focus:** Methods for evaluating and ensuring the quality of FM/LLM/GenAI models.
**Method Categories:**
   4.1. Model Evaluation (e.g., benchmarks, metrics)
   4.2. Testing Strategies for FM/LLM/GenAI Models
   4.3. Model Fairness and Bias
   4.4. Model Explainability and Interpretability
   4.5. Model Safety and Compliance
   4.6. Model Risk and Trust

5. **FM/LLM/GenAI Model Deployment and Operation**
**Focus:** Methods for the operational deployment of FM/LLM/GenAI models themselves, **not** systems or applications.
**Method Categories:**
   5.1. Model Deployment on Cloud
   5.2. Model Deployment on Device (e.g., edge, mobile, PC)
   5.3. Model Monitoring
   5.4. Model Serving and Scaling
   5.5. Model Quantization, Pruning, or Distillation

6. **FM/LLM/GenAI-Based System Architecture or Orchestration**
**Focus:** Designing, building, or deploying systems, applications, and workflows that **integrate FM/LLM/GenAI models**.
**Method Categories:**
   6.1. Model and Prompt Chaining
   6.2. Workflow Orchestration for FM/LLM/GenAI
   6.3. FM/LLM/GenAI Agent, Copilot, or Assistant
   6.4. Guardrails for FM/LLM/GenAI
   6.5. Platforms/Tools/Studios for FM/LLM/GenAI

7. **SE for FM/LLM/GenAI Prompt Engineering**
**Focus:** Engineering and generating prompts for FM/LLM/GenAI models, **not** examples of prompts.
**Method Categories:**
   7.1. Automated Prompt Generation
   7.2. Prompt Engineering Techniques

8. **Others**

---

## Key Steps for Categorization

1. **Determine whether the blog post is about SE for FM/LLM/GenAI**
  - If no technical detail or example is provided (e.g., news, announcements, event recaps) about SE for FM/LLM/GenAI, categorize it as **Others**.
  - If the post **does not concern software engineering** for FM/LLM/GenAI as categories listed above, categorize it as **Others**.
  - If the post covers general AI/Machine Learning but **not specifically about FM/LLM/GenAI**, categorize it as **Others**.

2. **Identify relevant Method Categories and provide reasons**
  - Identify specific **Method Categories** (e.g., `4.6. Model Risk and Trust`) that are **explicitly mentioned and central** to the post. Define new methods under existing categories if unlisted methods are discussed.
  - **Do not assign categories** for general AI/ML work unless explicitly tied to Foundation Models. For example, discussing risks of CNN or RNN models should **not** be categorized under `4.6. Model Risk and Trust`.

3. **Determine the Primary Method Category**
   - Based on the identified **Method Categories**, choose the one that best represents the **central focus** of the post. Provide a **Confidence Score (1-10)** based on how strongly the blog content supports that Method Category.

### Confidence Score Guidelines

- **1-2**: Very Low Relevance
- **3-4**: Low Relevance
- **5-6**: Moderate Relevance
- **7-8**: High Relevance
- **9-10**: Very High Relevance

---

## Final Categorization

1. **Think Step-by-Step**: Think through the "## Key Steps for Categorization" step-by-step, think out loud for **each** step.
2. **Final Categorization**: Provide the most relevant **Method Categories only** in the template format (sorted by relevance). **Only list Method Categories**, not activity categories.
<template>
- **Primary Method Category**: <Method Category> (Confidence: <1-10>)
- **Additional Method Categories**: <Method Category> (Confidence: <1-10>), <Method Category> (Confidence: <1-10>), ...
</template>
"""

# Créer un agent AutoGen
agent = AssistantAgent(name="CSVProcessor", system_message=prompt, llm_config= config)

# Définir l'agent utilisateur qui interagira avec l'agent Assistant
user_agent = UserProxyAgent(name="User", human_input_mode = "NEVER")

# Fonction de traitement avec l'agent
def process_csv_with_agent(csv_file_path):
   """
   Fonction qui charge un fichier CSV et demande à l'agent d'effectuer une tâche donnée.
   """
   # Charger le CSV
   df = pd.read_csv(csv_file_path)
   results = []
   
   for idx, row in df.iterrows():
      url = row.get("link")
      if not isinstance(url, str) or not url.startswith("http"):
            results.append({"id": row["id"], "category": "None", "confidence":1 ,"activities": "[None]", "activities_confidence": [1]})
            continue

      prompt = f"""
               Here is the blog URL: {url}
               Analyze it using your categorization framework, and respond with the template.
               Your final answer should be like this:
               <template>
               - **Primary Method Category**: <Method Category> (Confidence: <1-10>)
               - **Additional Method Categories**: <Method Category> (Confidence: <1-10>), <Method Category> (Confidence: <1-10>), ...
               </template>
               Find at least 1 additional method categories.
               Please end your message after answering. Do not ask follow-up questions.
            """ 
      response = user_agent.initiate_chat(agent, message=prompt, max_turns=1)
      content = response.chat_history[-1]["content"]

      try:
            category_line = content.splitlines()[-3]
            activities_line = content.splitlines()[-2]
            category = category_line.split(":", 1)[1].strip()
            match = re.search(r"Confidence:\s*(\d+)", category)
            if match:
               confidence = int(match.group(1))
            category = category.split("(")[0].strip()
            activities = activities_line.split(":", 1)[1].strip()
            list_activities = []
            list_confidence = []
            if activities != "None":
               activities = [i.strip() for i in activities.split("),")]
               for activity in activities:
                  list_activities.append(activity.split("(")[0].strip())
                  match = re.search(r"Confidence:\s*(\d+)", activity)
                  if match:
                     list_confidence.append(int(match.group(1)))
      except Exception as e:
            print(f"Error parsing response for row {idx}: {e}")
            category, confidence, list_activities, list_confidence = "None", 1, "[]", [1]

      results.append({"id": row["id"], "category": category, "confidence": confidence, "activities": list_activities, "activities_confidence": list_confidence})

    # Sauvegarder les résultats
   output_df = pd.DataFrame(results)
   #output_df.to_csv("SE4FM_results.csv", index=False)
   output_df.to_csv("test.csv", index=False)
   
def process_csv_with_gemini(csv_path, output_path="SE4FM_results.csv"):
    df = pd.read_csv(csv_path)
    results = []

    for idx, row in df.iterrows():
         url = row.get("link")
         if not isinstance(url, str) or not url.startswith("http"):
            results.append({"id": row["id"], "category": "None", "confidence":1 ,"activities": "[None]", "activities_confidence": [1]})
            continue

         # Construire le prompt de la requête
         user_prompt = prompt + f"""
               Here is the blog URL: {url}
               Analyze it using your categorization framework, and respond with the template.
               Your final answer should be like this:
               <template>
               - **Primary Method Category**: <Method Category> (Confidence: <1-10>)
               - **Additional Method Categories**: <Method Category> (Confidence: <1-10>), <Method Category> (Confidence: <1-10>), ...
               </template>
               Find at least 1 additional method categories.
               Please end your message after answering. Do not ask follow-up questions.
            """ 
            
         try:
            response = model.generate_content(user_prompt)
            content = response.text.strip()
            category_line = content.splitlines()[-2]
            activities_line = content.splitlines()[-1]
            category = category_line.split(":", 1)[1].strip()
            match = re.search(r"Confidence:\s*(\d+)", category)
            if match:
               confidence = int(match.group(1))
            category = category.split("(")[0].strip()
            activities = activities_line.split(":", 1)[1].strip()
            list_activities = []
            list_confidence = []
            if activities != "None":
               activities = [i.strip() for i in activities.split("),")]
               for activity in activities:
                  list_activities.append(activity.split("(")[0].strip())
                  match = re.search(r"Confidence:\s*(\d+)", activity)
                  if match:
                     list_confidence.append(int(match.group(1)))

         except Exception as e:
            print(f"Error parsing response for row {idx}: {e}")
            category, confidence, list_activities, list_confidence = "None", 1, "[]", [1]

         results.append({"id": row["id"], "category": category, "confidence": confidence, "activities": list_activities, "activities_confidence": list_confidence})

    # Sauvegarde
    output_df = pd.DataFrame(results)
    output_df.to_csv(output_path, index=False)

def query_qwen(user_prompt: str) -> str:
    try:
        final_prompt = prompt + user_prompt
        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": "KEY",
                "Content-Type": "application/json"
            },
            data=json.dumps({
                "model": "qwen/qwen-2.5-72b-instruct",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": final_prompt
                            }
                        ]
                    }
                ]
            })
        )

        # Charger réponse JSON
        response = response.text.splitlines()[-1]
        response_json = json.loads(response)
        return response_json["choices"][0]["message"]["content"]

    except Exception as e:
        print(f"[!] Erreur Qwen : {e}")
        return "Primary Method Category: None (Confidence: 1)\nAdditional Method Categories: None"

def process_csv_with_qwen(csv_path, output_path="SE4FM_results_qwen.csv"):
    df = pd.read_csv(csv_path)
    results = []

    for idx, row in df.iterrows():
      url = row.get("link")
      if not isinstance(url, str) or not url.startswith("http"):
            results.append({
               "id": row["id"],
               "category": "None",
               "confidence": 1,
               "activities": "[None]",
               "activities_confidence": [1]
            })
            continue

      user_prompt = f"""
      Here is the blog URL: {url}
      Analyze it using your categorization framework, and respond with the template.
      Your final answer should be like this and ONLY this:
      <template>
      - **Primary Method Category**: <Method Category> (Confidence: <1-10>)
      - **Additional Method Categories**: <Method Category> (Confidence: <1-10>), ...
      </template>
      Find at least 1 additional method category.
      Do not ask follow-up questions.
      """

      output = query_qwen(user_prompt)

      try:  
            lines = output.strip().splitlines()[-4:]
            category_line = next((l for l in lines if "Primary Method Category" in l), None)
            activities_line = next((l for l in lines if "Additional Method Categories" in l), None)

            if not category_line or not activities_line:
               raise ValueError("Réponse incomplète.")

            # Extraire catégorie principale
            category = category_line.split(":", 1)[1].strip()
            match = re.search(r"Confidence:\s*(\d+)", category)
            confidence = int(match.group(1)) if match else 1
            category = category.split("(")[0].strip()

            # Extraire méthodes supplémentaires
            activities = activities_line.split(":", 1)[1].strip()
            list_activities = []
            list_confidence = []

            if activities.lower() != "none":
               activity_parts = [i.strip() for i in activities.split("),")]
               for activity in activity_parts:
                  list_activities.append(activity.split("(")[0].strip())
                  match = re.search(r"Confidence:\s*(\d+)", activity)
                  if match:
                        list_confidence.append(int(match.group(1)))
      except Exception as e:
            print(f"[!] Erreur parsing ligne {idx}: {e}")
            category, confidence, list_activities, list_confidence = "None", 1, "[None]", [1]

      results.append({
            "id": row["id"],
            "category": category,
            "confidence": confidence,
            "activities": list_activities,
            "activities_confidence": list_confidence
      })
    pd.DataFrame(results).to_csv(output_path, index=False)

# Exemple d'utilisation : envoyer un fichier CSV et donner une instruction
if __name__ == "__main__":
    process_csv_with_qwen("./results_filtered.csv")
