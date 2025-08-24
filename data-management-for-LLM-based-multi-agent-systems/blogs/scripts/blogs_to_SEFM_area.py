from openai import OpenAI
import pandas as pd
from autogen import AssistantAgent, UserProxyAgent
import os
import google.generativeai as genai
import dashscope
import requests
import json
import re

# Charger la clé API OpenAI depuis le fichier .env
api_key = os.environ["GEMINI_API_KEY"]
model = genai.GenerativeModel("gemini-1.5-flash")

client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key= os.environ["OPENAI_API_KEY"],
)

#config = {
#    "config_list": [
#        {
#            "model": "gemini-1.5-flash",  # ou "gpt-4", "gpt-3.5-turbo"
#            "api_key": api_key,
#        }
#    ],
#    "temperature": 0
#}

# Prompt envoyé à l'agent
prompt = """**You are a Research Assistant with expertise in Software Engineering (SE) and Foundation Models (FM), including Large Language Models (LLMs) and Generative AI (GenAI).** Your task is to **categorize text extracted from a blog post** into one of the following categories. Follow the definitions and questions carefully, and reason through the options step-by-step before deciding.

---

## Categories

### **Category 1: SE for FM/LLM/GenAI-based Systems**

- **Definition**: Blogs focused on the software engineering work needed to **build, manage, or support FM/LLM/GenAI-based systems**. This includes software tools and platforms, architectures and infrastructure, and data or model management specific to FM/LLM/GenAI systems.
- **Key Requirement**: The blog must provide technical details, and its central theme must be about software engineering efforts for **FM/LLM/GenAI models or systems**—**not** generic AI/Machine Learning, general cloud infrastructure, or non-AI systems.
- **Questions to Consider**:
  1. Does the blog describe **software infrastructure, architecture, tools, platforms, studios, or workflows specifically for FM/LLM/GenAI**?
  2. Is the discussion about **software engineering challenges unique to FM/LLM/GenAI systems** (not for generic AI/Machine Learning), such as model management, data management, model deployment, etc.?
  3. Does the blog describe **integrating FM/LLM/GenAI models into software applications or systems**? For example, integrating FM/LLM/GenAI models, building an AI agent, or orchestrating FM/LLM/GenAI models.
  > **Note**: Blogs in this category should be specific to FM/LLM/GenAI-related engineering. Software engineering for general AI/ML or non-AI systems is **not applicable**.
- **Examples**:
  - Development platforms, studio, or cloud services for creating FM/LLM/GenAI applications.
  - Tools or workflows for integrating FM/LLM/GenAI models into software systems.
  - Data management solutions for FM/LLM/GenAI, such as Retrieval-Augmented Generation (RAG) and specialized databases.
  - Model deployment pipelines or custom infrastructure built specifically for FM/LLM/GenAI-based systems.

### **Category 2: Others**

- **Definition**: Blogs that **do not discuss** the about the first category of FM/LLM/GenAI and Software Engineering or **do not provide technical details**.
- **Key Requirement**: The blog does not provide technical details, or its central theme is not about FM/LLM/GenAI and Software Engineering.
- **Questions to Consider**:
  1. Does the blog **lack discussion** about using FM/LLM/GenAI technologies directly for software engineering tasks?
  2. Is the blog about software engineering for **general AI/Machine Learning rather than FM/LLM/GenAI**, or does it discuss applications of **FM/LLM/GenAI outside the software engineering domain** (e.g., customer service, healthcare, robotics)?
  3. Is the blog's central theme **not** about FM/LLM/GenAI and Software Engineering?
  4. Does the blog provide **non-technical content** without detailed discussions on FM/LLM/GenAI and Software Engineering?
- **Examples**:
  - News articles or announcements about FM/LLM/GenAI and SE without technical details.
  - Blogs about business applications of FM/LLM/GenAI without an SE focus, such as in healthcare or robotics.
  - General discussions on cloud infrastructure, development pipelines, or vehicle software architecture without FM/LLM/GenAI relevance.

---

## Key Decision Points for Categorization

1. **Does the blog fit into Category 1: SE for FM/LLM/GenAI-based Systems?**
  - Answer **each** of the **Questions to Consider** for Category 1 explicitly. Refer to the **Definition**, **Key Requirement**, and **Examples** under Category 1.

2. **Does the blog fit into Category 2: Others?**
  - Answer **each** of the **Questions to Consider** for Category 2 explicitly. Refer to the **Definition**, **Key Requirement**, and **Examples** under Category 2.

---

## Final Answer Format

1. **Think Step-by-Step**: Think through the "## Key Decision Points for Categorization" step-by-step. Answer **each** of the **Questions to Consider**.
2. **Justification**: Provide a brief justification for your category choice based on your reasoning.
3. **Final Answer**: Provide your final category choice in the format:
  - `CATEGORY: <Your Category>` (e.g., `CATEGORY: FM/LLM/GenAI for SE`)
  - `CONFIDENCE: <Your Confidence Score (1-10)>`
    - 1-2: Very Low Confidence
    - 3-4: Low Confidence
    - 5-6: Moderate Confidence
    - 7-8: High Confidence
    - 9-10: Very High Confidence
"""

# Créer un agent AutoGen
#agent = AssistantAgent(name="CSVProcessor", system_message=prompt, llm_config= config)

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
          results.append({"id": idx, "category": "Others", "confidence": 1})
          continue

      prompt = f"""
              Here is the blog URL: {url}
              Analyze it using your categorization framework, and respond with:
              CATEGORY: <...>
              CONFIDENCE: <1-10>
              Do not put any quote in your final answer.
              Please end your message after answering. Do not ask follow-up questions.
            """ 
      response = user_agent.initiate_chat(agent, message=prompt, max_turns=1)
      content = response.chat_history[-1]["content"]

      try:
          category_line = content.splitlines()[-2]
          confidence_line = content.splitlines()[-1]
          category = category_line.split(":")[1].strip()
          confidence = int(confidence_line.split(":")[1].strip())
      except Exception as e:
          print(f"Error parsing response for row {idx}: {e}")
          category, confidence = "Others", 5

      results.append({"id": idx, "category": category, "confidence": confidence})

    # Sauvegarder les résultats
    output_df = pd.DataFrame(results)
    output_df.to_csv("categorized_results.csv", index=True)


def process_csv_with_gemini(csv_path, output_path="categorized_results_gemini.csv"):
    df = pd.read_csv(csv_path)
    results = []

    for idx, row in df.iterrows():
        url = row.get("link")
        if not isinstance(url, str) or not url.startswith("http"):
            results.append({"id": idx, "category": "Others", "confidence": 1})
            continue

        # Construire le prompt de la requête
        user_prompt = prompt + f"""
              Here is the blog URL: {url}
              Analyze it using your categorization framework, and respond with:
              CATEGORY: <...>
              CONFIDENCE: <1-10>
              Do not put any quote in your final answer. Your answer MUST NOT look like this:
              `CATEGORY: <...>`
              `CONFIDENCE: <1-10>`
              or like this:
              **CATEGORY: <...>**
              **CONFIDENCE: <1-10>**
              Please end your message after answering. Do not ask follow-up questions.
            """ 

        try:
            response = model.generate_content(user_prompt)
            content = response.text.strip()
            lines = content.splitlines()
            category_line = next((line for line in lines if "CATEGORY:" in line.upper()), "CATEGORY: Others")
            confidence_line = next((line for line in lines if "CONFIDENCE:" in line.upper()), "CONFIDENCE: 5")

            category = category_line.split(":")[1].strip()
            confidence = int(confidence_line.split(":")[1].strip())

        except Exception as e:
            print(f"[!] Erreur ligne {idx}: {e}")
            category, confidence = "Others", 5

        results.append({"id": idx, "category": category, "confidence": confidence})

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
                            }]}]
                })
        )
        
        response = response.text.splitlines()[-1]
        response = json.loads(response)
        return response["choices"][0]["message"]["content"]

    except Exception as e:
        print(f"[!] Erreur Qwen : {e}")
        return "CATEGORY: Others\nCONFIDENCE: 5"


def process_csv_with_qwen(csv_path, output_path="categorized_results_qwen.csv"):
    df = pd.read_csv(csv_path)
    results = []

    for idx, row in df.iterrows():
        url = row.get("link")
        if not isinstance(url, str) or not url.startswith("http"):
            results.append({"id": idx, "category": "Others", "confidence": 1})
            continue

        user_prompt = f"""
            Here is the blog URL: {url}
            Analyze it using your categorization framework, your answer will only contain THIS:
                CATEGORY: <...>
                CONFIDENCE: <1-10>
            Do not put any quote in your final answer.
            Please end your message after answering. Do not ask follow-up questions.
            """ 
        output = query_qwen(user_prompt)
        try:
            lines = output.splitlines()
            category_line = next((l for l in lines if "CATEGORY:" in l.upper()))
            confidence_line = next((l for l in lines if "CONFIDENCE:" in l.upper()))
            category = category_line.split(":")[1].strip()
            match = re.search(r"CONFIDENCE:\s*(\d+)", confidence_line)
            if match:
                confidence = int(match.group(1))
        except Exception as e:
            print(f"Erreur parsing ligne {idx}: {e}")
            category, confidence = "Others", 5

        results.append({"id": idx, "category": category, "confidence": confidence})

    pd.DataFrame(results).to_csv(output_path, index=False)
    print(f"Résultats sauvegardés dans {output_path}")


# Exemple d'utilisation : envoyer un fichier CSV et donner une instruction
if __name__ == "__main__":
    process_csv_with_qwen("./results_all.csv")
