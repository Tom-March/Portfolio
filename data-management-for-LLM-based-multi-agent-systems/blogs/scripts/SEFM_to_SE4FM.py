import pandas as pd
"""
# Charger le CSV en ignorant la première colonne vide
df = pd.read_csv("voted.csv", usecols=[0,1])
df2 = pd.read_csv("results_all.csv")

# Filtrer les lignes où category est différent de "Others"
df_filtered = df[df["category"] != "Others"]

# Récupérer uniquement les colonnes utiles : id et url
df_links = df2[["id", "link"]]

# Joindre les URLs aux résultats sans changer leur ordre
df_final = pd.merge(df_filtered, df_links, on="id", how="left")

# Sauvegarder le résultat dans un nouveau fichier (optionnel)
df_final.to_csv("results_filtered.csv", index=False)
"""

#df = pd.read_csv("results_all.csv")
df = pd.read_csv("./results_all.csv")
#df2 = pd.read_csv("voted.csv")
df2 = pd.read_csv("./voted.csv")

# Renommer la colonne 'category' en 'tasks'
df2 = df2.rename(columns={"category": "tasks"})

# Fusionner sur 'id'
merged = pd.merge(df, df2, on="id", how="inner")
cat = []
for idx, row in merged.iterrows():
    task = row["tasks"]
    if "1" in task[0] or "Requirements Engineering for FM/LLM/GenAI" in task:
        cat.append("Requirements Engineering for FM/LLM/GenAI")
        continue
    if "2" in task[0] or "SE for FM/LLM/GenAI Data Management" in task:
        cat.append("SE for FM/LLM/GenAI Data Management")
        continue
    if "3" in task[0] or "Foundation Model Fine-Tuning" in task:
        cat.append("Foundation Model Fine-Tuning")
        continue
    if "4" in task[0] or "FM/LLM/GenAI Model Evaluation and Quality Assurance" in task:
        cat.append("FM/LLM/GenAI Model Evaluation and Quality Assurance")
        continue
    if "5" in task[0] or "FM/LLM/GenAI Model Deployment and Operation" in task:
        cat.append("FM/LLM/GenAI Model Deployment and Operation")
        continue
    if "6" in task[0] or "FM/LLM/GenAI-Based System Architecture or Orchestration" in task:
        cat.append("FM/LLM/GenAI-Based System Architecture or Orchestration")
        continue
    if "7" in task[0] or "SE for FM/LLM/GenAI Prompt Engineering" in task:
        cat.append("SE for FM/LLM/GenAI Prompt Engineering")
        continue
    if "8" in task[0] or "Others" in task:
        cat.append("Others")
        continue

merged["tasks"] = merged["tasks"].apply(lambda x: [x] if pd.notna(x) else [])

merged["activity"] = cat
# Réorganiser les colonnes
ordered = merged[["id", "company", "activity", "tasks", "title", "link"]]



# Sauvegarder dans un nouveau fichier
ordered.to_csv("SE4FM_activities.csv", index=False)