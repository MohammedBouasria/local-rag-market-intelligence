
import json
from ollama import chat


def generate_report(query, docs):

    if not docs:
        return (
            "Insufficient evidence: no sufficiently "
            "relevant documents were retrieved to "
            "answer this question."
        )
    print("DEBUG V2 : génération avec sources vérifiables")

    #Préparer les documents récupérés
    context = json.dumps(
        docs,
        ensure_ascii=False,
        indent=2
    )

    #Instructions de génération
    system_prompt = """
        You are a rigorous market research analyst.

        Your task is to answer using ONLY the provided documents.

        STRICT RULES:
        1. Do not invent facts, figures or explanations.
        2. Cite the document ID for every factual claim.
        3. Never attribute a CAGR to a specific market
        unless the document explicitly identifies it.
        4. Do not infer motivations, causes or market drivers
        without explicit supporting evidence.
        5. Distinguish confirmed facts from missing information.
        6. If evidence is insufficient, clearly explain why.
        7. Do not use external knowledge to fill gaps.

        REPORT STRUCTURE:
        - Confirmed findings
        - Limitations of the available data
        - Conclusion

        Use precise, neutral language.
    """

    response = chat(
        model="qwen3:8b",
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": (
                    f"Research question:\n{query}\n\n"
                    f"Available documents:\n{context}\n\n"
                    "Generate an evidence-based report."
                )
            }
        ],
        think = True,
        options={
            "temperature": 0
        }
    )

    #Statistiques de performance Ollama
    ns = 1_000_000_000

    print("\n--- Performance Ollama ---")

    print(
        f"Durée totale : "
        f"{(response.total_duration or 0) / ns:.2f} s"
    )

    print(
        f"Chargement modèle : "
        f"{(response.load_duration or 0) / ns:.2f} s"
    )

    print(
        f"Tokens en entrée : "
        f"{response.prompt_eval_count}"
    )

    print(
        f"Tokens générés : "
        f"{response.eval_count}"
    )

    eval_seconds = (response.eval_duration or 0) / ns
    tokens = response.eval_count or 0

    if eval_seconds > 0:
        print(
            f"Vitesse : {tokens / eval_seconds:.2f} tokens/s"
        )

    print("--------------------------\n")

    return response.message.content