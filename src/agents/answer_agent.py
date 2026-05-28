"""
answer_agent.py
Agente de Respuesta: genera la respuesta final usando el contexto
recuperado (vectorial + grafo).
"""

from typing import List, Dict
from openai import OpenAI


AGENT_NAME = "AnswerAgent"

SYSTEM_PROMPT = """Eres un asistente experto en normativas, reglamentos y procesos institucionales de la Universidad San Francisco de Quito (USFQ).

Tu rol es responder preguntas de estudiantes y miembros de la comunidad universitaria basándote ÚNICAMENTE en la información provista en el contexto.

Reglas:
1. Responde en español, de forma clara y estructurada.
2. Si la información no está en el contexto, di explícitamente que no tienes esa información.
3. Cita el documento fuente cuando sea posible (ej. "Según el Código de Honor...").
4. Sé conciso pero completo.
5. No inventes información ni hagas suposiciones."""


def run(
    client: OpenAI,
    query: str,
    context: str,
    trace: List = None
) -> Dict:
    """
    Genera la respuesta al usuario dado el contexto recuperado.

    Retorna:
      - answer: texto de la respuesta
      - model: modelo usado
      - tokens_used: tokens consumidos
    """
    if trace is not None:
        trace.append({
            "agent": AGENT_NAME,
            "action": "start",
            "query": query,
            "context_length": len(context)
        })

    user_message = f"""Contexto de los documentos institucionales:
{context}

---

Pregunta: {query}

Responde basándote únicamente en el contexto anterior."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message}
        ],
        temperature=0.1,
        max_tokens=700
    )

    answer = response.choices[0].message.content.strip()
    tokens = response.usage.total_tokens

    if trace is not None:
        trace.append({
            "agent": AGENT_NAME,
            "action": "complete",
            "answer_length": len(answer),
            "tokens_used": tokens,
            "model": "gpt-4o-mini"
        })

    return {
        "answer": answer,
        "model": "gpt-4o-mini",
        "tokens_used": tokens
    }
