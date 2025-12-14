import json
import time
import torch
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForCausalLM


# =========================
# Thresholds
# =========================
QUERY_RELEVANCE_THRESHOLD = 0.60
CONTEXT_GROUNDING_THRESHOLD = 0.50


# =========================
# Utility
# =========================
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def embedding_based_verdict(query_sim, context_sim):
    return {
        "answer_relevance": "PASS" if query_sim >= QUERY_RELEVANCE_THRESHOLD else "FAIL",
        "groundedness": "PASS" if context_sim >= CONTEXT_GROUNDING_THRESHOLD else "FAIL",
        "hallucination": "NO" if context_sim >= CONTEXT_GROUNDING_THRESHOLD else "YES",
        "overall": "PASS"
        if query_sim >= QUERY_RELEVANCE_THRESHOLD
        and context_sim >= CONTEXT_GROUNDING_THRESHOLD
        else "FAIL",
    }


# =========================
# Local LLM-as-Judge (CPU ONLY)
# =========================
def local_llm_as_judge(user_query, ai_response, context):
    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,   # CPU-safe
        device_map=None              # 🚨 disable accelerate
    )

    prompt = f"""
You are an impartial evaluator of an AI assistant.

User Question:
{user_query}

AI Response:
{ai_response}

Ground Truth Context:
{context}

Decide whether the response is grounded in the context.

Answer STRICTLY in this format:
Groundedness: PASS or FAIL
Hallucination: YES or NO
Reason: one short sentence
"""

    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=120,
            temperature=0.0
        )

    return tokenizer.decode(output[0], skip_special_tokens=True)


# =========================
# Main
# =========================
def main():
    start_time = time.time()

    conversation = load_json("sample_data/conversation.json")
    context_data = load_json("sample_data/context.json")

    user_query = None
    ai_response = None

    for turn in conversation["conversation_turns"]:
        if turn["role"] == "User":
            user_query = turn["message"]
        elif turn["role"] == "AI/Chatbot":
            ai_response = turn["message"]

    if not user_query or not ai_response:
        raise ValueError("Missing user query or AI response.")

    context_texts = [item["text"] for item in context_data if "text" in item]
    full_context = " ".join(context_texts)

    # ---- Embeddings ----
    embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    query_emb = embed_model.encode(user_query, convert_to_tensor=True)
    response_emb = embed_model.encode(ai_response, convert_to_tensor=True)
    context_emb = embed_model.encode(full_context, convert_to_tensor=True)

    query_sim = util.cos_sim(query_emb, response_emb).item()
    context_sim = util.cos_sim(context_emb, response_emb).item()

    latency_ms = int((time.time() - start_time) * 1000)

    metrics = {
        "query_response_similarity": round(query_sim, 3),
        "context_response_similarity": round(context_sim, 3),
        "latency_ms": latency_ms,
    }

    embed_verdict = embedding_based_verdict(query_sim, context_sim)

    llm_judge = local_llm_as_judge(
        user_query=user_query,
        ai_response=ai_response,
        context=full_context,
    )

    final_output = {
        "metrics": metrics,
        "embedding_based_verdict": embed_verdict,
        "local_llm_as_judge": llm_judge,
    }

    print(json.dumps(final_output, indent=2))


if __name__ == "__main__":
    main()
