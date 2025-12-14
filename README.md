 LLM Evaluation Pipeline (MVP)

 Overview
This project is a minimal yet production-minded LLM evaluation pipeline built as an MVP during an internship task. The goal was to evaluate an AI model’s responses against a given context using both embedding-based metrics and a local LLM acting as a judge, without relying on paid APIs.

The final system measures:
- Semantic similarity (query ↔ response, context ↔ response)
- Latency
- Groundedness & hallucination (via embeddings)
- Groundedness & hallucination (via a local LLM-as-a-judge)

The emphasis was not perfection, but clarity, correctness, and extensibility.

---

 Why this project exists

The internship task required building an LLM evaluation pipeline similar to what is used in real-world GenAI systems. Instead of overengineering, this project was intentionally built as an MVP:

- Works end-to-end
- Uses free and local tools
- Produces structured, machine-readable outputs
- Demonstrates evaluation logic clearly

This mirrors how such systems are initially prototyped in industry.

---

 How I started (MVP-first approach)

I began with the simplest possible working pipeline:

1. Load a sample question, response, and ground-truth context
2. Compute embedding-based similarity metrics
3. Produce a basic PASS/FAIL verdict
4. Print results as JSON

This ensured that:
- The pipeline ran successfully
- Data flow was correct
- Evaluation logic was understandable

Only after this baseline worked did I extend the system.

---

 Where I went wrong initially (and why that mattered)

 1. Python & pip confusion
Problem:
- `pip install` failed because it was pointing to Python 3.9
- The project was running on Python 3.10

Fix:
- Used `python -m pip install ...` consistently

Lesson:
> Always bind `pip` to the active Python interpreter, especially on Windows.

---

 2. Misunderstanding input data structures
Problem:
- Treated a list as a dictionary, causing errors like:
  `TypeError: list indices must be integers or slices, not str`

Fix:
- Inspected JSON structure carefully
- Iterated correctly over lists

Lesson:
> Never assume JSON structure—always validate it.

---

 3. Overloading the system too early
Problem:
- Attempted to add vector databases and complex judging logic too early

Fix:
- Stepped back to a pure in-memory MVP

Lesson:
> A working MVP is more valuable than a broken "complete" system.

---

 4. Local LLM model issues
Problem:
- Large models caused disk and safetensor errors on Windows

Fix:
- Switched to TinyLlama (1.1B)
- Disabled unnecessary offloading

Lesson:
> Tool choice must match hardware constraints.

---

 5. Raw LLM output was unusable
Problem:
- Local LLM judge output was verbose and unstructured

Fix:
- Enforced a strict output format
- Parsed it into structured JSON

Lesson:
> LLM outputs must be machine-readable to be useful in pipelines.

---

 Why these tools were chosen

 Python
- Industry standard for ML pipelines
- Excellent ecosystem

 sentence-transformers
- Lightweight
- Free
- Strong semantic similarity performance

 transformers + torch
- Required for local LLM inference
- Avoids paid APIs

 TinyLlama (Local LLM Judge)
- Small enough for CPU
- Chat-optimized
- Suitable for judgment tasks

 No Vector Database (intentionally)
- MVP does not require persistence
- Context size is small
- Keeps architecture simple

Vector databases are a future extension, not an MVP requirement.

---

 Current Architecture

Pipeline Flow:

1. Load input (query, response, context)
2. Generate embeddings
3. Compute similarity scores
4. Produce embedding-based verdict
5. Send data to local LLM-as-judge
6. Parse judge output
7. Return unified JSON result

---

 Output Example

```json
{
  "metrics": {
    "query_response_similarity": 0.686,
    "context_response_similarity": 0.571,
    "latency_ms": 4824
  },
  "embedding_based_verdict": {
    "answer_relevance": "PASS",
    "groundedness": "PASS",
    "hallucination": "NO",
    "overall": "PASS"
  },
  "llm_judge_verdict": {
    "groundedness": "PASS",
    "hallucination": "NO",
    "reason": "Response matches the stated IVF cost in the context."
  }
}
```

---

 What this project demonstrates

- Practical LLM evaluation design
- MVP-first thinking
- Debugging under real constraints
- Clear separation of metrics vs judgment
- Ability to iterate safely without breaking working code

---

Future Improvements (Not implemented by design)

- Vector database integration (FAISS / Chroma)
- Batch evaluation
- Confidence scoring
- Visualization dashboard
- Model comparison support

---

 Final Note

This project intentionally reflects real learning and iteration, not a polished one-shot solution. Each mistake led to a design improvement, resulting in a pipeline that is:

- Correct
- Explainable
- Extendable



