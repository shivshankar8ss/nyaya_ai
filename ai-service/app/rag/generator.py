# import os
# from openai import OpenAI
# from dotenv import load_dotenv

# # Load environment variables
# load_dotenv()

# # Create client using environment variable
# client = OpenAI()
# print("API KEY:", os.getenv("OPENAI_API_KEY"))
# def generate_answer(query: str, context_chunks: list[str]):

#     context = "\n\n".join(context_chunks)

#     prompt = f"""
# You are a legal and government scheme assistant.

# Answer the question ONLY using the provided context.
# If the answer is not in context, say "Information not found in documents."

# Context:
# {context}

# Question:
# {query}

# Answer clearly and concisely.
# """

#     response = client.chat.completions.create(
#         model="gpt-4o-mini",
#         messages=[
#             {"role": "system", "content": "You are a helpful legal assistant."},
#             {"role": "user", "content": prompt}
#         ],
#         temperature=0.2
#     )

#     return response.choices[0].message.content

#########################################################################################
# def generate_answer(query: str, context_chunks: list[str]):

#     context = "\n\n".join(context_chunks)

#     # Simple simulated response
#     return f"""
# [Simulated LLM Response]

# Based on retrieved documents:

# {context}

# User Question:
# {query}

# (This is a mock LLM response. Replace with OpenAI or Gemini API later.)
# """


##########################################################################################
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration

# 🔥 Load fine-tuned model once at startup
MODEL_PATH = "app/fine_tuning/fine_tuned_model"

tokenizer = T5Tokenizer.from_pretrained(MODEL_PATH)
model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH)

model.eval()


# ---------------------------------------------------
# Confidence Calculation
# ---------------------------------------------------
def compute_confidence(answer: str, context: str):
    answer_words = set(answer.lower().split())
    context_words = set(context.lower().split())

    if len(answer_words) == 0:
        return 0.0

    overlap = len(answer_words.intersection(context_words))
    return round(overlap / len(answer_words), 3)


# ---------------------------------------------------
# Answer Generation
# ---------------------------------------------------
def generate_answer(query: str, context_chunks: list[str], chat_history=None):

    context = "\n\n".join(context_chunks)

    # Include last few chat turns (optional memory)
    history_text = ""
    if chat_history:
        for msg in chat_history[-4:]:
            history_text += f"{msg['role'].upper()}: {msg['content']}\n"

    prompt = f"""
Chat History:
{history_text}

Instruction: {query}

Context:
{context}

Answer:
"""

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=256,
            num_beams=4
        )

    decoded_answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

    confidence = compute_confidence(decoded_answer, context)

    return {
        "text": decoded_answer.strip(),
        "confidence": confidence
    }