from transformers import pipeline

bot = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct")

q = input("Ask a question: ")
reply = bot([{"role": "user", "content": q}], max_new_tokens=200)
print("AI:", reply[0]["generated_text"][-1]["content"])
