import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. Load your secret API key from .env
load_dotenv()
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# 2. Give the AI a personality and memory list
messages = [
    {
        "role": "system",
        "content": "You are a sharp, encouraging AI engineering tutor helping a 17-year-old developer. Keep answers clear, practical, and concise.",
    }
]

print("--- AI Study Assistant Ready (type 'quit' to exit) ---\n")

# 3. Chat loop with live token streaming
while True:
    user_input = input("You: ")
    if user_input.strip().lower() in ("quit", "exit"):
        break

    messages.append({"role": "user", "content": user_input})
    print("AI: ", end="", flush=True)

    stream = client.chat.completions.create(
        model="meta-llama/llama-3.3-70b-instruct:free",
        messages=messages,
        stream=True,
    )

    full_reply = ""
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)
            full_reply += delta

    print("\n")
    messages.append({"role": "assistant", "content": full_reply})
