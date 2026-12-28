import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. Load API key with split URL so nothing gets stripped
load_dotenv()
client = OpenAI(
    base_url="https://openrouter.ai" + "/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# 2. Fetch ALL live :free models from OpenRouter
print("Fetching all available free models from OpenRouter...\n")
free_models = sorted([m.id for m in client.models.list().data if m.id.endswith(":free")])

if not free_models:
    print("No :free models listed right now—defaulting to openrouter/free.")
    chosen_model = "openrouter/free"
else:
    for idx, model_id in enumerate(free_models, start=1):
        print(f"{idx:>2}. {model_id}")

    choice = input(f"\nPick a model number (1-{len(free_models)}, or press Enter for 1): ").strip()
    selected_idx = int(choice) - 1 if choice.isdigit() and 1 <= int(choice) <= len(free_models) else 0
    chosen_model = free_models[selected_idx]

# 3. Set up conversation memory
messages = [
    {
        "role": "system",
        "content": "You are a sharp, encouraging AI engineering tutor helping a 17-year-old developer. Keep answers clear, practical, and concise.",
    }
]

print(f"\n--- Chatting with {chosen_model} (type 'quit' to exit) ---\n")

# 4. Streaming chat loop
while True:
    user_input = input("You: ")
    if user_input.strip().lower() in ("quit", "exit"):
        break

    messages.append({"role": "user", "content": user_input})
    print("AI: ", end="", flush=True)

    try:
        stream = client.chat.completions.create(
            model=chosen_model,
            messages=messages,
            stream=True,
        )

        full_reply = ""
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                delta = chunk.choices[0].delta.content
                print(delta, end="", flush=True)
                full_reply += delta

        print("\n")
        messages.append({"role": "assistant", "content": full_reply})
    except Exception as e:
        print(f"\n[Model busy or unavailable: {e}]\nTry restarting and picking a different number!\n")
        messages.pop()
