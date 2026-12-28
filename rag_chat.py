import glob
import os
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load API key
load_dotenv()
client = OpenAI(
    base_url="https://openrouter.ai" + "/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# 2. Load and chunk all .txt and .md files in the notes/ folder
chunks = []
sources = []
for filepath in glob.glob("notes/*.*"):
    if filepath.endswith((".txt", ".md")):
        with open(filepath, "r", encoding="utf-8") as f:
            paragraphs = [p.strip() for p in f.read().split("\n\n") if p.strip()]
            for p in paragraphs:
                chunks.append(p)
                sources.append(os.path.basename(filepath))

if not chunks:
    print("No notes found! Add .txt or .md files to the notes/ folder first.")
    exit()

# 3. Vectorize your notes so we can search them mathematically
vectorizer = TfidfVectorizer(stop_words="english")
chunk_vectors = vectorizer.fit_transform(chunks)

# 4. Pick an active free model
free_models = sorted([m.id for m in client.models.list().data if m.id.endswith(":free")])
chosen_model = "nvidia/nemotron-3.5-super-vl:free" if "nvidia/nemotron-3.5-super-vl:free" in free_models else (free_models[0] if free_models else "openrouter/free")

print(f"--- Loaded {len(chunks)} note chunks | Using {chosen_model} ---")
print("Ask questions about your notes (or type 'quit' to exit)\n")

# 5. RAG Query Loop
while True:
    query = input("You: ")
    if query.strip().lower() in ("quit", "exit"):
        break

    # Retrieve top 2 most relevant note chunks
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, chunk_vectors).flatten()
    top_indices = scores.argsort()[::-1][:2]

    retrieved_context = []
    for idx in top_indices:
        if scores[idx] > 0.05:
            retrieved_context.append(f"[From {sources[idx]}]: {chunks[idx]}")

    context_text = "\n\n".join(retrieved_context) if retrieved_context else "No matching notes found."

    # Build the grounded prompt
    prompt = f"""Answer the user's question using ONLY the study notes provided below. 
If the answer is not in the notes, say "I couldn't find that in your notes."

Study Notes:
{context_text}

Question: {query}"""

    print("AI: ", end="", flush=True)
    stream = client.chat.completions.create(
        model=chosen_model,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
    )

    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)

    print(f"\n\n[Sources checked: {', '.join(set(sources[i] for i in top_indices if scores[i] > 0.05)) or 'None'}]\n")
