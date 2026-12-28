import glob
import os
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load API key
load_dotenv()
client = OpenAI(
    base_url="https://openrouter.ai" + "/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

def chunk_text(text, size=600, overlap=100):
    """Split long text into overlapping chunks so sentences aren't cut off."""
    words = text.split()
    cleaned = " ".join(words)
    result = []
    start = 0
    while start < len(cleaned):
        end = start + size
        result.append(cleaned[start:end])
        start += size - overlap
    return result

# 2. Load and chunk all .pdf, .txt, and .md files in notes/
chunks = []
sources = []

for filepath in glob.glob("notes/*.*"):
    filename = os.path.basename(filepath)
    if filepath.lower().endswith(".pdf"):
        reader = PdfReader(filepath)
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            for piece in chunk_text(page_text):
                chunks.append(piece)
                sources.append(f"{filename} (Page {page_num})")
    elif filepath.lower().endswith((".txt", ".md")):
        with open(filepath, "r", encoding="utf-8") as f:
            paragraphs = [p.strip() for p in f.read().split("\n\n") if p.strip()]
            for p in paragraphs:
                chunks.append(p)
                sources.append(filename)

if not chunks:
    print("No documents found! Add .pdf, .txt, or .md files to the notes/ folder first.")
    exit()

# 3. Vectorize all chunks
vectorizer = TfidfVectorizer(stop_words="english")
chunk_vectors = vectorizer.fit_transform(chunks)

# 4. Pick an active free model
free_models = sorted([m.id for m in client.models.list().data if m.id.endswith(":free")])
chosen_model = "nvidia/nemotron-3.5-super-vl:free" if "nvidia/nemotron-3.5-super-vl:free" in free_models else (free_models[0] if free_models else "openrouter/free")

print(f"--- Loaded {len(chunks)} chunks from notes/ | Using {chosen_model} ---")
print("Ask questions about your PDFs & notes (or type 'quit' to exit)\n")

# 5. RAG Query Loop
while True:
    query = input("You: ")
    if query.strip().lower() in ("quit", "exit"):
        break

    # Retrieve top 3 most relevant chunks
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, chunk_vectors).flatten()
    top_indices = scores.argsort()[::-1][:3]

    retrieved_context = []
    cited_sources = []
    for idx in top_indices:
        if scores[idx] > 0.05:
            retrieved_context.append(f"[From {sources[idx]}]: {chunks[idx]}")
            if sources[idx] not in cited_sources:
                cited_sources.append(sources[idx])

    context_text = "\n\n".join(retrieved_context) if retrieved_context else "No matching context found."

    prompt = f"""Answer the user's question using ONLY the document excerpts provided below.
If the answer is not in the excerpts, say "I couldn't find that in your documents."

Document Excerpts:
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

    print(f"\n\n[Sources: {', '.join(cited_sources) or 'None'}]\n")
