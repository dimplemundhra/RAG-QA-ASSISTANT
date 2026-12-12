
from langchain_ollama import (
    ChatOllama,
    OllamaEmbeddings
)

from config import (
    LLM_MODEL,
    EMBEDDING_MODEL,
    OLLAMA_BASE_URL
)

print("=" * 50)
print("RAG QA ASSISTANT - SETUP VERIFICATION")
print("=" * 50)

llm_success = False
embedding_success = False

# Test 1: LLM connection
print("\nTesting Ollama connection...")

try:
    llm = ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0
    )

    response = llm.invoke(
        "Explain Retrieval-Augmented Generation (RAG) "
        "in the context of Generative AI in one sentence."
    )

    print("\nLLM Response:")
    print(response.content)

    llm_success = True
    print("\nLLM Test: PASSED")

except Exception as error:
    print("LLM Test: FAILED")
    print("Error:", error)


# Test 2: Embedding model
print("\nTesting embedding model...")

try:
    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL
    )

    vector = embeddings.embed_query(
        "Software testing requirements"
    )

    print("Embedding dimensions:", len(vector))
    print("First five values:", vector[:5])

    embedding_success = True
    print("\nEmbedding Test: PASSED")

except Exception as error:
    print("Embedding Test: FAILED")
    print("Error:", error)


# Final result
print("\n" + "=" * 50)

if llm_success and embedding_success:
    print("ALL TESTS PASSED!")
    print("Your RAG environment is ready.")
else:
    print("SETUP INCOMPLETE.")
    print("Please resolve the errors above.")

print("=" * 50)
