"""
Hybrid Search RAG

Combines:
- Dense retrieval (vector embeddings)
- Sparse retrieval (BM25/keyword search)
- Hybrid scoring for best results

Target Learning: Understand hybrid search for better retrieval
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain.vectorstores import Chroma
from langchain.schema import Document
from langchain.retrievers import BM25Retriever, EnsembleRetriever
from langchain.chains import RetrievalQA

load_dotenv()

DOCUMENTS = [
    "The Python programming language was created by Guido van Rossum and first released in 1991. Python emphasizes code readability and simplicity.",
    "JavaScript is a high-level programming language commonly used for web development. It was created by Brendan Eich in 1995.",
    "Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed.",
    "Deep learning uses neural networks with multiple layers to progressively extract higher-level features from raw input.",
    "Natural language processing (NLP) is a field of AI that gives machines the ability to read, understand and derive meaning from human languages.",
    "Computer vision is an interdisciplinary field that deals with how computers can gain high-level understanding from digital images or videos.",
    "Reinforcement learning is an area of machine learning where an agent learns to make decisions by performing actions and seeing results.",
    "The transformer architecture revolutionized NLP by using self-attention mechanisms to process sequential data in parallel.",
    "GPT (Generative Pre-trained Transformer) models are autoregressive language models based on the transformer architecture.",
    "BERT (Bidirectional Encoder Representations from Transformers) uses masked language modeling for pre-training.",
]


def demo_dense_retrieval():
    """Demo 1: Pure dense (vector) retrieval"""
    
    print("\n" + "="*80)
    print("DEMO 1: Dense Retrieval (Vector Search)")
    print("="*80)
    
    documents = [Document(page_content=doc) for doc in DOCUMENTS]
    
    embeddings = OllamaEmbeddings(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="dense_only"
    )
    
    query = "Tell me about transformer models"
    print(f"\nQuery: {query}")
    
    results = vectorstore.similarity_search(query, k=3)
    
    print("\nDense retrieval results (semantic similarity):")
    for i, doc in enumerate(results, 1):
        print(f"{i}. {doc.page_content}")


def demo_sparse_retrieval():
    """Demo 2: Pure sparse (keyword) retrieval"""
    
    print("\n" + "="*80)
    print("DEMO 2: Sparse Retrieval (BM25/Keyword)")
    print("="*80)
    
    documents = [Document(page_content=doc) for doc in DOCUMENTS]
    
    # BM25 retriever
    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = 3
    
    query = "transformer architecture"
    print(f"\nQuery: {query}")
    
    results = bm25_retriever.get_relevant_documents(query)
    
    print("\nSparse retrieval results (keyword matching):")
    for i, doc in enumerate(results, 1):
        print(f"{i}. {doc.page_content}")


def demo_hybrid_retrieval():
    """Demo 3: Hybrid retrieval (dense + sparse)"""
    
    print("\n" + "="*80)
    print("DEMO 3: Hybrid Retrieval (Dense + Sparse)")
    print("="*80)
    
    documents = [Document(page_content=doc) for doc in DOCUMENTS]
    
    # Dense retriever (vector)
    embeddings = OllamaEmbeddings(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="hybrid_dense"
    )
    
    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    # Sparse retriever (keyword)
    sparse_retriever = BM25Retriever.from_documents(documents)
    sparse_retriever.k = 3
    
    # Ensemble retriever combines both
    ensemble_retriever = EnsembleRetriever(
        retrievers=[dense_retriever, sparse_retriever],
        weights=[0.5, 0.5]  # Equal weight to both methods
    )
    
    query = "What is NLP?"
    print(f"\nQuery: {query}")
    
    results = ensemble_retriever.get_relevant_documents(query)
    
    print(f"\nHybrid retrieval results ({len(results)} documents):")
    for i, doc in enumerate(results[:5], 1):
        print(f"{i}. {doc.page_content}")


def demo_weighted_hybrid():
    """Demo 4: Weighted hybrid search"""
    
    print("\n" + "="*80)
    print("DEMO 4: Weighted Hybrid Search")
    print("="*80)
    print("Adjust weights to favor dense or sparse retrieval")
    
    documents = [Document(page_content=doc) for doc in DOCUMENTS]
    
    embeddings = OllamaEmbeddings(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="weighted_hybrid"
    )
    
    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    sparse_retriever = BM25Retriever.from_documents(documents)
    sparse_retriever.k = 4
    
    query = "programming language Python"
    
    # Test different weight configurations
    weight_configs = [
        ([0.7, 0.3], "Favor dense (70/30)"),
        ([0.5, 0.5], "Equal weights (50/50)"),
        ([0.3, 0.7], "Favor sparse (30/70)")
    ]
    
    print(f"\nQuery: {query}\n")
    
    for weights, description in weight_configs:
        ensemble = EnsembleRetriever(
            retrievers=[dense_retriever, sparse_retriever],
            weights=weights
        )
        
        results = ensemble.get_relevant_documents(query)
        
        print(f"{description}:")
        for i, doc in enumerate(results[:2], 1):
            print(f"  {i}. {doc.page_content[:80]}...")
        print()


def demo_hybrid_rag_qa():
    """Demo 5: Full RAG with hybrid search"""
    
    print("\n" + "="*80)
    print("DEMO 5: RAG Q&A with Hybrid Search")
    print("="*80)
    
    documents = [Document(page_content=doc) for doc in DOCUMENTS]
    
    # Setup retrievers
    embeddings = OllamaEmbeddings(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="hybrid_qa"
    )
    
    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    sparse_retriever = BM25Retriever.from_documents(documents)
    sparse_retriever.k = 3
    
    hybrid_retriever = EnsembleRetriever(
        retrievers=[dense_retriever, sparse_retriever],
        weights=[0.6, 0.4]  # Slightly favor semantic search
    )
    
    # Create LLM
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3
    )
    
    # Create QA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=hybrid_retriever,
        return_source_documents=True
    )
    
    queries = [
        "Who created Python?",
        "What is the transformer architecture?",
        "Explain deep learning"
    ]
    
    for query in queries:
        print(f"\n{'─'*80}")
        print(f"Query: {query}")
        print("─"*80)
        
        result = qa_chain.invoke({"query": query})
        
        print(f"\n💡 Answer: {result['result']}")
        print(f"\n📄 Retrieved {len(result['source_documents'])} sources")


def main():
    """Main function"""
    
    print("="*80)
    print("HYBRID SEARCH RAG")
    print("="*80)
    
    demo_dense_retrieval()
    demo_sparse_retrieval()
    demo_hybrid_retrieval()
    demo_weighted_hybrid()
    demo_hybrid_rag_qa()
    
    print("\n" + "="*80)
    print("HYBRID SEARCH SUMMARY")
    print("="*80)
    print("""
Dense vs Sparse Retrieval:

Dense (Vector/Semantic):
✓ Captures semantic meaning
✓ Works with synonyms
✓ Handles paraphrasing
✗ May miss exact keywords
✗ Computationally expensive

Sparse (Keyword/BM25):
✓ Fast and efficient
✓ Exact keyword matching
✓ Explainable results
✗ Misses semantic similarity
✗ Struggles with synonyms

Hybrid (Best of Both):
✓ Combines strengths
✓ Better recall and precision
✓ Robust to query variations
✓ Handles both semantic and lexical matches

When to Use:
- Dense only: Semantic understanding critical
- Sparse only: Exact term matching needed, speed critical
- Hybrid: Production systems, best quality

Weight Tuning:
- More dense (0.7/0.3): Conceptual questions
- Balanced (0.5/0.5): General purpose
- More sparse (0.3/0.7): Factual/keyword queries

Recommended: Start with 0.6/0.4 (favor dense), then tune
    """)
    print("="*80)


if __name__ == "__main__":
    main()

