"""
Naive RAG Implementation

This demonstrates the simplest form of RAG:
- Load documents
- Split into chunks
- Embed and store
- Retrieve and generate

Target Learning: Understand basic RAG workflow
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.schema import Document
from langchain.chains import RetrievalQA

load_dotenv()

# Sample knowledge base
DOCUMENTS = [
    """
    Python is a high-level, interpreted programming language created by Guido van Rossum.
    First released in 1991, Python emphasizes code readability with its notable use of
    significant indentation. It supports multiple programming paradigms including procedural,
    object-oriented, and functional programming.
    """,
    """
    Machine Learning is a subset of artificial intelligence that focuses on building systems
    that learn from data. Common algorithms include linear regression, decision trees, random
    forests, support vector machines, and neural networks. It's widely used in recommendation
    systems, image recognition, and natural language processing.
    """,
    """
    LangChain is a framework for developing applications powered by language models. It provides
    abstractions for working with LLMs, tools for building chains and agents, and integrations
    with various data sources and APIs. LangChain makes it easier to build complex LLM applications.
    """,
    """
    Vector databases store high-dimensional vectors and enable similarity search. They're essential
    for RAG systems, recommendation engines, and semantic search. Popular options include Pinecone,
    Weaviate, Qdrant, and Chroma. They use algorithms like HNSW and IVF for efficient search.
    """,
    """
    Retrieval Augmented Generation (RAG) combines information retrieval with text generation.
    The process involves: 1) Retrieving relevant documents, 2) Augmenting the prompt with
    retrieved context, 3) Generating a response based on the context. This reduces hallucination
    and enables LLMs to access up-to-date information.
    """,
]


def create_naive_rag():
    """Create a naive RAG system"""
    
    print("="*80)
    print("NAIVE RAG IMPLEMENTATION")
    print("="*80)
    
    # Step 1: Load and prepare documents
    print("\n📚 Step 1: Loading documents...")
    documents = [Document(page_content=doc.strip()) for doc in DOCUMENTS]
    print(f"   Loaded {len(documents)} documents")
    
    # Step 2: Split documents
    print("\n✂️  Step 2: Splitting documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        length_function=len,
    )
    splits = text_splitter.split_documents(documents)
    print(f"   Created {len(splits)} chunks")
    
    # Step 3: Create embeddings and vector store
    print("\n🔢 Step 3: Creating embeddings...")
    embeddings = OllamaEmbeddings(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        collection_name="naive_rag"
    )
    print("   ✓ Vector store created")
    
    # Step 4: Create retriever
    print("\n🔍 Step 4: Creating retriever...")
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}  # Retrieve top 3 most similar chunks
    )
    print("   ✓ Retriever ready")
    
    # Step 5: Create LLM
    print("\n🤖 Step 5: Initializing LLM...")
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3
    )
    print("   ✓ LLM ready")
    
    # Step 6: Create RAG chain
    print("\n⛓️  Step 6: Creating RAG chain...")
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",  # Simple: stuff all retrieved docs into prompt
        retriever=retriever,
        return_source_documents=True,
        verbose=False
    )
    print("   ✓ RAG chain ready")
    
    return qa_chain, vectorstore


def test_naive_rag(qa_chain):
    """Test the naive RAG system"""
    
    print("\n" + "="*80)
    print("TESTING NAIVE RAG")
    print("="*80)
    
    queries = [
        "What is Python?",
        "How does RAG work?",
        "What are vector databases used for?",
        "Tell me about machine learning algorithms",
        "What is LangChain?"
    ]
    
    for i, query in enumerate(queries, 1):
        print(f"\n{'─'*80}")
        print(f"Query {i}: {query}")
        print("─"*80)
        
        result = qa_chain.invoke({"query": query})
        
        print(f"\n💡 Answer:\n{result['result']}")
        
        print(f"\n📄 Sources ({len(result['source_documents'])}):")
        for j, doc in enumerate(result['source_documents'], 1):
            preview = doc.page_content[:100].replace('\n', ' ')
            print(f"   {j}. {preview}...")
        print()


def analyze_retrieval(vectorstore, query):
    """Analyze what gets retrieved"""
    
    print("\n" + "="*80)
    print("RETRIEVAL ANALYSIS")
    print("="*80)
    
    print(f"\nQuery: {query}")
    print("\nRetrieved Documents with Scores:")
    
    # Get documents with similarity scores
    docs_with_scores = vectorstore.similarity_search_with_score(query, k=5)
    
    for i, (doc, score) in enumerate(docs_with_scores, 1):
        print(f"\n{i}. Similarity Score: {score:.4f}")
        print(f"   Content: {doc.page_content[:150]}...")


def main():
    """Main function"""
    
    # Create RAG system
    qa_chain, vectorstore = create_naive_rag()
    
    # Test it
    test_naive_rag(qa_chain)
    
    # Analyze retrieval
    analyze_retrieval(vectorstore, "What is machine learning?")
    
    print("\n" + "="*80)
    print("NAIVE RAG SUMMARY")
    print("="*80)
    print("""
Naive RAG Process:
1. Load documents
2. Split into chunks
3. Create embeddings
4. Store in vector database
5. For query:
   a. Embed query
   b. Find similar chunks
   c. Pass chunks + query to LLM
   d. Generate answer

Advantages:
✓ Simple to implement
✓ Works for basic use cases
✓ Fast setup

Limitations:
✗ No query understanding
✗ Fixed chunk size may break context
✗ No re-ranking
✗ No metadata filtering
✗ Simple similarity may miss relevant docs

Next: See advanced RAG examples for improvements!
    """)
    print("="*80)


if __name__ == "__main__":
    main()

