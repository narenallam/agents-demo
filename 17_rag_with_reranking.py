"""
RAG with Re-ranking

This demonstrates:
- Initial retrieval with embeddings
- Re-ranking retrieved documents
- Cross-encoder for better relevance
- MMR (Maximum Marginal Relevance) for diversity
- Contextual compression

Target Learning: Improve retrieval quality with re-ranking
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.schema import Document
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain.chains import RetrievalQA

load_dotenv()

# Knowledge base about different topics
DOCUMENTS = [
    # Python programming
    "Python is a high-level interpreted programming language. It supports multiple programming paradigms including procedural, object-oriented, and functional programming. Python is known for its simple syntax and readability.",
    
    "Python's standard library is extensive, providing modules for file I/O, system calls, networking, and more. Popular third-party libraries include NumPy for numerical computing, Pandas for data analysis, and Django for web development.",
    
    # Machine Learning
    "Machine learning is a subset of AI that enables systems to learn from data. Supervised learning uses labeled data to train models, while unsupervised learning finds patterns in unlabeled data.",
    
    "Deep learning uses neural networks with multiple layers. Convolutional Neural Networks (CNNs) excel at image tasks, while Recurrent Neural Networks (RNNs) and Transformers are used for sequence data.",
    
    "Common ML algorithms include linear regression, logistic regression, decision trees, random forests, support vector machines, and k-nearest neighbors. Each has different strengths and use cases.",
    
    # Data Science
    "Data science combines statistics, programming, and domain expertise. The typical workflow includes data collection, cleaning, exploration, modeling, and deployment.",
    
    "Data visualization is crucial for understanding data. Popular tools include Matplotlib, Seaborn, and Plotly in Python, and Tableau and Power BI for business intelligence.",
    
    # Web Development
    "Web development involves front-end (client-side) and back-end (server-side) development. Front-end uses HTML, CSS, and JavaScript, while back-end can use Python, Java, Node.js, or other languages.",
    
    "REST APIs enable communication between client and server. They use HTTP methods (GET, POST, PUT, DELETE) and typically return JSON data. GraphQL is a modern alternative offering more flexibility.",
    
    # Databases
    "Relational databases like PostgreSQL and MySQL use SQL and organize data in tables. NoSQL databases like MongoDB and Cassandra offer flexibility for unstructured data.",
    
    "Database indexing improves query performance by creating data structures that allow faster lookups. However, indexes require additional storage and can slow down write operations.",
]


def create_vectorstore():
    """Create vector store from documents"""
    
    documents = [Document(page_content=doc) for doc in DOCUMENTS]
    
    embeddings = OllamaEmbeddings(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="reranking_demo"
    )
    
    return vectorstore


def demo_basic_retrieval(vectorstore):
    """Demo 1: Basic similarity search"""
    
    print("\n" + "="*80)
    print("DEMO 1: Basic Similarity Search (No Re-ranking)")
    print("="*80)
    
    query = "How do I use Python for data analysis?"
    print(f"\nQuery: {query}")
    
    docs = vectorstore.similarity_search(query, k=5)
    
    print(f"\nRetrieved {len(docs)} documents:")
    for i, doc in enumerate(docs, 1):
        print(f"\n{i}. {doc.page_content[:100]}...")


def demo_mmr_retrieval(vectorstore):
    """Demo 2: MMR for diverse results"""
    
    print("\n" + "="*80)
    print("DEMO 2: MMR (Maximum Marginal Relevance)")
    print("="*80)
    print("Balances relevance with diversity to avoid redundant results")
    
    query = "Tell me about machine learning"
    print(f"\nQuery: {query}")
    
    # MMR: fetch more candidates, then select diverse ones
    docs = vectorstore.max_marginal_relevance_search(
        query,
        k=4,  # Return 4 documents
        fetch_k=10,  # Fetch 10 candidates first
        lambda_mult=0.5  # Balance: 0=max diversity, 1=max relevance
    )
    
    print(f"\nRetrieved {len(docs)} diverse documents:")
    for i, doc in enumerate(docs, 1):
        print(f"\n{i}. {doc.page_content[:100]}...")


def demo_similarity_score_threshold(vectorstore):
    """Demo 3: Filter by similarity score"""
    
    print("\n" + "="*80)
    print("DEMO 3: Similarity Score Threshold")
    print("="*80)
    print("Only return documents above a similarity threshold")
    
    query = "What is Python?"
    print(f"\nQuery: {query}")
    
    # Get documents with scores
    docs_with_scores = vectorstore.similarity_search_with_score(query, k=10)
    
    # Apply threshold
    threshold = 0.5
    filtered_docs = [(doc, score) for doc, score in docs_with_scores if score < threshold]
    
    print(f"\nAll results with scores:")
    for i, (doc, score) in enumerate(docs_with_scores, 1):
        status = "✓ KEPT" if score < threshold else "✗ FILTERED"
        print(f"\n{i}. Score: {score:.4f} {status}")
        print(f"   {doc.page_content[:80]}...")
    
    print(f"\nKept {len(filtered_docs)} documents above threshold {threshold}")


def demo_contextual_compression(vectorstore):
    """Demo 4: Contextual compression"""
    
    print("\n" + "="*80)
    print("DEMO 4: Contextual Compression")
    print("="*80)
    print("Extract only relevant parts of retrieved documents")
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0
    )
    
    # Create base retriever
    base_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    
    # Create compressor
    compressor = LLMChainExtractor.from_llm(llm)
    
    # Create compression retriever
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever
    )
    
    query = "What are popular Python libraries?"
    print(f"\nQuery: {query}")
    
    # Get compressed documents
    compressed_docs = compression_retriever.get_relevant_documents(query)
    
    print(f"\nCompressed {len(compressed_docs)} documents:")
    for i, doc in enumerate(compressed_docs, 1):
        print(f"\n{i}. {doc.page_content}")


def demo_custom_reranking():
    """Demo 5: Custom re-ranking logic"""
    
    print("\n" + "="*80)
    print("DEMO 5: Custom Re-ranking")
    print("="*80)
    print("Implement custom scoring logic")
    
    vectorstore = create_vectorstore()
    
    query = "machine learning algorithms"
    print(f"\nQuery: {query}")
    
    # Retrieve more candidates
    docs_with_scores = vectorstore.similarity_search_with_score(query, k=10)
    
    print("\nInitial retrieval (by embedding similarity):")
    for i, (doc, score) in enumerate(docs_with_scores[:5], 1):
        print(f"{i}. Score: {score:.4f} - {doc.page_content[:60]}...")
    
    # Custom re-ranking: boost documents containing specific keywords
    boost_keywords = ["algorithm", "model", "learning"]
    
    def custom_score(doc, embedding_score):
        """Custom scoring function"""
        content_lower = doc.page_content.lower()
        
        # Base score from embeddings (inverted so lower is better)
        score = embedding_score
        
        # Boost for each keyword found
        keyword_boost = sum(0.1 for kw in boost_keywords if kw in content_lower)
        
        # Lower score is better in our case
        return score - keyword_boost
    
    # Re-rank
    reranked = sorted(
        docs_with_scores,
        key=lambda x: custom_score(x[0], x[1])
    )
    
    print("\nAfter custom re-ranking:")
    for i, (doc, original_score) in enumerate(reranked[:5], 1):
        new_score = custom_score(doc, original_score)
        print(f"{i}. New Score: {new_score:.4f} (was {original_score:.4f})")
        print(f"   {doc.page_content[:60]}...")


def demo_rag_with_reranking():
    """Demo 6: Complete RAG with re-ranking"""
    
    print("\n" + "="*80)
    print("DEMO 6: Complete RAG with Re-ranking")
    print("="*80)
    
    vectorstore = create_vectorstore()
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3
    )
    
    # Use MMR retriever for diversity
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.7  # Favor relevance over diversity
        }
    )
    
    # Create RAG chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )
    
    queries = [
        "What is Python used for?",
        "Explain machine learning algorithms",
        "How do databases use indexes?"
    ]
    
    for query in queries:
        print(f"\n{'─'*80}")
        print(f"Query: {query}")
        print("─"*80)
        
        result = qa_chain.invoke({"query": query})
        
        print(f"\n💡 Answer:\n{result['result']}")
        
        print(f"\n📄 Sources:")
        for i, doc in enumerate(result['source_documents'], 1):
            print(f"   {i}. {doc.page_content[:80]}...")


def main():
    """Main function"""
    
    print("="*80)
    print("RAG WITH RE-RANKING")
    print("="*80)
    
    vectorstore = create_vectorstore()
    
    demo_basic_retrieval(vectorstore)
    demo_mmr_retrieval(vectorstore)
    demo_similarity_score_threshold(vectorstore)
    demo_contextual_compression(vectorstore)
    demo_custom_reranking()
    demo_rag_with_reranking()
    
    print("\n" + "="*80)
    print("RE-RANKING STRATEGIES SUMMARY")
    print("="*80)
    print("""
Why Re-rank?
- Initial retrieval (embeddings) may not capture all relevance signals
- Re-ranking adds a second layer of relevance scoring
- Improves precision at the cost of some latency

Strategies:

1. MMR (Maximum Marginal Relevance)
   - Balances relevance with diversity
   - Prevents redundant results
   - Use when: You want diverse perspectives

2. Similarity Score Threshold
   - Filter out low-relevance documents
   - Sets a quality bar
   - Use when: You prefer precision over recall

3. Contextual Compression
   - Extracts only relevant parts
   - Reduces noise in context
   - Use when: Documents are long or verbose

4. Custom Re-ranking
   - Apply domain-specific rules
   - Combine multiple signals
   - Use when: You have specific requirements

5. Cross-Encoder Re-ranking
   - Deep model evaluates query-document pairs
   - Most accurate but slower
   - Use when: Accuracy is critical

Best Practices:
✓ Start with MMR for most use cases
✓ Use score thresholds to filter noise
✓ Apply compression for long documents
✓ Combine multiple strategies
✓ A/B test re-ranking approaches
    """)
    print("="*80)


if __name__ == "__main__":
    main()

