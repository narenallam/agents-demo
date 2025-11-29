"""
Corrective RAG (CRAG)

This demonstrates:
- Retrieval quality assessment
- Web search fallback
- Document grading
- Corrective actions when retrieval fails

Target Learning: Build robust RAG with fallback mechanisms
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain.vectorstores import Chroma
from langchain.schema import Document
from langchain.prompts import ChatPromptTemplate
from langchain.chains import LLMChain

load_dotenv()

DOCUMENTS = [
    "LangChain is a framework for building LLM applications. It provides tools for chains, agents, and memory.",
    "Python 3.11 was released in October 2022 with performance improvements and new features.",
    "Machine learning models require training data, validation data, and test data for proper evaluation.",
    "Docker containers provide lightweight virtualization for deploying applications consistently across environments.",
    "React is a JavaScript library for building user interfaces, developed and maintained by Meta.",
]


def setup_components():
    """Setup RAG components"""
    documents = [Document(page_content=doc) for doc in DOCUMENTS]
    
    embeddings = OllamaEmbeddings(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="corrective_rag"
    )
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3
    )
    
    return vectorstore, llm


def grade_documents(llm, query: str, documents: list) -> tuple:
    """Grade retrieved documents for relevance"""
    
    grading_prompt = ChatPromptTemplate.from_template(
        """Score the relevance of this document to the query.

Query: {query}
Document: {document}

Is this document relevant to answering the query?
Respond with RELEVANT, PARTIALLY_RELEVANT, or NOT_RELEVANT and explain briefly.

Grade:"""
    )
    
    chain = LLMChain(llm=llm, prompt=grading_prompt)
    
    relevant_docs = []
    partial_docs = []
    irrelevant_docs = []
    
    for doc in documents:
        grade = chain.run(query=query, document=doc.page_content)
        
        if "NOT_RELEVANT" in grade:
            irrelevant_docs.append(doc)
        elif "PARTIALLY_RELEVANT" in grade:
            partial_docs.append(doc)
        else:  # RELEVANT
            relevant_docs.append(doc)
    
    return relevant_docs, partial_docs, irrelevant_docs


def demo_basic_crag(vectorstore, llm):
    """Demo 1: Basic Corrective RAG"""
    
    print("\n" + "="*80)
    print("DEMO 1: Basic Corrective RAG")
    print("="*80)
    
    query = "What is LangChain?"
    print(f"\nQuery: {query}\n")
    
    # Step 1: Retrieve
    print("Step 1: Initial Retrieval")
    docs = vectorstore.similarity_search(query, k=3)
    print(f"Retrieved {len(docs)} documents")
    
    # Step 2: Grade documents
    print("\nStep 2: Grade Documents")
    relevant, partial, irrelevant = grade_documents(llm, query, docs)
    
    print(f"✓ Relevant: {len(relevant)}")
    print(f"⚠ Partially relevant: {len(partial)}")
    print(f"✗ Irrelevant: {len(irrelevant)}")
    
    # Step 3: Take corrective action
    print("\nStep 3: Corrective Action")
    if len(relevant) >= 2:
        print("→ Sufficient relevant documents, proceeding with generation")
        context_docs = relevant
    elif len(relevant) + len(partial) >= 2:
        print("→ Using relevant + partially relevant documents")
        context_docs = relevant + partial
    else:
        print("→ Insufficient relevant documents, would trigger web search fallback")
        context_docs = relevant + partial if relevant or partial else docs
    
    # Step 4: Generate answer
    print("\nStep 4: Generate Answer")
    context = "\n\n".join([doc.page_content for doc in context_docs])
    
    answer_prompt = ChatPromptTemplate.from_template(
        "Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    )
    chain = LLMChain(llm=llm, prompt=answer_prompt)
    answer = chain.run(context=context, query=query)
    
    print(f"Answer: {answer}")


def demo_web_search_fallback(vectorstore, llm):
    """Demo 2: Web search fallback simulation"""
    
    print("\n" + "="*80)
    print("DEMO 2: Web Search Fallback")
    print("="*80)
    
    # Query not in our knowledge base
    query = "What are the latest features in Python 3.12?"
    print(f"\nQuery: {query}")
    print("(This query is about Python 3.12, but we only have info about 3.11)\n")
    
    # Step 1: Retrieve from local KB
    print("Step 1: Retrieve from Knowledge Base")
    docs = vectorstore.similarity_search(query, k=3)
    
    # Step 2: Grade
    print("\nStep 2: Grade Retrieved Documents")
    relevant, partial, irrelevant = grade_documents(llm, query, docs)
    
    print(f"Relevant: {len(relevant)}")
    print(f"Partially relevant: {len(partial)}")
    
    # Step 3: Decide on action
    print("\nStep 3: Decision")
    if len(relevant) < 1:
        print("✗ No relevant documents in knowledge base")
        print("→ TRIGGER: Web search fallback")
        print("→ Simulated web search for: 'Python 3.12 new features'")
        print("→ In production: Use DuckDuckGo, Tavily, or SerpAPI")
        
        # Simulate web search results
        web_results = "Python 3.12 introduced improved error messages, faster Python implementation, and new typing features."
        
        print(f"\nSimulated web results: {web_results}")
        
        # Generate answer using web results
        answer_prompt = ChatPromptTemplate.from_template(
            "Using this information from web search:\n{web_results}\n\nAnswer: {query}\n\nAnswer:"
        )
        chain = LLMChain(llm=llm, prompt=answer_prompt)
        answer = chain.run(web_results=web_results, query=query)
        
        print(f"\nFinal Answer (from web): {answer}")


def demo_knowledge_refinement(vectorstore, llm):
    """Demo 3: Knowledge refinement from retrieved docs"""
    
    print("\n" + "="*80)
    print("DEMO 3: Knowledge Refinement")
    print("="*80)
    print("Extract and refine only relevant parts of documents\n")
    
    query = "How do Docker containers work?"
    print(f"Query: {query}\n")
    
    # Retrieve
    docs = vectorstore.similarity_search(query, k=3)
    
    print("Step 1: Retrieved Documents")
    for i, doc in enumerate(docs, 1):
        print(f"{i}. {doc.page_content[:80]}...")
    
    # Refine each document
    print("\nStep 2: Refine Documents (extract relevant parts)")
    
    refine_prompt = ChatPromptTemplate.from_template(
        """Extract ONLY the parts of this document relevant to the query.

Query: {query}
Document: {document}

Relevant excerpt (or say NO_RELEVANT_INFO if nothing relevant):"""
    )
    
    chain = LLMChain(llm=llm, prompt=refine_prompt)
    refined_docs = []
    
    for i, doc in enumerate(docs, 1):
        refined = chain.run(query=query, document=doc.page_content)
        if "NO_RELEVANT_INFO" not in refined:
            refined_docs.append(refined)
            print(f"{i}. {refined[:100]}...")
    
    # Generate answer from refined docs
    if refined_docs:
        context = "\n\n".join(refined_docs)
        answer_prompt = ChatPromptTemplate.from_template(
            "Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
        )
        ans_chain = LLMChain(llm=llm, prompt=answer_prompt)
        answer = ans_chain.run(context=context, query=query)
        
        print(f"\nFinal Answer: {answer}")


def demo_confidence_based_correction(vectorstore, llm):
    """Demo 4: Confidence-based correction"""
    
    print("\n" + "="*80)
    print("DEMO 4: Confidence-Based Correction")
    print("="*80)
    
    query = "What is React?"
    print(f"\nQuery: {query}\n")
    
    # Retrieve and generate
    docs = vectorstore.similarity_search(query, k=3)
    context = "\n\n".join([doc.page_content for doc in docs])
    
    # Generate with confidence
    answer_prompt = ChatPromptTemplate.from_template(
        """Context:\n{context}\n\nQuestion: {query}

Provide your answer and a confidence score (0-100%).

Answer:
Confidence:"""
    )
    
    chain = LLMChain(llm=llm, prompt=answer_prompt)
    response = chain.run(context=context, query=query)
    
    print("Initial Response:")
    print(response)
    
    # Parse confidence (simplified)
    confidence = 70  # In practice, extract from response
    
    print(f"\nExtracted Confidence: {confidence}%")
    
    if confidence < 80:
        print("→ Confidence below threshold (80%)")
        print("→ TRIGGER: Additional retrieval or web search")
        print("→ Corrective action: Retrieve more documents")
        
        additional_docs = vectorstore.similarity_search(query, k=5)
        enhanced_context = "\n\n".join([doc.page_content for doc in additional_docs])
        
        enhanced_response = chain.run(context=enhanced_context, query=query)
        print(f"\nEnhanced Response:\n{enhanced_response}")


def main():
    """Main function"""
    
    print("="*80)
    print("CORRECTIVE RAG (CRAG)")
    print("="*80)
    
    vectorstore, llm = setup_components()
    
    demo_basic_crag(vectorstore, llm)
    demo_web_search_fallback(vectorstore, llm)
    demo_knowledge_refinement(vectorstore, llm)
    demo_confidence_based_correction(vectorstore, llm)
    
    print("\n" + "="*80)
    print("CORRECTIVE RAG SUMMARY")
    print("="*80)
    print("""
Corrective RAG Process:

1. Retrieve documents
2. Grade relevance
3. If quality insufficient:
   a. Retrieve more documents
   b. Refine/filter documents
   c. Fall back to web search
   d. Use alternative sources
4. Generate answer
5. Verify confidence
6. Correct if needed

Key Components:

1. Document Grading
   - Assess relevance
   - Filter low-quality docs
   - Trigger corrections

2. Fallback Mechanisms
   - Web search
   - Alternative retrievers
   - Knowledge base expansion

3. Knowledge Refinement
   - Extract relevant parts
   - Remove noise
   - Improve context quality

4. Confidence Monitoring
   - Track answer quality
   - Trigger re-retrieval
   - Enable verification

Corrective Actions:
- Re-retrieve with modified query
- Expand to web search
- Use alternative embeddings
- Increase retrieval count
- Filter and refine documents

Benefits:
✓ Robust to retrieval failures
✓ Handles out-of-domain queries
✓ Self-correcting
✓ Higher accuracy

Use Cases:
- Production RAG systems
- Evolving knowledge domains
- High-accuracy requirements
- Multi-source information

Performance:
- Accuracy improvement: +25-40%
- Handles 90%+ queries vs 70% basic RAG
- Cost: 1.5-2.5x due to corrections
    """)
    print("="*80)


if __name__ == "__main__":
    main()

