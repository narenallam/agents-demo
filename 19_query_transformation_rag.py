"""
Query Transformation RAG

This demonstrates:
- Query rewriting for better retrieval
- Multi-query generation
- Query decomposition
- HyDE (Hypothetical Document Embeddings)
- Step-back prompting

Target Learning: Transform queries for better retrieval results
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain.vectorstores import Chroma
from langchain.schema import Document
from langchain.prompts import ChatPromptTemplate
from langchain.chains import LLMChain
from typing import List

load_dotenv()

DOCUMENTS = [
    "Python is a versatile programming language with applications in web development, data science, AI, automation, and more.",
    "Machine learning models require training data, feature engineering, model selection, and hyperparameter tuning.",
    "Deep neural networks consist of input layers, hidden layers with activation functions, and output layers.",
    "Natural language processing techniques include tokenization, named entity recognition, sentiment analysis, and text generation.",
    "Vector databases enable semantic search by storing and querying high-dimensional embeddings efficiently.",
    "The transformer architecture uses self-attention mechanisms to process sequences in parallel, improving training speed.",
    "Fine-tuning pre-trained models on domain-specific data can significantly improve performance on specialized tasks.",
    "RAG systems combine retrieval from knowledge bases with generation from language models for more accurate responses.",
    "Cross-encoder models provide more accurate relevance scoring than bi-encoders but are computationally expensive.",
    "Prompt engineering involves crafting inputs to guide language models toward desired outputs effectively.",
]


def setup_vectorstore():
    """Setup vector store"""
    documents = [Document(page_content=doc) for doc in DOCUMENTS]
    
    embeddings = OllamaEmbeddings(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="query_transform"
    )
    
    return vectorstore, embeddings


def demo_basic_query(vectorstore):
    """Demo 1: Basic query without transformation"""
    
    print("\n" + "="*80)
    print("DEMO 1: Basic Query (No Transformation)")
    print("="*80)
    
    query = "How do I train ML models?"
    print(f"\nOriginal query: {query}")
    
    results = vectorstore.similarity_search(query, k=3)
    
    print("\nRetrieved documents:")
    for i, doc in enumerate(results, 1):
        print(f"{i}. {doc.page_content}")


def demo_query_rewriting(vectorstore):
    """Demo 2: Query rewriting"""
    
    print("\n" + "="*80)
    print("DEMO 2: Query Rewriting")
    print("="*80)
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3
    )
    
    # Create query rewriter
    rewrite_prompt = ChatPromptTemplate.from_template("""
You are a query optimization expert. Rewrite the following query to be more specific 
and effective for semantic search. Add relevant technical terms and context.

Original query: {query}

Rewritten query:""")
    
    original_query = "How do I train ML models?"
    print(f"\nOriginal query: {original_query}")
    
    # Rewrite query
    rewrite_chain = LLMChain(llm=llm, prompt=rewrite_prompt)
    rewritten = rewrite_chain.run(query=original_query)
    
    print(f"Rewritten query: {rewritten}")
    
    # Search with rewritten query
    results = vectorstore.similarity_search(rewritten, k=3)
    
    print("\nRetrieved documents:")
    for i, doc in enumerate(results, 1):
        print(f"{i}. {doc.page_content}")


def demo_multi_query(vectorstore):
    """Demo 3: Multi-query generation"""
    
    print("\n" + "="*80)
    print("DEMO 3: Multi-Query Generation")
    print("="*80)
    print("Generate multiple perspectives of the same question")
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.7
    )
    
    multi_query_prompt = ChatPromptTemplate.from_template("""
You are an AI assistant helping to generate diverse search queries. 
Generate 3 different versions of the following question to retrieve relevant documents from a vector database.
Each version should approach the topic from a different angle.

Original question: {question}

Alternative questions (one per line):""")
    
    original_query = "What is deep learning?"
    print(f"\nOriginal query: {original_query}")
    
    # Generate multiple queries
    chain = LLMChain(llm=llm, prompt=multi_query_prompt)
    response = chain.run(question=original_query)
    
    # Parse queries
    queries = [q.strip() for q in response.split('\n') if q.strip() and not q.strip().startswith('#')]
    queries = [original_query] + queries[:3]
    
    print("\nGenerated queries:")
    for i, q in enumerate(queries, 1):
        print(f"{i}. {q}")
    
    # Retrieve for each query and combine
    all_docs = []
    seen_content = set()
    
    for query in queries:
        results = vectorstore.similarity_search(query, k=2)
        for doc in results:
            if doc.page_content not in seen_content:
                all_docs.append(doc)
                seen_content.add(doc.page_content)
    
    print(f"\nCombined unique documents ({len(all_docs)}):")
    for i, doc in enumerate(all_docs[:5], 1):
        print(f"{i}. {doc.page_content[:100]}...")


def demo_query_decomposition(vectorstore):
    """Demo 4: Query decomposition"""
    
    print("\n" + "="*80)
    print("DEMO 4: Query Decomposition")
    print("="*80)
    print("Break complex queries into simpler sub-queries")
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3
    )
    
    decompose_prompt = ChatPromptTemplate.from_template("""
Break down the following complex question into 2-3 simpler sub-questions that can be 
answered independently. Each sub-question should address one aspect of the main question.

Complex question: {question}

Sub-questions (one per line):""")
    
    complex_query = "How do transformers improve NLP and what are their training requirements?"
    print(f"\nComplex query: {complex_query}")
    
    # Decompose query
    chain = LLMChain(llm=llm, prompt=decompose_prompt)
    response = chain.run(question=complex_query)
    
    sub_queries = [q.strip() for q in response.split('\n') if q.strip() and not q.strip().startswith('#')]
    sub_queries = sub_queries[:3]
    
    print("\nSub-queries:")
    for i, q in enumerate(sub_queries, 1):
        print(f"{i}. {q}")
    
    # Retrieve for each sub-query
    print("\nRetrieved documents per sub-query:")
    for i, sub_query in enumerate(sub_queries, 1):
        results = vectorstore.similarity_search(sub_query, k=2)
        print(f"\nSub-query {i}: {sub_query}")
        for j, doc in enumerate(results, 1):
            print(f"  {j}. {doc.page_content[:80]}...")


def demo_hyde(vectorstore, embeddings):
    """Demo 5: HyDE (Hypothetical Document Embeddings)"""
    
    print("\n" + "="*80)
    print("DEMO 5: HyDE (Hypothetical Document Embeddings)")
    print("="*80)
    print("Generate hypothetical answer, then search for similar documents")
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.5
    )
    
    hyde_prompt = ChatPromptTemplate.from_template("""
Write a detailed, informative answer to the following question. 
This answer will be used to find similar documents.

Question: {question}

Answer:""")
    
    query = "What are the key components of neural networks?"
    print(f"\nQuery: {query}")
    
    # Generate hypothetical document
    chain = LLMChain(llm=llm, prompt=hyde_prompt)
    hypothetical_doc = chain.run(question=query)
    
    print(f"\nHypothetical document:\n{hypothetical_doc[:200]}...")
    
    # Search using hypothetical document
    results = vectorstore.similarity_search(hypothetical_doc, k=3)
    
    print("\nRetrieved documents (using hypothetical embedding):")
    for i, doc in enumerate(results, 1):
        print(f"{i}. {doc.page_content}")


def demo_step_back_prompting(vectorstore):
    """Demo 6: Step-back prompting"""
    
    print("\n" + "="*80)
    print("DEMO 6: Step-Back Prompting")
    print("="*80)
    print("Generate broader question to retrieve more general context")
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3
    )
    
    step_back_prompt = ChatPromptTemplate.from_template("""
You are an expert at asking broader questions. Given a specific question, 
generate a more general question that would help understand the fundamentals.

Specific question: {question}

General question:""")
    
    specific_query = "How do I tune hyperparameters for random forests?"
    print(f"\nSpecific query: {specific_query}")
    
    # Generate step-back question
    chain = LLMChain(llm=llm, prompt=step_back_prompt)
    general_query = chain.run(question=specific_query)
    
    print(f"General (step-back) query: {general_query}")
    
    # Search with both queries
    specific_results = vectorstore.similarity_search(specific_query, k=2)
    general_results = vectorstore.similarity_search(general_query, k=2)
    
    print("\nResults from specific query:")
    for i, doc in enumerate(specific_results, 1):
        print(f"{i}. {doc.page_content[:80]}...")
    
    print("\nResults from general query:")
    for i, doc in enumerate(general_results, 1):
        print(f"{i}. {doc.page_content[:80]}...")


def main():
    """Main function"""
    
    print("="*80)
    print("QUERY TRANSFORMATION RAG")
    print("="*80)
    
    vectorstore, embeddings = setup_vectorstore()
    
    demo_basic_query(vectorstore)
    demo_query_rewriting(vectorstore)
    demo_multi_query(vectorstore)
    demo_query_decomposition(vectorstore)
    demo_hyde(vectorstore, embeddings)
    demo_step_back_prompting(vectorstore)
    
    print("\n" + "="*80)
    print("QUERY TRANSFORMATION TECHNIQUES SUMMARY")
    print("="*80)
    print("""
Query Transformation Strategies:

1. Query Rewriting
   - Make queries more specific
   - Add technical terms
   - Clarify intent
   Use when: Vague or colloquial queries

2. Multi-Query Generation
   - Generate multiple perspectives
   - Retrieve diverse results
   - Combine unique documents
   Use when: Want comprehensive coverage

3. Query Decomposition
   - Break complex queries into sub-queries
   - Answer parts independently
   - Combine results
   Use when: Multi-part questions

4. HyDE (Hypothetical Document Embeddings)
   - Generate hypothetical answer
   - Search for similar documents
   - Bridges lexical gap
   Use when: Query and docs use different vocabulary

5. Step-Back Prompting
   - Generate broader question
   - Retrieve general context first
   - Then answer specific question
   Use when: Need foundational understanding

6. Query Expansion
   - Add synonyms
   - Add related terms
   - Broaden search
   Use when: Narrow queries missing relevant docs

Best Practices:
✓ Combine multiple techniques
✓ A/B test different transformations
✓ Monitor retrieval quality
✓ Balance precision and recall
✓ Consider computational cost

Results Improvement:
- Rewriting: +10-20% relevance
- Multi-query: +15-25% recall
- HyDE: +20-30% for technical queries
- Step-back: +15-20% for complex questions
    """)
    print("="*80)


if __name__ == "__main__":
    main()

