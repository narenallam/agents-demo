"""
RAG (Retrieval Augmented Generation) Agent

This demonstrates:
- Document loading and splitting
- Vector store creation
- Similarity search
- RAG chain for question answering
- Agent with RAG tool
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.tools import tool
from langchain.agents import AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from langchain.schema import Document

# Load environment variables
load_dotenv()


# Sample documents for our knowledge base
SAMPLE_DOCUMENTS = [
    """
    LangChain is a framework for developing applications powered by language models. 
    It provides tools for chains, agents, and memory management. LangChain supports 
    multiple LLM providers including OpenAI, Anthropic, and local models via Ollama.
    """,
    """
    LangGraph is a library for building stateful, multi-actor applications with LLMs. 
    It extends LangChain Expression Language with the ability to coordinate multiple chains 
    (or actors) across multiple steps of computation in a cyclic manner.
    """,
    """
    ReAct (Reasoning and Acting) is an agent pattern that combines reasoning traces and 
    task-specific actions in an interleaved manner. The agent generates reasoning traces 
    to help induce, track, and update action plans, and execute actions.
    """,
    """
    Prompt engineering is the practice of designing effective prompts to get better responses 
    from language models. Techniques include few-shot learning, chain-of-thought prompting, 
    and prompt templating.
    """,
    """
    Vector databases store embeddings (numerical representations) of text. They enable 
    similarity search, where you can find documents similar to a query. Popular vector 
    databases include Chroma, Pinecone, and Weaviate.
    """,
    """
    Embeddings are dense vector representations of text that capture semantic meaning.
    Similar texts have similar embeddings. They're used for semantic search, clustering,
    and as features for machine learning models.
    """,
]


def create_vector_store():
    """Create a vector store from sample documents"""
    print("\n📚 Creating vector store from documents...")
    
    # Create documents
    documents = [Document(page_content=doc.strip()) for doc in SAMPLE_DOCUMENTS]
    
    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=50,
        length_function=len
    )
    
    splits = text_splitter.split_documents(documents)
    print(f"   Split into {len(splits)} chunks")
    
    # Create embeddings
    embeddings = OllamaEmbeddings(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    
    # Create vector store
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        collection_name="langchain_docs"
    )
    
    print("   ✓ Vector store created\n")
    return vectorstore


def demo_similarity_search(vectorstore):
    """Demo 1: Simple similarity search"""
    print("="*80)
    print("DEMO 1: Similarity Search")
    print("="*80)
    
    query = "What is LangChain?"
    print(f"Query: {query}\n")
    
    # Search for similar documents
    docs = vectorstore.similarity_search(query, k=2)
    
    print(f"Found {len(docs)} relevant documents:")
    for i, doc in enumerate(docs, 1):
        print(f"\n{i}. {doc.page_content[:150]}...")
    print()


def demo_rag_chain(vectorstore):
    """Demo 2: RAG Chain for Q&A"""
    print("\n" + "="*80)
    print("DEMO 2: RAG Chain (Retrieval + Generation)")
    print("="*80)
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3
    )
    
    # Create RAG chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",  # "stuff" means put all docs in one prompt
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True,
        verbose=False
    )
    
    queries = [
        "What is LangGraph used for?",
        "Explain the ReAct pattern",
        "What are embeddings?"
    ]
    
    for query in queries:
        print(f"\nQuery: {query}")
        print("-" * 80)
        
        result = qa_chain.invoke({"query": query})
        
        print(f"Answer: {result['result']}")
        print(f"\nSources ({len(result['source_documents'])} documents):")
        for i, doc in enumerate(result['source_documents'], 1):
            print(f"  {i}. {doc.page_content[:100]}...")
        print()


def demo_rag_agent(vectorstore):
    """Demo 3: Agent with RAG Tool"""
    print("\n" + "="*80)
    print("DEMO 3: Agent with RAG Tool")
    print("="*80)
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3
    )
    
    # Create RAG tool
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    
    @tool
    def search_knowledge_base(query: str) -> str:
        """Search the knowledge base for information about LangChain, LangGraph, and AI concepts"""
        docs = retriever.get_relevant_documents(query)
        if not docs:
            return "No relevant information found."
        
        # Combine document contents
        context = "\n\n".join([doc.page_content for doc in docs])
        return f"Relevant information:\n{context}"
    
    @tool
    def calculator(expression: str) -> str:
        """Calculate a mathematical expression"""
        try:
            result = eval(expression)
            return f"Result: {result}"
        except Exception as e:
            return f"Error: {str(e)}"
    
    tools = [search_knowledge_base, calculator]
    
    # Create agent
    prompt = PromptTemplate.from_template("""Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}""")
    
    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=False, handle_parsing_errors=True)
    
    # Test queries
    queries = [
        "What is LangChain and what is 10 * 25?",
        "Search for information about vector databases",
        "What are the benefits of prompt engineering?"
    ]
    
    for query in queries:
        print(f"\nQuery: {query}")
        print("-" * 80)
        
        result = agent_executor.invoke({"input": query})
        print(f"Answer: {result['output']}\n")


def demo_advanced_retrieval(vectorstore):
    """Demo 4: Advanced Retrieval Techniques"""
    print("\n" + "="*80)
    print("DEMO 4: Advanced Retrieval (MMR, Score Threshold)")
    print("="*80)
    
    query = "Tell me about LangChain"
    
    # 1. Maximum Marginal Relevance (MMR) - Diverse results
    print("\n1. MMR (Maximum Marginal Relevance) - Diverse results:")
    docs = vectorstore.max_marginal_relevance_search(query, k=3, fetch_k=10)
    for i, doc in enumerate(docs, 1):
        print(f"   {i}. {doc.page_content[:80]}...")
    
    # 2. Similarity search with score
    print("\n2. Similarity Search with Scores:")
    docs_with_scores = vectorstore.similarity_search_with_score(query, k=3)
    for i, (doc, score) in enumerate(docs_with_scores, 1):
        print(f"   {i}. Score: {score:.4f} - {doc.page_content[:60]}...")
    
    print()


def main():
    """Run all RAG demos"""
    print("="*80)
    print("RAG (RETRIEVAL AUGMENTED GENERATION) AGENT")
    print("="*80)
    print("\nRAG combines retrieval from a knowledge base with LLM generation")
    print("to provide accurate, grounded responses.\n")
    
    # Create vector store
    vectorstore = create_vector_store()
    
    # Run demos
    demo_similarity_search(vectorstore)
    demo_rag_chain(vectorstore)
    demo_rag_agent(vectorstore)
    demo_advanced_retrieval(vectorstore)
    
    print("\n" + "="*80)
    print("RAG PATTERN SUMMARY")
    print("="*80)
    print("""
RAG Process:
1. Documents → Split into chunks
2. Chunks → Convert to embeddings (vectors)
3. Store embeddings in vector database
4. Query → Convert to embedding
5. Find similar chunks (retrieval)
6. LLM generates answer using retrieved chunks

Benefits:
✓ Grounded in actual documents (less hallucination)
✓ Can update knowledge without retraining
✓ Provides source citations
✓ Works with proprietary/recent information

Use Cases:
• Question answering over documents
• Customer support chatbots
• Research assistants
• Knowledge base search
    """)
    print("="*80)


if __name__ == "__main__":
    main()

