"""
Agentic RAG - Combining Agents with RAG

This demonstrates:
- Agents that decide when to use RAG
- Multi-source information gathering
- Dynamic query refinement
- Tool-augmented RAG
- Reasoning over retrieved documents

Target Learning: Build intelligent agents that leverage RAG effectively
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain.vectorstores import Chroma
from langchain.schema import Document
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain.chains import LLMChain
from langchain.tools import tool
from langchain.agents import AgentExecutor, create_react_agent
from typing import List, Dict, Optional

load_dotenv()

# Knowledge bases for different domains
TECH_DOCS = [
    "Python is a high-level programming language created by Guido van Rossum in 1991.",
    "LangChain is a framework for developing applications powered by language models.",
    "Docker containers provide lightweight, portable application packaging.",
    "React is a JavaScript library for building user interfaces, maintained by Meta.",
    "PostgreSQL is an open-source relational database management system.",
]

BUSINESS_DOCS = [
    "Agile methodology emphasizes iterative development and customer collaboration.",
    "OKRs (Objectives and Key Results) is a goal-setting framework used by many companies.",
    "SaaS (Software as a Service) is a software licensing model where applications are hosted centrally.",
    "Product-Market Fit occurs when a product satisfies strong market demand.",
    "Customer Acquisition Cost (CAC) is the cost of acquiring a new customer.",
]

SCIENCE_DOCS = [
    "Photosynthesis is the process by which plants convert light energy into chemical energy.",
    "DNA (Deoxyribonucleic Acid) carries genetic instructions for life.",
    "The theory of relativity, developed by Einstein, describes the relationship between space and time.",
    "Machine learning is a subset of AI that enables systems to learn from data.",
    "Climate change refers to long-term shifts in temperatures and weather patterns.",
]


def setup_multi_domain_rag(embeddings):
    """Setup multiple domain-specific RAG systems"""
    
    # Tech knowledge base
    tech_docs = [Document(page_content=doc, metadata={"domain": "tech"}) for doc in TECH_DOCS]
    tech_vectorstore = Chroma.from_documents(
        documents=tech_docs,
        embedding=embeddings,
        collection_name="tech_kb"
    )
    
    # Business knowledge base
    business_docs = [Document(page_content=doc, metadata={"domain": "business"}) for doc in BUSINESS_DOCS]
    business_vectorstore = Chroma.from_documents(
        documents=business_docs,
        embedding=embeddings,
        collection_name="business_kb"
    )
    
    # Science knowledge base
    science_docs = [Document(page_content=doc, metadata={"domain": "science"}) for doc in SCIENCE_DOCS]
    science_vectorstore = Chroma.from_documents(
        documents=science_docs,
        embedding=embeddings,
        collection_name="science_kb"
    )
    
    return {
        "tech": tech_vectorstore,
        "business": business_vectorstore,
        "science": science_vectorstore
    }


def demo_simple_agentic_rag(llm, embeddings):
    """Demo 1: Agent with RAG tool"""
    
    print("\n" + "="*80)
    print("DEMO 1: Agent with RAG Tool")
    print("="*80)
    print("Agent decides when to use RAG vs answering directly\n")
    
    # Setup single knowledge base
    documents = [Document(page_content=doc) for doc in TECH_DOCS]
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="simple_agentic"
    )
    
    # Create RAG tool
    @tool
    def search_knowledge_base(query: str) -> str:
        """Search the technical knowledge base for information. Use this when you need specific factual information about technology topics."""
        docs = vectorstore.similarity_search(query, k=2)
        if not docs:
            return "No relevant information found."
        return "\n".join([doc.page_content for doc in docs])
    
    @tool
    def calculator(expression: str) -> str:
        """Calculate mathematical expressions. Input should be a valid Python expression."""
        try:
            result = eval(expression, {"__builtins__": {}}, {})
            return f"Result: {result}"
        except Exception as e:
            return f"Error: {str(e)}"
    
    # Create agent
    tools = [search_knowledge_base, calculator]
    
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
        "What is LangChain?",  # Needs RAG
        "What is 25 * 4?",  # Needs calculator
        "Who created Python and what is 100 + 50?",  # Needs both
    ]
    
    for query in queries:
        print(f"Query: {query}")
        result = agent_executor.invoke({"input": query})
        print(f"Answer: {result['output']}\n")


def demo_multi_domain_agentic_rag(llm, knowledge_bases):
    """Demo 2: Agent with multiple domain-specific RAG tools"""
    
    print("\n" + "="*80)
    print("DEMO 2: Multi-Domain Agentic RAG")
    print("="*80)
    print("Agent chooses appropriate knowledge base\n")
    
    # Create domain-specific RAG tools
    @tool
    def search_tech_knowledge(query: str) -> str:
        """Search technical knowledge base for information about programming, software, and technology."""
        docs = knowledge_bases["tech"].similarity_search(query, k=2)
        if not docs:
            return "No technical information found."
        return "Technical KB: " + " ".join([doc.page_content for doc in docs])
    
    @tool
    def search_business_knowledge(query: str) -> str:
        """Search business knowledge base for information about business concepts, strategies, and methodologies."""
        docs = knowledge_bases["business"].similarity_search(query, k=2)
        if not docs:
            return "No business information found."
        return "Business KB: " + " ".join([doc.page_content for doc in docs])
    
    @tool
    def search_science_knowledge(query: str) -> str:
        """Search science knowledge base for information about scientific concepts and discoveries."""
        docs = knowledge_bases["science"].similarity_search(query, k=2)
        if not docs:
            return "No science information found."
        return "Science KB: " + " ".join([doc.page_content for doc in docs])
    
    tools = [search_tech_knowledge, search_business_knowledge, search_science_knowledge]
    
    prompt = PromptTemplate.from_template("""Answer the following questions as best you can. You have access to multiple specialized knowledge bases:

{tools}

Choose the most appropriate knowledge base(s) for each query.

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
    
    # Test cross-domain queries
    queries = [
        "What is LangChain?",  # Tech
        "What are OKRs?",  # Business
        "What is photosynthesis?",  # Science
        "How does machine learning relate to AI?",  # Could use tech or science
    ]
    
    for query in queries:
        print(f"Query: {query}")
        result = agent_executor.invoke({"input": query})
        print(f"Answer: {result['output']}\n")


def demo_query_refinement_agent(llm, embeddings):
    """Demo 3: Agent that refines queries for better retrieval"""
    
    print("\n" + "="*80)
    print("DEMO 3: Query Refinement Agent")
    print("="*80)
    print("Agent refines vague queries before RAG retrieval\n")
    
    # Setup knowledge base
    documents = [Document(page_content=doc) for doc in TECH_DOCS + BUSINESS_DOCS]
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="refinement_demo"
    )
    
    # Query refinement function
    def refine_query(llm, original_query: str) -> str:
        """Refine vague query to be more specific"""
        
        refine_prompt = ChatPromptTemplate.from_template("""
Given this potentially vague query, make it more specific and search-friendly.

Original query: {query}

Refined query (be specific, add relevant keywords):""")
        
        chain = LLMChain(llm=llm, prompt=refine_prompt)
        refined = chain.run(query=original_query)
        return refined.strip()
    
    # Create tool with query refinement
    @tool
    def smart_search(query: str) -> str:
        """Search knowledge base with automatic query refinement for better results."""
        
        # Refine query
        refined_query = refine_query(llm, query)
        print(f"  Original: {query}")
        print(f"  Refined: {refined_query}")
        
        # Search with refined query
        docs = vectorstore.similarity_search(refined_query, k=2)
        if not docs:
            return "No information found."
        return "\n".join([doc.page_content for doc in docs])
    
    tools = [smart_search]
    
    prompt = PromptTemplate.from_template("""Answer the following questions. You have access to a smart search tool that automatically refines queries.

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
    
    # Test with vague queries
    vague_queries = [
        "Tell me about that framework thing",  # Vague - could be many things
        "What's that thing Python guy made?",  # Vague reference
    ]
    
    for query in vague_queries:
        print(f"Vague Query: {query}")
        result = agent_executor.invoke({"input": query})
        print(f"Answer: {result['output']}\n")


def demo_reasoning_over_docs(llm, embeddings):
    """Demo 4: Agent reasons over multiple retrieved documents"""
    
    print("\n" + "="*80)
    print("DEMO 4: Reasoning Over Multiple Documents")
    print("="*80)
    print("Agent retrieves multiple docs and reasons over them\n")
    
    # Extended knowledge base
    documents = [
        Document(page_content="Python was created in 1991 by Guido van Rossum."),
        Document(page_content="Python is known for its simple, readable syntax."),
        Document(page_content="Python is used in web development, data science, AI, and automation."),
        Document(page_content="Popular Python frameworks include Django for web and PyTorch for AI."),
    ]
    
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="reasoning_demo"
    )
    
    @tool
    def retrieve_documents(query: str) -> str:
        """Retrieve relevant documents from knowledge base. Returns multiple documents for comprehensive analysis."""
        docs = vectorstore.similarity_search(query, k=3)
        if not docs:
            return "No documents found."
        
        result = "Retrieved documents:\n"
        for i, doc in enumerate(docs, 1):
            result += f"{i}. {doc.page_content}\n"
        return result
    
    @tool
    def synthesize_information(information: str) -> str:
        """Synthesize information from multiple sources into a comprehensive answer."""
        
        synthesis_prompt = ChatPromptTemplate.from_template("""
Synthesize the following information into a clear, comprehensive answer:

{information}

Synthesized answer:""")
        
        chain = LLMChain(llm=llm, prompt=synthesis_prompt)
        synthesized = chain.run(information=information)
        return synthesized
    
    tools = [retrieve_documents, synthesize_information]
    
    prompt = PromptTemplate.from_template("""Answer complex questions by retrieving multiple documents and synthesizing information.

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
    
    # Complex query requiring synthesis
    query = "Give me a comprehensive overview of Python - who created it, its key features, and main uses"
    
    print(f"Complex Query: {query}")
    result = agent_executor.invoke({"input": query})
    print(f"Answer: {result['output']}")


def main():
    """Main function"""
    
    print("="*80)
    print("AGENTIC RAG")
    print("="*80)
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3
    )
    
    embeddings = OllamaEmbeddings(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    
    # Setup knowledge bases
    knowledge_bases = setup_multi_domain_rag(embeddings)
    
    demo_simple_agentic_rag(llm, embeddings)
    demo_multi_domain_agentic_rag(llm, knowledge_bases)
    demo_query_refinement_agent(llm, embeddings)
    demo_reasoning_over_docs(llm, embeddings)
    
    print("\n" + "="*80)
    print("AGENTIC RAG PATTERNS")
    print("="*80)
    print("""
Agentic RAG Capabilities:

1. Adaptive Retrieval
   - Agent decides WHEN to use RAG
   - Can answer from knowledge if available
   - Only retrieves when necessary
   - Reduces unnecessary lookups

2. Multi-Source Intelligence
   - Access multiple knowledge bases
   - Choose appropriate source
   - Combine information from different domains
   - Cross-reference sources

3. Query Optimization
   - Refine vague queries
   - Decompose complex questions
   - Generate multiple query variants
   - Improve retrieval quality

4. Reasoning & Synthesis
   - Retrieve multiple documents
   - Reason over information
   - Identify contradictions
   - Synthesize comprehensive answers

5. Iterative Refinement
   - Initial retrieval
   - Assess quality
   - Re-retrieve if needed
   - Refine until satisfied

Agentic RAG vs Basic RAG:

Basic RAG:
- Fixed retrieval process
- Single knowledge base
- No query refinement
- Direct answer generation

Agentic RAG:
✓ Dynamic decision making
✓ Multiple strategies
✓ Query refinement
✓ Multi-step reasoning
✓ Source selection
✓ Quality assessment

Architecture Patterns:

1. Router Pattern
   Query → Agent → Select KB → Retrieve → Answer

2. Refiner Pattern
   Query → Refine → Retrieve → Assess → Re-refine? → Answer

3. Synthesizer Pattern
   Query → Retrieve Multi → Reason → Synthesize → Answer

4. Validator Pattern
   Query → Retrieve → Generate → Validate → Re-retrieve? → Answer

Use Cases:

Perfect for:
✓ Complex queries needing multi-step reasoning
✓ Multi-domain knowledge bases
✓ Queries requiring source selection
✓ Need for quality verification
✓ Vague or ambiguous queries

Not needed for:
✗ Simple factual lookups
✗ Single domain with good coverage
✗ Well-formed queries
✗ When latency is critical

Best Practices:

1. Design Clear Tool Descriptions
   - Agent uses descriptions to decide
   - Be specific about capabilities
   - Include example use cases

2. Implement Guardrails
   - Max iterations
   - Timeout handling
   - Cost limits
   - Error recovery

3. Monitor Agent Behavior
   - Track tool usage
   - Identify inefficiencies
   - Measure success rates
   - Optimize prompts

4. Start Simple
   - Begin with single RAG tool
   - Add complexity gradually
   - Test thoroughly
   - Measure improvements

Performance Considerations:

Pros:
✓ Higher quality answers
✓ Better handling of complex queries
✓ More flexible and adaptive
✓ Can use multiple tools

Cons:
✗ Higher latency (multiple LLM calls)
✗ Increased cost
✗ More complex debugging
✗ Harder to predict behavior

Optimization Tips:
- Cache common queries
- Limit agent iterations
- Use streaming responses
- Implement early stopping
- Monitor and tune prompts
    """)
    print("="*80)


if __name__ == "__main__":
    main()

