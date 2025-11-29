# 🤖 Complete AI Agents & RAG Systems Guide

> **29 Production-Ready Examples** | From Fundamentals to Advanced Patterns
> 
> A comprehensive learning resource for building AI agents, RAG systems, and production-ready LLM applications

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3.0+-green.svg)](https://python.langchain.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2.0+-orange.svg)](https://github.com/langchain-ai/langgraph)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Quick Start](#-quick-start)
- [Complete Examples (29)](#-complete-examples-29)
- [Learning Paths](#-learning-paths)
- [Installation](#-installation)
- [Core Concepts](#-core-concepts)
- [Advanced Techniques](#-advanced-techniques)
- [Production Guide](#-production-guide)
- [Best Practices](#-best-practices)
- [Troubleshooting](#-troubleshooting)
- [Resources](#-resources)

---

## 🎯 Overview

### What You'll Learn

This repository contains **30 high-quality, production-ready examples** covering:

- ✅ **AI Agents**: ReAct, Orchestrator, Planner, Multi-Agent Systems
- ✅ **RAG Systems**: Naive to Advanced (Chunking, Reranking, Hybrid Search)
- ✅ **Graph RAG**: Knowledge graphs with Neo4j
- ✅ **Advanced Patterns**: Multi-hop, Self-reflection, Corrective RAG
- ✅ **Prompting**: Chain of Thought, Tree of Thought, Graph of Thought
- ✅ **Memory Management**: Buffer, Window, Summary, Hybrid strategies
- ✅ **Production**: Guardrails, Evaluation, Caching, Safety
- ✅ **Agentic RAG**: Intelligent agent-driven retrieval

### What is an Agent?

An **agent** is an AI system that:
- 🤔 **Reasons** about what actions to take
- 🔧 **Uses tools** to accomplish tasks
- 🔄 **Iterates** until reaching a solution
- 📝 **Adapts** based on feedback

### What is RAG?

**Retrieval Augmented Generation** combines:
- 📚 Information retrieval from knowledge bases
- 🤖 LLM generation with retrieved context
- ✅ Reduces hallucination, provides sources

---

## 🚀 Quick Start

### Prerequisites

```bash
# 1. Python 3.10+
python --version

# 2. Install Ollama (for local LLM)
# Download from: https://ollama.ai

# 3. Pull the model
ollama pull llama3.1:8b-instruct-q8_0

# 4. Verify Ollama is running
curl http://localhost:11434/api/tags
```

### Run Your First Example

```bash
# Clone/navigate to repository
cd /path/to/agents

# Install dependencies
uv sync
# or
pip install -r requirements.txt

# Run simple agent
python 1_simple_react_agent.py

# Run RAG example
python 15_naive_rag.py

# Run Pydantic validation
python 30_pydantic_ai_engineering.py

# Run production example
python 27_guardrails_production.py
```

---

## 📚 Complete Examples (30)

### **Foundation: Basic Agents (1-3)**
*Learn the fundamentals*

| # | File | Topic | Complexity | Key Learning |
|---|------|-------|------------|--------------|
| **1** | `1_simple_react_agent.py` | ReAct Pattern | ⭐⭐ | Tool usage, reasoning traces |
| **2** | `2_conversational_agent.py` | Memory | ⭐⭐⭐ | Conversation history, context |
| **3** | `3_custom_agent.py` | Custom Logic | ⭐⭐⭐⭐ | Build from scratch, full control |

**What you'll learn**: Agent architecture, tool integration, basic memory

---

### **Advanced: LangGraph Patterns (4-6)**
*Master stateful workflows*

| # | File | Topic | Complexity | Key Learning |
|---|------|-------|------------|--------------|
| **4** | `4_orchestrator_agent.py` | Task Delegation | ⭐⭐⭐⭐ | StateGraph, sub-agents, coordination |
| **5** | `5_planner_agent.py` | Adaptive Planning | ⭐⭐⭐⭐⭐ | Plan-Execute-Reflect, replanning |
| **6** | `6_multi_agent_system.py` | Collaboration | ⭐⭐⭐⭐⭐ | Router, specialists, supervisor |

**What you'll learn**: LangGraph workflows, conditional routing, multi-agent systems

---

### **Specialized: Agent Patterns (7-10)**
*Explore advanced architectures*

| # | File | Topic | Complexity | Key Learning |
|---|------|-------|------------|--------------|
| **7** | `7_mcp_server.py` | MCP Protocol | ⭐⭐⭐ | Tools, resources, prompts via protocol |
| **8** | `8_a2a_protocol.py` | A2A Protocol* | ⭐⭐⭐⭐ | Agent-to-agent communication patterns |
| **9** | `9_swarm_intelligence.py` | Swarm Patterns | ⭐⭐⭐⭐ | Optimization, consensus voting |
| **10** | `10_hierarchical_agents.py` | Hierarchy | ⭐⭐⭐⭐ | Executive-Manager-Worker pattern |

**What you'll learn**: Protocols, swarm algorithms, organizational structures

*Note: Example 8 demonstrates A2A protocol patterns. For production, use official libraries: [google-a2a/a2a-python](https://github.com/google-a2a/a2a-python) or [python-a2a](https://github.com/themanojdesai/python-a2a). Learn more: [a2a-protocol.org](https://a2a-protocol.org)*

---

### **Core Skills: Memory & Prompting (11-12)**
*Master essential techniques*

| # | File | Topic | Complexity | Key Learning |
|---|------|-------|------------|--------------|
| **11** | `11_advanced_memory.py` | Memory Types | ⭐⭐⭐⭐ | Buffer, Window, Summary, Hybrid |
| **12** | `12_prompt_templates.py` | Prompt Engineering | ⭐⭐⭐ | Templates, few-shot, library |

**What you'll learn**: Memory strategies, prompt patterns, template organization

---

### **RAG Foundations (13-18)**
*Build retrieval systems*

| # | File | Topic | Complexity | Key Learning |
|---|------|-------|------------|--------------|
| **13** | `13_rag_agent.py` | Full RAG | ⭐⭐⭐⭐⭐ | Complete RAG implementation |
| **14** | `14_structured_output.py` | Type Safety | ⭐⭐⭐⭐ | Pydantic, validation, parsing |
| **15** | `15_naive_rag.py` | RAG Basics | ⭐⭐⭐ | Simple retrieve-generate |
| **16** | `16_advanced_rag_chunking.py` | Smart Chunking | ⭐⭐⭐⭐ | 5 chunking strategies |
| **17** | `17_rag_with_reranking.py` | Reranking | ⭐⭐⭐⭐ | MMR, compression, filtering |
| **18** | `18_hybrid_search_rag.py` | Hybrid Search | ⭐⭐⭐⭐ | Dense + Sparse retrieval |

**What you'll learn**: RAG pipeline, chunking, retrieval optimization

---

### **Advanced RAG Techniques (19-24)**
*Production-ready patterns*

| # | File | Topic | Complexity | Key Learning |
|---|------|-------|------------|--------------|
| **19** | `19_query_transformation_rag.py` | Query Optimization | ⭐⭐⭐⭐⭐ | Rewriting, Multi-query, HyDE |
| **20** | `20_chain_of_thought_rag.py` | Reasoning | ⭐⭐⭐⭐⭐ | Zero-shot CoT, ToT, GoT |
| **21** | `21_self_reflection_rag.py` | Self-Improvement | ⭐⭐⭐⭐⭐ | Quality assessment, iteration |
| **22** | `22_multi_hop_rag.py` | Complex Reasoning | ⭐⭐⭐⭐⭐ | Sequential retrieval, paths |
| **23** | `23_corrective_rag.py` | CRAG | ⭐⭐⭐⭐⭐ | Grading, fallbacks, robustness |
| **24** | `24_contextual_rag.py` | Context | ⭐⭐⭐⭐ | Parent-child, windows, hierarchy |

**What you'll learn**: Query optimization, reasoning chains, self-correction

---

### **Specialized RAG (25-26)**
*Advanced storage & optimization*

| # | File | Topic | Complexity | Key Learning |
|---|------|-------|------------|--------------|
| **25** | `25_graph_rag_neo4j.py` | Graph RAG | ⭐⭐⭐⭐⭐ | Knowledge graphs, Cypher, Neo4j |
| **26** | `26_cache_augmented_generation.py` | Caching (CAG) | ⭐⭐⭐⭐ | Semantic cache, performance |

**What you'll learn**: Graph databases, caching strategies, optimization

---

### **Production Ready (27-29)**
*Build safe, evaluated systems*

| # | File | Topic | Complexity | Key Learning |
|---|------|-------|------------|--------------|
| **27** | `27_guardrails_production.py` | Safety | ⭐⭐⭐⭐⭐ | Validation, rate limiting, PII |
| **28** | `28_evaluation_framework.py` | Evaluation | ⭐⭐⭐⭐⭐ | Metrics, datasets, LLM-as-judge |
| **29** | `29_agentic_rag.py` | Agentic RAG | ⭐⭐⭐⭐⭐ | Agent + RAG, multi-domain |
| **30** | `30_pydantic_ai_engineering.py` | Pydantic v2 | ⭐⭐⭐⭐ | Validation for AI systems |

**What you'll learn**: Production safety, quality measurement, intelligent retrieval, type-safe AI engineering

---

## 🎓 Learning Paths

### **Path 1: Agent Fundamentals** (1-2 weeks)
*For beginners to AI agents*

```
Week 1: Basics
→ 1. Simple ReAct Agent
→ 2. Conversational Agent
→ 3. Custom Agent

Week 2: Skills
→ 11. Advanced Memory
→ 12. Prompt Templates
```

**Outcome**: Build and customize basic agents

---

### **Path 2: RAG Mastery** (2-3 weeks)
*For building retrieval systems*

```
Week 1: Foundations
→ 15. Naive RAG
→ 16. Advanced Chunking
→ 17. Reranking

Week 2: Optimization
→ 18. Hybrid Search
→ 19. Query Transformation
→ 26. Cache Augmented

Week 3: Advanced
→ 21. Self-Reflection RAG
→ 22. Multi-Hop RAG
→ 23. Corrective RAG
```

**Outcome**: Build production-quality RAG systems

---

### **Path 3: Production Systems** (3-4 weeks)
*For deploying to production*

```
Week 1-2: Advanced Agents
→ 4. Orchestrator
→ 5. Planner
→ 6. Multi-Agent System

Week 3: Advanced RAG
→ 22. Multi-Hop RAG
→ 25. Graph RAG
→ 29. Agentic RAG

Week 4: Production
→ 27. Guardrails
→ 28. Evaluation Framework
→ 14. Structured Output
```

**Outcome**: Deploy safe, evaluated production systems

---

### **Path 4: Specialized Techniques** (Flexible)
*Pick based on your needs*

```
Protocols & Communication:
→ 7. MCP Server
→ 8. A2A Protocol

Optimization:
→ 9. Swarm Intelligence
→ 10. Hierarchical Agents

Reasoning:
→ 20. Chain of Thought
→ 21. Self-Reflection

Graph & Context:
→ 24. Contextual RAG
→ 25. Graph RAG
```

**Outcome**: Master specialized patterns

---

## 💻 Installation

### Option 1: Using `uv` (Recommended)

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Sync dependencies
uv sync

# Run examples
uv run python 1_simple_react_agent.py
```

### Option 2: Using `pip`

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run examples
python 1_simple_react_agent.py
```

### Dependencies

```
Core:
- langchain >= 0.3.0
- langchain-ollama >= 0.1.0
- langchain-community >= 0.0.20
- langgraph >= 0.2.0
- python-dotenv >= 1.0.0

RAG & Storage:
- chromadb >= 0.4.0
- neo4j >= 5.0.0 (optional, for Graph RAG)

Utilities:
- pydantic >= 2.0.0
- fastmcp >= 0.1.0
- ragas >= 0.1.0 (optional, for evaluation)
```

---

## 🧠 Core Concepts

### **1. Agent Architecture**

```
┌─────────────────────────────────────┐
│         Agent Executor              │
│                                     │
│  ┌───────────────────────────────┐ │
│  │      Agent (LLM)              │ │
│  │  • Receives task              │ │
│  │  • Reasons about approach     │ │
│  │  • Decides tool usage         │ │
│  └───────────┬───────────────────┘ │
│              │                      │
│              ▼                      │
│  ┌───────────────────────────────┐ │
│  │         Tools                 │ │
│  │  • Calculator                 │ │
│  │  • Search                     │ │
│  │  • RAG retrieval              │ │
│  │  • Custom functions           │ │
│  └───────────────────────────────┘ │
└─────────────────────────────────────┘
```

**Key Components**:
- **LLM**: Makes decisions
- **Tools**: Execute actions
- **Memory**: Maintains context
- **Executor**: Orchestrates the loop

---

### **2. ReAct Pattern**

The core agent reasoning pattern:

```
Question: What is 25 * 4 + 10?
   ↓
Thought: I need to calculate this
   ↓
Action: calculator
Action Input: 25 * 4 + 10
   ↓
Observation: Result is 110
   ↓
Thought: I have the answer
   ↓
Final Answer: 110
```

---

### **3. RAG Pipeline**

```
Documents → Split → Embed → Store
                              ↓
Query → Embed → Retrieve → Rerank
                              ↓
        Context + Query → LLM → Answer
```

**Stages**:
1. **Indexing**: Process and store documents
2. **Retrieval**: Find relevant documents
3. **Generation**: Create answer with context

---

### **4. LangGraph Workflows**

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict

class State(TypedDict):
    messages: list
    next_step: str

workflow = StateGraph(State)
workflow.add_node("process", process_function)
workflow.add_node("verify", verify_function)

workflow.set_entry_point("process")
workflow.add_edge("process", "verify")
workflow.add_conditional_edges(
    "verify",
    route_function,
    {"continue": "process", "end": END}
)

app = workflow.compile()
```

**Benefits**:
- State management
- Conditional routing
- Cyclic workflows
- Multi-agent coordination

---

### **5. Memory Types**

| Type | Stores | Use When | Pros | Cons |
|------|--------|----------|------|------|
| **Buffer** | All messages | Short conversations | Complete history | Gets expensive |
| **Window** | Last K messages | Limited context | Fixed size | Loses history |
| **Summary** | Running summary | Long conversations | Compact | Loses details |
| **Summary Buffer** | Recent + summary | Production | Best of both | Complex |

---

## 🚀 Advanced Techniques

### **Chain of Thought (CoT)**

**Zero-Shot CoT**:
```python
prompt = "Q: {question}\nA: Let's think step by step."
```

**Few-Shot CoT**:
```python
examples = [
    "Q: 5 + 3?\nA: Step 1: Add 5+3=8. Answer: 8",
    "Q: 10 * 2?\nA: Step 1: Multiply 10*2=20. Answer: 20"
]
prompt = examples + "Q: {question}\nA:"
```

**Performance**: +20-40% accuracy on reasoning tasks

---

### **Query Transformation Techniques**

1. **Query Rewriting**: Make queries more specific
2. **Multi-Query**: Generate multiple perspectives
3. **Query Decomposition**: Break complex queries
4. **HyDE**: Generate hypothetical document, then search
5. **Step-Back**: Generate broader question first

**Impact**: +15-30% retrieval quality

---

### **RAG Optimization Stack**

```
Level 1: Naive RAG (Baseline)
↓ +10-15%
Level 2: Advanced Chunking
↓ +15-20%
Level 3: Reranking
↓ +10-15%
Level 4: Hybrid Search
↓ +20-30%
Level 5: Query Transformation
↓ +15-25%
Level 6: Self-Reflection
= Total: +70-105% improvement
```

---

### **Multi-Hop Reasoning**

For questions requiring multiple retrieval steps:

```
Question: "Where is the CEO's alma mater located?"
  ↓
Hop 1: Find CEO name
  ↓
Hop 2: Find CEO's education
  ↓
Hop 3: Find school location
  ↓
Answer: [Location]
```

**Use for**: Complex, multi-faceted questions

---

## 🏭 Production Guide

### **Guardrails Checklist**

**Input Validation**:
- ☐ Length limits
- ☐ Prompt injection detection
- ☐ PII detection & redaction
- ☐ Input sanitization

**Output Validation**:
- ☐ Hallucination detection
- ☐ Toxicity filtering
- ☐ Factual consistency check
- ☐ PII leakage prevention

**Operational**:
- ☐ Rate limiting
- ☐ Cost controls
- ☐ Timeout handling
- ☐ Error recovery

---

### **Evaluation Metrics**

**Component-Level**:
- **Retrieval**: Precision@K, Recall@K, MRR
- **Generation**: BLEU, ROUGE, BERTScore
- **Relevance**: Context relevance, Answer relevance

**System-Level**:
- **Faithfulness**: No hallucinations
- **Completeness**: Covers key points
- **Coherence**: Well-structured
- **Correctness**: Factually accurate

**Business**:
- User satisfaction
- Task completion rate
- Response time
- Cost per query

---

### **Performance Optimization**

```
Latency Optimization:
1. Caching (CAG) → 10-100x faster
2. Streaming responses → Better UX
3. Async operations → Parallel processing
4. Batch requests → Higher throughput

Cost Optimization:
1. Semantic cache → 90-95% cost reduction
2. Prompt compression → 30-50% reduction
3. Model selection → 2-10x cost difference
4. Request filtering → Reduce unnecessary calls

Quality Optimization:
1. Reranking → +15-25% relevance
2. Query transformation → +20-30% accuracy
3. Self-reflection → +25-40% quality
4. Hybrid approaches → Best results
```

---

## ✨ Best Practices

### **Agent Design**

1. **Clear Tool Descriptions**
   ```python
   @tool
   def search_database(query: str) -> str:
       """Search customer database for order information.
       
       Use this when user asks about:
       - Order status
       - Purchase history
       - Account details
       
       Args:
           query: Customer name, order ID, or email
       
       Returns:
           Order information or "Not found"
       """
   ```

2. **Limit Iterations**
   ```python
   agent_executor = AgentExecutor(
       agent=agent,
       tools=tools,
       max_iterations=10,  # Prevent infinite loops
       handle_parsing_errors=True
   )
   ```

3. **Implement Fallbacks**
   ```python
   try:
       result = agent.invoke(query)
   except Exception as e:
       logger.error(f"Agent failed: {e}")
       result = fallback_handler(query)
   ```

---

### **RAG Design**

1. **Chunk Size Guidelines**
   - Too small (< 100 chars): Loses context
   - Too large (> 1000 chars): Too much noise
   - Sweet spot: 200-500 characters
   - Overlap: 10-20% of chunk size

2. **Retrieval Configuration**
   ```python
   retriever = vectorstore.as_retriever(
       search_type="mmr",  # Max marginal relevance
       search_kwargs={
           "k": 4,          # Return 4 documents
           "fetch_k": 20,   # Fetch 20, then filter
           "lambda_mult": 0.7  # Balance relevance/diversity
       }
   )
   ```

3. **Context Enrichment**
   - Add section headers to chunks
   - Include document metadata
   - Preserve hierarchy
   - Use parent-child relationships

---

### **Prompt Engineering**

1. **Be Specific**
   ```python
   # Bad
   "Summarize this"
   
   # Good
   "Summarize this technical document in 3 bullet points, 
    focusing on key features and limitations"
   ```

2. **Provide Examples**
   ```python
   # Few-shot learning
   examples = """
   Input: "explain AI"
   Output: "AI is the simulation of human intelligence..."
   
   Input: "explain ML"
   Output: "ML is a subset of AI that enables..."
   """
   prompt = examples + f"\nInput: {query}\nOutput:"
   ```

3. **Use Templates**
   ```python
   from langchain.prompts import PromptTemplate
   
   template = PromptTemplate(
       input_variables=["context", "question"],
       template="""Context: {context}
       
       Question: {question}
       
       Provide a detailed answer citing specific parts of the context.
       
       Answer:"""
   )
   ```

---

## 🔧 Troubleshooting

### **Common Issues**

**1. Agent Not Using Tools**

Problem: Agent generates answer directly instead of using tools

Solution:
```python
# Improve tool description
@tool
def calculator(expression: str) -> str:
    """Calculate ANY mathematical expression.
    
    ALWAYS use this for math operations including:
    - Addition, subtraction, multiplication, division
    - Exponents, percentages
    - Complex expressions
    
    Examples: '2+2', '10*5', '(100-20)/4'
    """
```

**2. Retrieval Returns Irrelevant Documents**

Problem: Retrieved documents don't match query

Solutions:
- Use query transformation (rewriting, multi-query)
- Adjust chunk size (smaller chunks = more precise)
- Add metadata filtering
- Implement reranking
- Use hybrid search (semantic + keyword)

**3. Hallucinations in Answers**

Problem: LLM makes up information

Solutions:
- Use RAG to ground responses
- Add faithfulness checks
- Implement Self-Reflection RAG
- Lower temperature (0.0-0.3)
- Use fact-checking tools

**4. Slow Response Times**

Problem: High latency

Solutions:
- Implement caching (CAG)
- Use streaming responses
- Reduce retrieval count (k=3-5)
- Enable async operations
- Optimize chunk size

**5. High Costs**

Problem: Expensive API calls

Solutions:
- Cache frequent queries (90-95% reduction)
- Use local models (Ollama)
- Implement query filtering
- Batch requests
- Set budget limits

---

## 📖 Resources

### **Official Documentation**
- [LangChain Docs](https://python.langchain.com/)
- [LangGraph Docs](https://langchain-ai.github.io/langgraph/)
- [Ollama Docs](https://ollama.ai/docs)

### **Key Concepts**
- [ReAct Paper](https://arxiv.org/abs/2210.03629)
- [RAG Paper](https://arxiv.org/abs/2005.11401)
- [Chain of Thought](https://arxiv.org/abs/2201.11903)

### **Tools & Libraries**
- **Evaluation**: RAGAS, TruLens, LangSmith
- **Guardrails**: NeMo Guardrails, Guardrails AI
- **Monitoring**: LangKit, Phoenix (Arize AI)

### **Community**
- [LangChain Discord](https://discord.gg/langchain)
- [LangChain GitHub](https://github.com/langchain-ai/langchain)
- [LangGraph Examples](https://github.com/langchain-ai/langgraph/tree/main/examples)

---

## 🎯 Quick Reference

### **Which Example Should I Use?**

| **I want to...** | **Use Example** |
|------------------|-----------------|
| Build a chatbot | 2, 11 |
| Answer questions over documents | 13, 15, 17, 29 |
| Handle complex tasks | 5, 22, 29 |
| Ensure safety | 27, 28 |
| Optimize for cost/speed | 26 |
| Work with knowledge graphs | 25 |
| Build multi-agent systems | 4, 6, 8, 10 |
| Improve reasoning | 20, 21, 22 |
| Handle structured data | 14 |
| Implement protocols | 7, 8 |

---

### **Complexity Guide**

- **Beginner** (⭐⭐): Start here → Examples 1, 2
- **Intermediate** (⭐⭐⭐): Build foundations → Examples 7, 11, 12, 15
- **Advanced** (⭐⭐⭐⭐): Production ready → Examples 3, 4, 14, 16, 17, 18, 24, 26
- **Expert** (⭐⭐⭐⭐⭐): Cutting edge → Examples 5, 6, 13, 19-23, 25, 27-29

---

## 🏆 Success Metrics

After completing these examples, you should be able to:

✅ **Design** agent architectures for various use cases
✅ **Implement** production-ready RAG systems
✅ **Apply** advanced prompting techniques
✅ **Deploy** safe, evaluated LLM applications
✅ **Optimize** for cost, latency, and quality
✅ **Debug** and troubleshoot agent systems
✅ **Scale** from prototype to production

---

## 🤝 Contributing

Found an issue or have an improvement? PRs welcome!

---

## 📄 License

MIT License - Feel free to use and modify for your projects

---

## 🎉 Acknowledgments

Built with:
- **LangChain** - Framework for LLM applications
- **LangGraph** - Stateful multi-agent orchestration
- **Ollama** - Local LLM runtime
- **FastMCP** - Model Context Protocol

---

**📊 Repository Stats:**
- **30 Examples**: Production-ready code
- **16,000+ Lines**: Comprehensive coverage
- **45+ Patterns**: Agents, RAG, Prompting, Production, Validation
- **8 Categories**: Foundation to Advanced

**Ready to build AI agents?** Start with `python 1_simple_react_agent.py` 🚀

---

*Last Updated: November 2024 | Version 2.0*
