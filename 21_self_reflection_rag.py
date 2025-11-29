"""
Self-Reflection RAG (Self-RAG)

This demonstrates:
- Self-reflection on retrieved documents
- Relevance scoring by the LLM itself
- Re-retrieval based on reflection
- Answer quality assessment
- Iterative improvement

Target Learning: Build self-improving RAG systems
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
    "Python is a high-level programming language known for its simplicity and readability. It's widely used in web development, data science, and automation.",
    "Machine learning algorithms learn patterns from data. Common types include supervised learning, unsupervised learning, and reinforcement learning.",
    "Neural networks are computing systems inspired by biological neural networks. They consist of layers of interconnected nodes that process information.",
    "Deep learning is a subset of machine learning using neural networks with multiple layers. It excels at image recognition, NLP, and complex pattern recognition.",
    "Natural Language Processing enables computers to understand and generate human language. Applications include chatbots, translation, and sentiment analysis.",
    "Vector embeddings represent text as high-dimensional numerical vectors, enabling semantic similarity search and various NLP tasks.",
    "Transformer models use self-attention mechanisms to process sequences. They've revolutionized NLP with models like BERT and GPT.",
    "Transfer learning involves taking a pre-trained model and fine-tuning it for a specific task, reducing training time and data requirements.",
    "Retrieval Augmented Generation combines information retrieval with text generation to produce more accurate and grounded responses.",
    "Fine-tuning adapts pre-trained models to specific domains or tasks using domain-specific data, improving performance on specialized tasks.",
]


def setup_rag_components():
    """Setup RAG components"""
    documents = [Document(page_content=doc) for doc in DOCUMENTS]
    
    embeddings = OllamaEmbeddings(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="self_reflection"
    )
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3
    )
    
    return vectorstore, llm


def demo_basic_rag_without_reflection(vectorstore, llm):
    """Demo 1: Basic RAG without reflection"""
    
    print("\n" + "="*80)
    print("DEMO 1: Basic RAG (No Reflection)")
    print("="*80)
    
    query = "How does deep learning work?"
    print(f"\nQuery: {query}")
    
    # Retrieve documents
    docs = vectorstore.similarity_search(query, k=3)
    
    print("\nRetrieved documents:")
    for i, doc in enumerate(docs, 1):
        print(f"{i}. {doc.page_content[:80]}...")
    
    # Generate answer
    context = "\n\n".join([doc.page_content for doc in docs])
    
    answer_prompt = ChatPromptTemplate.from_template(
        """Based on the following context, answer the question.

Context:
{context}

Question: {question}

Answer:"""
    )
    
    chain = LLMChain(llm=llm, prompt=answer_prompt)
    answer = chain.run(context=context, question=query)
    
    print(f"\nAnswer: {answer}")


def demo_relevance_reflection(vectorstore, llm):
    """Demo 2: Reflect on document relevance"""
    
    print("\n" + "="*80)
    print("DEMO 2: Relevance Reflection")
    print("="*80)
    print("LLM evaluates if retrieved documents are relevant")
    
    query = "What is transfer learning?"
    print(f"\nQuery: {query}")
    
    # Retrieve documents
    docs = vectorstore.similarity_search(query, k=5)
    
    print("\nRetrieved documents:")
    for i, doc in enumerate(docs, 1):
        print(f"{i}. {doc.page_content[:80]}...")
    
    # Reflect on relevance
    relevance_prompt = ChatPromptTemplate.from_template(
        """Evaluate if the following document is relevant to answer the question.

Question: {question}

Document: {document}

Is this document relevant? Respond with:
- RELEVANT: if it helps answer the question
- PARTIALLY_RELEVANT: if it has some related info
- NOT_RELEVANT: if it doesn't help

Evaluation:"""
    )
    
    chain = LLMChain(llm=llm, prompt=relevance_prompt)
    
    relevant_docs = []
    print("\nRelevance Assessment:")
    
    for i, doc in enumerate(docs, 1):
        evaluation = chain.run(question=query, document=doc.page_content)
        print(f"{i}. {evaluation.strip()}")
        
        if "RELEVANT" in evaluation and "NOT_RELEVANT" not in evaluation:
            relevant_docs.append(doc)
    
    print(f"\nFiltered to {len(relevant_docs)} relevant documents")


def demo_answer_quality_reflection(vectorstore, llm):
    """Demo 3: Reflect on answer quality"""
    
    print("\n" + "="*80)
    print("DEMO 3: Answer Quality Reflection")
    print("="*80)
    print("LLM evaluates its own answer quality")
    
    query = "Explain neural networks"
    print(f"\nQuery: {query}")
    
    # Retrieve and generate answer
    docs = vectorstore.similarity_search(query, k=3)
    context = "\n\n".join([doc.page_content for doc in docs])
    
    answer_prompt = ChatPromptTemplate.from_template(
        "Context: {context}\n\nQuestion: {question}\n\nAnswer:"
    )
    
    chain = LLMChain(llm=llm, prompt=answer_prompt)
    answer = chain.run(context=context, question=query)
    
    print(f"\nInitial Answer: {answer}")
    
    # Reflect on quality
    quality_prompt = ChatPromptTemplate.from_template(
        """Evaluate the quality of this answer.

Question: {question}
Answer: {answer}

Rate the answer on:
1. Accuracy (0-10)
2. Completeness (0-10)
3. Clarity (0-10)

Provide scores and brief reasoning:"""
    )
    
    quality_chain = LLMChain(llm=llm, prompt=quality_prompt)
    evaluation = quality_chain.run(question=query, answer=answer)
    
    print(f"\nQuality Evaluation:\n{evaluation}")


def demo_iterative_refinement(vectorstore, llm):
    """Demo 4: Iterative answer refinement"""
    
    print("\n" + "="*80)
    print("DEMO 4: Iterative Refinement")
    print("="*80)
    print("Improve answer through multiple iterations")
    
    query = "What are the applications of NLP?"
    print(f"\nQuery: {query}")
    
    # Initial retrieval
    docs = vectorstore.similarity_search(query, k=2)
    context = "\n\n".join([doc.page_content for doc in docs])
    
    # Generate initial answer
    answer_prompt = ChatPromptTemplate.from_template(
        "Context: {context}\n\nQuestion: {question}\n\nAnswer:"
    )
    chain = LLMChain(llm=llm, prompt=answer_prompt)
    answer = chain.run(context=context, question=query)
    
    print(f"\nIteration 1 - Initial Answer:\n{answer}")
    
    # Identify gaps
    gap_prompt = ChatPromptTemplate.from_template(
        """Analyze this answer and identify what information is missing or incomplete.

Question: {question}
Answer: {answer}

What's missing or unclear?"""
    )
    
    gap_chain = LLMChain(llm=llm, prompt=gap_prompt)
    gaps = gap_chain.run(question=query, answer=answer)
    
    print(f"\nIdentified Gaps:\n{gaps}")
    
    # Retrieve more docs to fill gaps
    additional_docs = vectorstore.similarity_search(gaps, k=2)
    enhanced_context = context + "\n\n" + "\n\n".join([doc.page_content for doc in additional_docs])
    
    # Generate refined answer
    refined_answer = chain.run(context=enhanced_context, question=query)
    
    print(f"\nIteration 2 - Refined Answer:\n{refined_answer}")


def demo_self_rag_full_pipeline(vectorstore, llm):
    """Demo 5: Complete Self-RAG pipeline"""
    
    print("\n" + "="*80)
    print("DEMO 5: Complete Self-RAG Pipeline")
    print("="*80)
    print("Full pipeline: Retrieve → Reflect → Re-retrieve → Answer → Verify")
    
    query = "How do transformer models work?"
    print(f"\nQuery: {query}\n")
    
    max_iterations = 3
    
    for iteration in range(max_iterations):
        print(f"{'─'*80}")
        print(f"Iteration {iteration + 1}")
        print(f"{'─'*80}")
        
        # Step 1: Retrieve
        k = 3 + iteration  # Retrieve more docs in later iterations
        docs = vectorstore.similarity_search(query, k=k)
        print(f"\n1. Retrieved {len(docs)} documents")
        
        # Step 2: Filter by relevance
        relevance_prompt = ChatPromptTemplate.from_template(
            "Question: {question}\nDocument: {document}\nIs this relevant? (YES/NO):"
        )
        rel_chain = LLMChain(llm=llm, prompt=relevance_prompt)
        
        relevant_docs = []
        for doc in docs:
            rel = rel_chain.run(question=query, document=doc.page_content[:200])
            if "YES" in rel.upper():
                relevant_docs.append(doc)
        
        print(f"2. Filtered to {len(relevant_docs)} relevant documents")
        
        if not relevant_docs:
            print("   No relevant documents found, re-retrieving...")
            continue
        
        # Step 3: Generate answer
        context = "\n\n".join([doc.page_content for doc in relevant_docs])
        answer_prompt = ChatPromptTemplate.from_template(
            "Context: {context}\n\nQuestion: {question}\n\nAnswer:"
        )
        ans_chain = LLMChain(llm=llm, prompt=answer_prompt)
        answer = ans_chain.run(context=context, question=query)
        
        print(f"3. Generated answer")
        
        # Step 4: Verify answer quality
        verify_prompt = ChatPromptTemplate.from_template(
            """Question: {question}
Answer: {answer}

Is this answer complete and accurate? Rate 1-10 and explain:"""
        )
        ver_chain = LLMChain(llm=llm, prompt=verify_prompt)
        verification = ver_chain.run(question=query, answer=answer)
        
        print(f"4. Verification: {verification[:100]}...")
        
        # Check if answer is good enough
        if any(str(i) in verification for i in range(8, 11)):  # Score 8-10
            print(f"\n✓ High quality answer achieved!\n")
            print(f"Final Answer:\n{answer}")
            break
        
        print(f"   Quality not sufficient, iterating...\n")
    
    if iteration == max_iterations - 1:
        print(f"\nReached max iterations. Final answer:\n{answer}")


def demo_confidence_scoring(vectorstore, llm):
    """Demo 6: Confidence scoring"""
    
    print("\n" + "="*80)
    print("DEMO 6: Confidence Scoring")
    print("="*80)
    print("LLM provides confidence score with answer")
    
    query = "What is the difference between machine learning and deep learning?"
    print(f"\nQuery: {query}")
    
    docs = vectorstore.similarity_search(query, k=3)
    context = "\n\n".join([doc.page_content for doc in docs])
    
    confidence_prompt = ChatPromptTemplate.from_template(
        """Based on the context, answer the question and provide a confidence score.

Context:
{context}

Question: {question}

Provide your answer and then rate your confidence (0-100%) that the answer is correct.

Format:
Answer: [your answer]
Confidence: [0-100]%
Reasoning: [why this confidence level]"""
    )
    
    chain = LLMChain(llm=llm, prompt=confidence_prompt)
    response = chain.run(context=context, question=query)
    
    print(f"\nResponse with Confidence:\n{response}")


def main():
    """Main function"""
    
    print("="*80)
    print("SELF-REFLECTION RAG (Self-RAG)")
    print("="*80)
    
    vectorstore, llm = setup_rag_components()
    
    demo_basic_rag_without_reflection(vectorstore, llm)
    demo_relevance_reflection(vectorstore, llm)
    demo_answer_quality_reflection(vectorstore, llm)
    demo_iterative_refinement(vectorstore, llm)
    demo_self_rag_full_pipeline(vectorstore, llm)
    demo_confidence_scoring(vectorstore, llm)
    
    print("\n" + "="*80)
    print("SELF-REFLECTION RAG SUMMARY")
    print("="*80)
    print("""
Self-RAG Process:

1. Retrieve documents
2. REFLECT: Are docs relevant?
3. Filter/re-retrieve if needed
4. Generate answer
5. REFLECT: Is answer good?
6. Refine/iterate if needed
7. Provide confidence score

Key Components:

1. Relevance Reflection
   - LLM judges document relevance
   - Filters out noise
   - Triggers re-retrieval

2. Answer Quality Reflection
   - LLM evaluates own answer
   - Identifies gaps/errors
   - Drives improvement

3. Iterative Refinement
   - Multiple retrieve-generate cycles
   - Each iteration improves quality
   - Stops when threshold met

4. Confidence Scoring
   - Quantifies answer reliability
   - Helps users assess trustworthiness
   - Triggers human review if low

Benefits:
✓ Self-correcting
✓ Higher quality answers
✓ Reduced hallucination
✓ Transparent reasoning

Challenges:
✗ More LLM calls (higher cost)
✗ Increased latency
✗ Requires good prompting

Best For:
- High-stakes decisions
- Complex questions
- When accuracy is critical
- Production systems

Performance:
- Accuracy improvement: +20-40%
- Cost increase: 2-3x
- Latency increase: 2-4x
    """)
    print("="*80)


if __name__ == "__main__":
    main()

