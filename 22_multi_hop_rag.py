"""
Multi-Hop RAG

This demonstrates:
- Multi-hop reasoning over documents
- Sequential information gathering
- Building context progressively
- Answer complex questions requiring multiple steps

Target Learning: Answer questions needing multiple retrieval steps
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

# Documents about different topics with interconnected information
DOCUMENTS = [
    # About companies
    "OpenAI is an artificial intelligence research laboratory. It was founded in 2015 by Sam Altman, Elon Musk, and others.",
    "OpenAI developed GPT-3, GPT-4, and ChatGPT. These are large language models trained on vast amounts of text data.",
    
    # About models
    "GPT-4 is a multimodal large language model that can process both text and images. It was released in March 2023.",
    "ChatGPT is a conversational AI assistant based on GPT models. It was released in November 2022 and gained millions of users quickly.",
    
    # About people
    "Sam Altman is the CEO of OpenAI. He previously was president of Y Combinator, a startup accelerator.",
    "Elon Musk co-founded OpenAI but left the board in 2018 due to potential conflicts with Tesla's AI development.",
    
    # About technologies
    "Transformers are the architecture underlying modern large language models. They use self-attention mechanisms.",
    "Fine-tuning is the process of adapting a pre-trained model to a specific task using additional training on domain-specific data.",
    
    # About applications
    "ChatGPT has been used for coding assistance, writing, tutoring, and creative tasks. It has both free and paid versions.",
    "Large language models can be applied to translation, summarization, question answering, and code generation tasks.",
    
    # About history
    "Y Combinator is a startup accelerator that has funded companies like Airbnb, Dropbox, and Reddit. It was founded in 2005.",
    "Tesla is an electric vehicle and clean energy company founded by Martin Eberhard and Marc Tarpenning, later joined by Elon Musk.",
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
        collection_name="multi_hop"
    )
    
    return vectorstore


def demo_single_hop_limitation(vectorstore):
    """Demo 1: Single-hop retrieval limitation"""
    
    print("\n" + "="*80)
    print("DEMO 1: Single-Hop Limitation")
    print("="*80)
    
    query = "What company did the CEO of OpenAI previously lead?"
    print(f"\nQuery: {query}")
    print("This requires connecting: OpenAI → CEO → Previous company")
    
    # Single retrieval
    docs = vectorstore.similarity_search(query, k=3)
    
    print("\nSingle-hop retrieval:")
    for i, doc in enumerate(docs, 1):
        print(f"{i}. {doc.page_content}")
    
    print("\nLimitation: Might not get all connected information in one hop!")


def demo_two_hop_rag(vectorstore, llm):
    """Demo 2: Two-hop RAG"""
    
    print("\n" + "="*80)
    print("DEMO 2: Two-Hop RAG")
    print("="*80)
    
    query = "What company did the CEO of OpenAI previously lead?"
    print(f"\nQuery: {query}\n")
    
    # Hop 1: Find who is CEO of OpenAI
    print("Hop 1: Who is the CEO of OpenAI?")
    docs_hop1 = vectorstore.similarity_search("CEO of OpenAI", k=3)
    context_hop1 = "\n".join([doc.page_content for doc in docs_hop1])
    
    extract_prompt = ChatPromptTemplate.from_template(
        "Based on this context, who is the CEO of OpenAI?\n\nContext: {context}\n\nAnswer:"
    )
    chain = LLMChain(llm=llm, prompt=extract_prompt)
    ceo_name = chain.run(context=context_hop1)
    
    print(f"Result: {ceo_name}")
    
    # Hop 2: What company did this person previously lead?
    print(f"\nHop 2: What company did {ceo_name.strip()} previously lead?")
    query_hop2 = f"{ceo_name.strip()} previous company"
    docs_hop2 = vectorstore.similarity_search(query_hop2, k=3)
    context_hop2 = "\n".join([doc.page_content for doc in docs_hop2])
    
    answer_prompt = ChatPromptTemplate.from_template(
        "Based on this context, what company did this person previously lead?\n\nContext: {context}\n\nAnswer:"
    )
    final_chain = LLMChain(llm=llm, prompt=answer_prompt)
    final_answer = final_chain.run(context=context_hop2)
    
    print(f"Result: {final_answer}")
    
    print(f"\n✓ Final Answer: {final_answer}")


def demo_three_hop_rag(vectorstore, llm):
    """Demo 3: Three-hop RAG"""
    
    print("\n" + "="*80)
    print("DEMO 3: Three-Hop RAG")
    print("="*80)
    
    query = "When was the company founded that was previously led by OpenAI's CEO?"
    print(f"\nQuery: {query}")
    print("Hops: OpenAI → CEO → Previous company → Founding year\n")
    
    # Hop 1: CEO of OpenAI
    print("Hop 1: Who is CEO of OpenAI?")
    docs1 = vectorstore.similarity_search("CEO of OpenAI", k=2)
    context1 = "\n".join([doc.page_content for doc in docs1])
    
    chain = LLMChain(
        llm=llm,
        prompt=ChatPromptTemplate.from_template("Context: {context}\n\nWho is CEO of OpenAI? (name only):")
    )
    ceo = chain.run(context=context1).strip()
    print(f"→ {ceo}")
    
    # Hop 2: Previous company
    print(f"\nHop 2: What did {ceo} previously lead?")
    docs2 = vectorstore.similarity_search(f"{ceo} previous", k=2)
    context2 = "\n".join([doc.page_content for doc in docs2])
    
    prev_company = chain.run(context=context2).strip()
    print(f"→ {prev_company}")
    
    # Hop 3: Founding year
    print(f"\nHop 3: When was {prev_company} founded?")
    docs3 = vectorstore.similarity_search(f"{prev_company} founded", k=2)
    context3 = "\n".join([doc.page_content for doc in docs3])
    
    year_chain = LLMChain(
        llm=llm,
        prompt=ChatPromptTemplate.from_template("Context: {context}\n\nWhen was it founded?:")
    )
    year = year_chain.run(context=context3).strip()
    print(f"→ {year}")
    
    print(f"\n✓ Final Answer: {year}")


def demo_dynamic_multi_hop(vectorstore, llm):
    """Demo 4: Dynamic multi-hop (determines hops automatically)"""
    
    print("\n" + "="*80)
    print("DEMO 4: Dynamic Multi-Hop")
    print("="*80)
    print("System decides how many hops are needed")
    
    query = "What models were created by the company founded by Sam Altman and others in 2015?"
    print(f"\nQuery: {query}\n")
    
    max_hops = 5
    collected_context = []
    current_query = query
    
    for hop in range(max_hops):
        print(f"Hop {hop + 1}: {current_query}")
        
        # Retrieve documents
        docs = vectorstore.similarity_search(current_query, k=3)
        hop_context = "\n".join([doc.page_content for doc in docs])
        collected_context.append(hop_context)
        
        # Check if we have enough information
        all_context = "\n\n".join(collected_context)
        
        check_prompt = ChatPromptTemplate.from_template(
            """Based on this context, can you fully answer the question?

Question: {question}

Context:
{context}

Can you answer? Respond with COMPLETE or INCOMPLETE (and what's missing):"""
        )
        
        check_chain = LLMChain(llm=llm, prompt=check_prompt)
        status = check_chain.run(question=query, context=all_context)
        
        print(f"Status: {status[:100]}...")
        
        if "COMPLETE" in status:
            print(f"\n✓ Information complete after {hop + 1} hops!\n")
            
            # Generate final answer
            answer_prompt = ChatPromptTemplate.from_template(
                "Context: {context}\n\nQuestion: {question}\n\nAnswer:"
            )
            answer_chain = LLMChain(llm=llm, prompt=answer_prompt)
            answer = answer_chain.run(context=all_context, question=query)
            
            print(f"Final Answer: {answer}")
            break
        
        # Generate next query
        next_query_prompt = ChatPromptTemplate.from_template(
            """We're trying to answer: {original_question}

Current context:
{context}

What information is still missing? Generate a search query to find it:"""
        )
        
        next_chain = LLMChain(llm=llm, prompt=next_query_prompt)
        current_query = next_chain.run(original_question=query, context=all_context).strip()
        print()


def demo_multi_hop_with_path_tracking(vectorstore, llm):
    """Demo 5: Track the reasoning path"""
    
    print("\n" + "="*80)
    print("DEMO 5: Multi-Hop with Path Tracking")
    print("="*80)
    print("Show the full reasoning path")
    
    query = "What accelerator did the co-founder of OpenAI who left in 2018 work for?"
    print(f"\nQuery: {query}\n")
    
    reasoning_path = []
    
    # Hop 1
    print("Step 1: Who co-founded OpenAI and left in 2018?")
    docs = vectorstore.similarity_search("OpenAI co-founder left 2018", k=2)
    context = "\n".join([doc.page_content for doc in docs])
    
    chain = LLMChain(
        llm=llm,
        prompt=ChatPromptTemplate.from_template("Context: {context}\n\nWho left OpenAI board in 2018?:")
    )
    person = chain.run(context=context).strip()
    print(f"→ {person}")
    reasoning_path.append(f"Identified: {person}")
    
    # Hop 2
    print(f"\nStep 2: What companies/organizations is {person} associated with?")
    docs = vectorstore.similarity_search(f"{person} company", k=3)
    context = "\n".join([doc.page_content for doc in docs])
    print(f"Retrieved context about {person}")
    reasoning_path.append(f"Retrieved info about {person}")
    
    # Final answer
    answer_chain = LLMChain(
        llm=llm,
        prompt=ChatPromptTemplate.from_template(
            "Context: {context}\n\nQuestion: {question}\n\nAnswer:"
        )
    )
    answer = answer_chain.run(context=context, question=query)
    print(f"\n→ {answer}")
    reasoning_path.append(f"Generated answer: {answer}")
    
    # Show reasoning path
    print(f"\n{'─'*80}")
    print("Reasoning Path:")
    for i, step in enumerate(reasoning_path, 1):
        print(f"{i}. {step}")


def main():
    """Main function"""
    
    print("="*80)
    print("MULTI-HOP RAG")
    print("="*80)
    
    vectorstore = setup_vectorstore()
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3
    )
    
    demo_single_hop_limitation(vectorstore)
    demo_two_hop_rag(vectorstore, llm)
    demo_three_hop_rag(vectorstore, llm)
    demo_dynamic_multi_hop(vectorstore, llm)
    demo_multi_hop_with_path_tracking(vectorstore, llm)
    
    print("\n" + "="*80)
    print("MULTI-HOP RAG SUMMARY")
    print("="*80)
    print("""
Multi-Hop RAG Process:

1. Initial Query
2. Hop 1: Retrieve relevant docs
3. Extract intermediate information
4. Hop 2: Query using extracted info
5. Repeat until answer found
6. Synthesize final answer

Key Concepts:

1. Sequential Retrieval
   - Each hop builds on previous
   - Information flows through hops
   - Context accumulates

2. Intermediate Extraction
   - Extract entities/facts from each hop
   - Use as queries for next hop
   - Chain reasoning steps

3. Dynamic Hop Count
   - System determines when done
   - Stops when sufficient info
   - Adapts to question complexity

4. Path Tracking
   - Record reasoning steps
   - Explainable decisions
   - Debuggable process

When to Use:
✓ Complex questions needing multiple facts
✓ Questions spanning multiple entities
✓ Requires connecting disparate information
✓ Need explainable reasoning

Examples:
- "What city is X's employer based in?"
  (Find employer → Find employer's location)
- "Who created the model used in ChatGPT?"
  (ChatGPT → Model → Creator)
- "When was Y's alma mater founded?"
  (Find Y → Find school → Find founding)

Challenges:
✗ Higher latency (multiple retrievals)
✗ Error propagation across hops
✗ Determining when to stop
✗ Managing context growth

Best Practices:
✓ Limit max hops (3-5 typically)
✓ Verify intermediate extractions
✓ Track reasoning path
✓ Combine contexts carefully
✓ Handle missing information gracefully

Performance:
- Accuracy on complex Q: +40-60%
- Latency: 2-5x single-hop
- Cost: 2-4x single-hop
    """)
    print("="*80)


if __name__ == "__main__":
    main()

