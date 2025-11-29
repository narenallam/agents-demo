"""
Contextual RAG

This demonstrates:
- Adding context to chunks during indexing
- Parent-child document relationships
- Contextual chunk headers
- Sentence window retrieval

Target Learning: Improve retrieval by preserving document context
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.schema import Document
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore
from typing import List

load_dotenv()

# Long document with sections
LONG_DOC = """# Machine Learning Guide

## Introduction
Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience. It focuses on developing computer programs that can access data and use it to learn for themselves.

## Types of Machine Learning

### Supervised Learning
In supervised learning, the algorithm learns from labeled training data. The model is trained on a dataset where the correct answers are already known. Common algorithms include linear regression, logistic regression, decision trees, and neural networks.

### Unsupervised Learning
Unsupervised learning works with unlabeled data. The algorithm tries to find patterns and relationships in the data without pre-existing labels. Clustering and dimensionality reduction are common tasks.

### Reinforcement Learning
Reinforcement learning involves an agent that learns to make decisions by performing actions and receiving rewards or penalties. The agent learns through trial and error to maximize cumulative reward.

## Key Concepts

### Training and Testing
The dataset is typically split into training data (used to build the model) and testing data (used to evaluate the model). A common split is 80% training and 20% testing.

### Overfitting and Underfitting
Overfitting occurs when a model learns the training data too well, including noise and outliers, performing poorly on new data. Underfitting happens when the model is too simple to capture the underlying patterns.

### Feature Engineering
Feature engineering is the process of selecting, modifying, and creating features from raw data to improve model performance. It's one of the most important steps in machine learning.

## Applications
Machine learning is used in recommendation systems, fraud detection, image recognition, natural language processing, autonomous vehicles, and many other domains.
"""


def demo_naive_chunking():
    """Demo 1: Naive chunking loses context"""
    
    print("\n" + "="*80)
    print("DEMO 1: Naive Chunking (Loses Context)")
    print("="*80)
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )
    
    chunks = splitter.split_text(LONG_DOC)
    
    print(f"\nCreated {len(chunks)} chunks\n")
    print("Example chunks (notice missing context):")
    for i, chunk in enumerate(chunks[3:6], 4):
        print(f"\nChunk {i}:")
        print(chunk[:150] + "...")
        print("❌ Missing: Section header, document title, topic context")


def demo_contextual_headers():
    """Demo 2: Add contextual headers to chunks"""
    
    print("\n" + "="*80)
    print("DEMO 2: Contextual Headers")
    print("="*80)
    print("Add document context to each chunk\n")
    
    # Parse document structure
    lines = LONG_DOC.split('\n')
    
    current_h1 = ""
    current_h2 = ""
    current_h3 = ""
    
    chunks_with_context = []
    current_chunk = []
    
    for line in lines:
        if line.startswith('# '):
            current_h1 = line.replace('# ', '')
            current_h2 = ""
            current_h3 = ""
        elif line.startswith('## '):
            current_h2 = line.replace('## ', '')
            current_h3 = ""
        elif line.startswith('### '):
            current_h3 = line.replace('### ', '')
        
        current_chunk.append(line)
        
        # Create chunk with context every ~200 chars
        if len('\n'.join(current_chunk)) > 200:
            # Build context header
            context_header = f"Document: {current_h1}"
            if current_h2:
                context_header += f" > Section: {current_h2}"
            if current_h3:
                context_header += f" > Subsection: {current_h3}"
            
            chunk_text = '\n'.join(current_chunk)
            chunk_with_context = f"{context_header}\n\n{chunk_text}"
            chunks_with_context.append(chunk_with_context)
            current_chunk = []
    
    print(f"Created {len(chunks_with_context)} contextual chunks\n")
    print("Example chunk with context:")
    print(chunks_with_context[2][:300] + "...")
    print("\n✓ Includes: Document path, section hierarchy")


def demo_sentence_window():
    """Demo 3: Sentence window retrieval"""
    
    print("\n" + "="*80)
    print("DEMO 3: Sentence Window Retrieval")
    print("="*80)
    print("Retrieve sentence, return with surrounding context\n")
    
    # Split into sentences
    sentences = [s.strip() + '.' for s in LONG_DOC.split('.') if s.strip()]
    
    print(f"Document has {len(sentences)} sentences\n")
    
    # Simulate: Find relevant sentence
    query = "What is overfitting?"
    print(f"Query: {query}")
    
    # Find matching sentence (simplified)
    matching_idx = next(i for i, s in enumerate(sentences) if 'overfitting' in s.lower())
    
    print(f"\nFound match at sentence {matching_idx}:")
    print(f"→ {sentences[matching_idx]}")
    
    # Return with window
    window_size = 2
    start = max(0, matching_idx - window_size)
    end = min(len(sentences), matching_idx + window_size + 1)
    
    window_context = ' '.join(sentences[start:end])
    
    print(f"\nWith {window_size}-sentence window:")
    print(window_context[:300] + "...")
    print("\n✓ Provides surrounding context for better understanding")


def demo_parent_child_retrieval():
    """Demo 4: Parent-child document retrieval"""
    
    print("\n" + "="*80)
    print("DEMO 4: Parent-Child Retrieval")
    print("="*80)
    print("Retrieve small chunks, return larger parent documents\n")
    
    embeddings = OllamaEmbeddings(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    
    # Parent splitter (large chunks)
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=400)
    
    # Child splitter (small chunks for retrieval)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=100)
    
    # Create parent documents
    parent_docs = parent_splitter.create_documents([LONG_DOC])
    
    print(f"Created {len(parent_docs)} parent documents")
    
    # Vectorstore for child chunks
    vectorstore = Chroma(
        collection_name="child_chunks",
        embedding_function=embeddings
    )
    
    # Store for parent documents
    store = InMemoryStore()
    
    # Create retriever
    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=store,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
    )
    
    # Add documents
    retriever.add_documents(parent_docs)
    
    print(f"Indexed with smaller child chunks")
    
    # Retrieve
    query = "What are the types of machine learning?"
    print(f"\nQuery: {query}")
    
    results = retriever.get_relevant_documents(query)
    
    print(f"\nRetrieved {len(results)} parent documents:")
    for i, doc in enumerate(results[:2], 1):
        print(f"\n{i}. {doc.page_content[:200]}...")
        print(f"   (Full parent context, not just matching child chunk)")


def demo_hierarchical_context():
    """Demo 5: Hierarchical context preservation"""
    
    print("\n" + "="*80)
    print("DEMO 5: Hierarchical Context")
    print("="*80)
    print("Preserve document hierarchy in metadata\n")
    
    # Parse document with hierarchy
    docs = []
    current_section = {"h1": "", "h2": "", "h3": ""}
    content_buffer = []
    
    for line in LONG_DOC.split('\n'):
        if line.startswith('# '):
            if content_buffer:
                docs.append(create_doc_with_metadata(content_buffer, current_section))
                content_buffer = []
            current_section["h1"] = line.replace('# ', '').strip()
            current_section["h2"] = ""
            current_section["h3"] = ""
        elif line.startswith('## '):
            if content_buffer:
                docs.append(create_doc_with_metadata(content_buffer, current_section))
                content_buffer = []
            current_section["h2"] = line.replace('## ', '').strip()
            current_section["h3"] = ""
        elif line.startswith('### '):
            if content_buffer:
                docs.append(create_doc_with_metadata(content_buffer, current_section))
                content_buffer = []
            current_section["h3"] = line.replace('### ', '').strip()
        elif line.strip():
            content_buffer.append(line)
    
    if content_buffer:
        docs.append(create_doc_with_metadata(content_buffer, current_section))
    
    print(f"Created {len(docs)} hierarchical documents\n")
    print("Example with metadata:")
    for doc in docs[:2]:
        print(f"\nContent: {doc.page_content[:100]}...")
        print(f"Metadata: {doc.metadata}")


def create_doc_with_metadata(content: List[str], section: dict) -> Document:
    """Create document with hierarchical metadata"""
    return Document(
        page_content='\n'.join(content),
        metadata={
            "document": section["h1"],
            "section": section["h2"],
            "subsection": section["h3"],
            "hierarchy": f"{section['h1']} > {section['h2']} > {section['h3']}"
        }
    )


def main():
    """Main function"""
    
    print("="*80)
    print("CONTEXTUAL RAG")
    print("="*80)
    
    demo_naive_chunking()
    demo_contextual_headers()
    demo_sentence_window()
    demo_parent_child_retrieval()
    demo_hierarchical_context()
    
    print("\n" + "="*80)
    print("CONTEXTUAL RAG SUMMARY")
    print("="*80)
    print("""
Context Preservation Strategies:

1. Contextual Headers
   - Add document/section info to chunks
   - Preserves hierarchy
   - Better for filtering
   Example: "Doc: X > Section: Y > Content"

2. Sentence Window
   - Retrieve precise sentence
   - Return with surrounding sentences
   - Balance precision and context

3. Parent-Child Retrieval
   - Index small chunks (precision)
   - Return large chunks (context)
   - Best of both worlds

4. Hierarchical Metadata
   - Store document structure
   - Enable hierarchical filtering
   - Preserve relationships

5. Contextual Embeddings
   - Embed chunks with context
   - Better semantic search
   - Maintains meaning

Why Context Matters:

Problem with Naive Chunking:
❌ Chunk: "It uses neural networks"
   Missing: What "it" refers to

With Context:
✓ "Deep Learning > Definition: It uses neural networks"
   Clear what "it" refers to

Benefits:
✓ Better retrieval accuracy
✓ Clearer chunk meaning
✓ Easier filtering
✓ Improved generation quality

Trade-offs:
- Storage: +20-50% (due to context)
- Indexing time: +30-40%
- Quality improvement: +15-30%

Best Practices:
1. Add section headers to chunks
2. Use parent-child for long docs
3. Store hierarchy in metadata
4. Consider sentence windows
5. Test chunk sizes with context

Recommended Approach:
- Short docs: Contextual headers
- Long docs: Parent-child retrieval
- Structured docs: Hierarchical metadata
- Mixed: Combination approach
    """)
    print("="*80)


if __name__ == "__main__":
    main()

