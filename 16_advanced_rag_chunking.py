"""
Advanced RAG: Smart Chunking Strategies

This demonstrates different chunking approaches:
- Recursive character splitting
- Semantic chunking
- Context-preserving chunking
- Chunk size optimization

Target Learning: Understand how chunking affects RAG quality
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    TokenTextSplitter,
)
from langchain.vectorstores import Chroma
from langchain.schema import Document

load_dotenv()

# Sample document with clear sections
LONG_DOCUMENT = """
# Introduction to Large Language Models

Large Language Models (LLMs) are neural networks trained on vast amounts of text data. 
They learn patterns, grammar, facts, and reasoning abilities from this training.

## Architecture

Most modern LLMs use the Transformer architecture, introduced in 2017. The key innovation 
is the self-attention mechanism, which allows the model to weigh the importance of different 
words in a sequence.

### Attention Mechanism

The attention mechanism computes relationships between all words in a sequence simultaneously. 
This is more efficient than recurrent approaches and captures long-range dependencies better.

### Model Size

LLM sizes range from millions to hundreds of billions of parameters. Larger models generally 
perform better but require more computational resources. GPT-3 has 175 billion parameters, 
while smaller models like DistilBERT have around 66 million.

## Training Process

Training occurs in two main phases:

1. Pre-training: The model learns general language understanding from a large corpus
2. Fine-tuning: The model is adapted to specific tasks using smaller, task-specific datasets

### Pre-training Objectives

Common objectives include:
- Masked Language Modeling (BERT)
- Causal Language Modeling (GPT)
- Denoising (T5)

## Applications

LLMs excel at various tasks:
- Text generation and completion
- Question answering
- Summarization
- Translation
- Code generation
- Sentiment analysis

## Challenges

Despite their capabilities, LLMs face challenges:
- Hallucination: generating plausible but false information
- Bias: reflecting biases present in training data
- Context limits: most models have token limits (4K-32K tokens)
- Computational cost: training and running large models is expensive

## Future Directions

Research continues on:
- Efficiency improvements
- Better reasoning capabilities
- Reduced hallucination
- Multimodal models (text, images, audio)
"""


def demo_recursive_chunking():
    """Demo 1: Recursive character splitting"""
    
    print("\n" + "="*80)
    print("DEMO 1: Recursive Character Text Splitter")
    print("="*80)
    print("Tries to split on paragraphs, then sentences, then words")
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    
    chunks = splitter.split_text(LONG_DOCUMENT)
    
    print(f"\nCreated {len(chunks)} chunks")
    print("\nFirst 3 chunks:")
    for i, chunk in enumerate(chunks[:3], 1):
        print(f"\n--- Chunk {i} ({len(chunk)} chars) ---")
        print(chunk[:150] + "..." if len(chunk) > 150 else chunk)


def demo_character_chunking():
    """Demo 2: Simple character splitting"""
    
    print("\n" + "="*80)
    print("DEMO 2: Character Text Splitter")
    print("="*80)
    print("Simple splitting on a single separator")
    
    splitter = CharacterTextSplitter(
        separator="\n\n",  # Split on double newline (paragraphs)
        chunk_size=300,
        chunk_overlap=50,
        length_function=len,
    )
    
    chunks = splitter.split_text(LONG_DOCUMENT)
    
    print(f"\nCreated {len(chunks)} chunks")
    print("\nFirst 2 chunks:")
    for i, chunk in enumerate(chunks[:2], 1):
        print(f"\n--- Chunk {i} ({len(chunk)} chars) ---")
        print(chunk[:150] + "..." if len(chunk) > 150 else chunk)


def demo_token_chunking():
    """Demo 3: Token-based splitting"""
    
    print("\n" + "="*80)
    print("DEMO 3: Token Text Splitter")
    print("="*80)
    print("Split based on token count (better for LLM context limits)")
    
    splitter = TokenTextSplitter(
        chunk_size=100,  # 100 tokens per chunk
        chunk_overlap=20,
    )
    
    chunks = splitter.split_text(LONG_DOCUMENT)
    
    print(f"\nCreated {len(chunks)} chunks")
    print("\nFirst 2 chunks:")
    for i, chunk in enumerate(chunks[:2], 1):
        print(f"\n--- Chunk {i} ---")
        print(chunk[:150] + "..." if len(chunk) > 150 else chunk)


def demo_context_preserving():
    """Demo 4: Context-preserving chunking with metadata"""
    
    print("\n" + "="*80)
    print("DEMO 4: Context-Preserving Chunking")
    print("="*80)
    print("Add metadata to preserve document structure")
    
    # Split by sections
    sections = LONG_DOCUMENT.split("\n## ")
    
    documents = []
    for i, section in enumerate(sections):
        if not section.strip():
            continue
            
        # Extract section title
        lines = section.strip().split("\n")
        title = lines[0].replace("#", "").strip()
        content = "\n".join(lines[1:])
        
        # Create document with metadata
        doc = Document(
            page_content=content.strip(),
            metadata={
                "section": title,
                "section_number": i,
                "doc_type": "technical",
                "topic": "LLMs"
            }
        )
        documents.append(doc)
    
    print(f"\nCreated {len(documents)} section-based chunks")
    print("\nChunks with metadata:")
    for i, doc in enumerate(documents[:3], 1):
        print(f"\n--- Chunk {i} ---")
        print(f"Metadata: {doc.metadata}")
        preview = doc.page_content[:100].replace('\n', ' ')
        print(f"Content: {preview}...")


def demo_hierarchical_chunking():
    """Demo 5: Hierarchical chunking"""
    
    print("\n" + "="*80)
    print("DEMO 5: Hierarchical Chunking")
    print("="*80)
    print("Create chunks at multiple levels of granularity")
    
    # Level 1: Large chunks (sections)
    large_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n## ", "\n### "]
    )
    
    # Level 2: Medium chunks (paragraphs)
    medium_splitter = RecursiveCharacterTextSplitter(
        chunk_size=250,
        chunk_overlap=30,
        separators=["\n\n", "\n"]
    )
    
    # Level 3: Small chunks (sentences)
    small_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20,
        separators=[". ", " "]
    )
    
    large_chunks = large_splitter.split_text(LONG_DOCUMENT)
    medium_chunks = medium_splitter.split_text(LONG_DOCUMENT)
    small_chunks = small_splitter.split_text(LONG_DOCUMENT)
    
    print(f"\nLarge chunks: {len(large_chunks)}")
    print(f"Medium chunks: {len(medium_chunks)}")
    print(f"Small chunks: {len(small_chunks)}")
    
    print("\nHierarchical structure:")
    print(f"  Large (sections): {large_chunks[0][:80]}...")
    print(f"  Medium (paragraphs): {medium_chunks[0][:80]}...")
    print(f"  Small (sentences): {small_chunks[0][:80]}...")


def demo_smart_chunking_with_rag():
    """Demo 6: Complete RAG with optimized chunking"""
    
    print("\n" + "="*80)
    print("DEMO 6: RAG with Optimized Chunking")
    print("="*80)
    
    # Use recursive splitter with optimized parameters
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,  # Optimal for context
        chunk_overlap=50,  # Preserve context between chunks
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    
    # Split and create documents with metadata
    chunks = splitter.split_text(LONG_DOCUMENT)
    documents = []
    
    for i, chunk in enumerate(chunks):
        # Determine section from content
        section = "intro"
        if "Architecture" in chunk:
            section = "architecture"
        elif "Training" in chunk:
            section = "training"
        elif "Applications" in chunk:
            section = "applications"
        elif "Challenges" in chunk:
            section = "challenges"
        
        doc = Document(
            page_content=chunk,
            metadata={
                "chunk_id": i,
                "section": section,
                "chunk_size": len(chunk)
            }
        )
        documents.append(doc)
    
    print(f"\nCreated {len(documents)} optimized chunks")
    
    # Create vector store
    embeddings = OllamaEmbeddings(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="optimized_chunks"
    )
    
    # Test retrieval
    query = "What are the challenges with LLMs?"
    print(f"\nQuery: {query}")
    print("\nRetrieved chunks:")
    
    results = vectorstore.similarity_search(query, k=3)
    for i, doc in enumerate(results, 1):
        print(f"\n{i}. Section: {doc.metadata['section']}")
        print(f"   {doc.page_content[:100]}...")


def main():
    """Main function"""
    
    print("="*80)
    print("ADVANCED RAG: CHUNKING STRATEGIES")
    print("="*80)
    
    demo_recursive_chunking()
    demo_character_chunking()
    demo_token_chunking()
    demo_context_preserving()
    demo_hierarchical_chunking()
    demo_smart_chunking_with_rag()
    
    print("\n" + "="*80)
    print("CHUNKING BEST PRACTICES")
    print("="*80)
    print("""
Choosing the Right Chunking Strategy:

1. Recursive Character Splitter (Most Common)
   ✓ Tries multiple separators
   ✓ Good for general text
   ✓ Preserves semantic units
   
2. Character Splitter
   ✓ Simple and fast
   ✓ Good for structured documents
   ✓ Use when you know the structure
   
3. Token Splitter
   ✓ Respects LLM token limits
   ✓ Good for cost optimization
   ✓ More predictable chunk sizes

4. Context-Preserving
   ✓ Add metadata
   ✓ Preserve document structure
   ✓ Enable metadata filtering

5. Hierarchical
   ✓ Multiple granularity levels
   ✓ Better retrieval precision
   ✓ More flexible search

Chunk Size Guidelines:
- Too small (< 100 chars): Loses context
- Too large (> 1000 chars): Too much irrelevant info
- Sweet spot: 200-500 characters
- Overlap: 10-20% of chunk size

Metadata to Include:
- Document source
- Section/chapter
- Creation date
- Author/category
- Chunk position
    """)
    print("="*80)


if __name__ == "__main__":
    main()

