"""
Cache Augmented Generation (CAG)

This demonstrates:
- Semantic caching for frequently asked questions
- Exact match caching
- Approximate match caching
- Cache invalidation strategies
- Cost and latency optimization

Target Learning: Use caching to improve RAG performance and reduce costs
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain.vectorstores import Chroma
from langchain.schema import Document
from langchain.prompts import ChatPromptTemplate
from langchain.chains import LLMChain
from typing import Optional, Dict, Tuple
import hashlib
import time
from datetime import datetime, timedelta

load_dotenv()


class ExactMatchCache:
    """Exact string match caching"""
    
    def __init__(self, ttl_seconds: int = 3600):
        self.cache = {}
        self.ttl = ttl_seconds
    
    def get(self, query: str) -> Optional[str]:
        """Get cached response"""
        key = self._hash(query)
        
        if key in self.cache:
            answer, timestamp = self.cache[key]
            
            # Check if expired
            if (datetime.now() - timestamp).seconds < self.ttl:
                return answer
            else:
                del self.cache[key]  # Remove expired
        
        return None
    
    def set(self, query: str, answer: str):
        """Cache a response"""
        key = self._hash(query)
        self.cache[key] = (answer, datetime.now())
    
    def _hash(self, text: str) -> str:
        """Hash text for cache key"""
        return hashlib.md5(text.lower().strip().encode()).hexdigest()
    
    def clear(self):
        """Clear cache"""
        self.cache.clear()


class SemanticCache:
    """Semantic similarity-based caching"""
    
    def __init__(self, embeddings, similarity_threshold: float = 0.95):
        self.vectorstore = Chroma(
            collection_name="semantic_cache",
            embedding_function=embeddings
        )
        self.threshold = similarity_threshold
        self.query_answer_map = {}
    
    def get(self, query: str) -> Optional[str]:
        """Get cached response if semantically similar query exists"""
        
        # Search for similar queries
        results = self.vectorstore.similarity_search_with_score(query, k=1)
        
        if results:
            doc, score = results[0]
            
            # Score in Chroma is distance (lower is better)
            # Convert to similarity
            if score < (1 - self.threshold):
                cached_query = doc.page_content
                if cached_query in self.query_answer_map:
                    return self.query_answer_map[cached_query]
        
        return None
    
    def set(self, query: str, answer: str):
        """Cache query-answer pair"""
        # Store query in vectorstore
        doc = Document(page_content=query, metadata={"answer_ref": query})
        self.vectorstore.add_documents([doc])
        
        # Store answer mapping
        self.query_answer_map[query] = answer
    
    def clear(self):
        """Clear cache"""
        self.vectorstore.delete_collection()
        self.query_answer_map.clear()


def demo_exact_match_cache(llm):
    """Demo 1: Exact match caching"""
    
    print("\n" + "="*80)
    print("DEMO 1: Exact Match Cache")
    print("="*80)
    
    cache = ExactMatchCache(ttl_seconds=300)
    
    query = "What is Python?"
    
    print(f"Query: {query}\n")
    
    # First call - miss
    print("Attempt 1: Cache lookup...")
    start = time.time()
    cached = cache.get(query)
    
    if cached is None:
        print("❌ Cache MISS - Calling LLM...")
        
        prompt = ChatPromptTemplate.from_template("Answer this question: {query}")
        chain = LLMChain(llm=llm, prompt=prompt)
        answer = chain.run(query=query)
        
        # Cache the answer
        cache.set(query, answer)
        print(f"✓ Response generated and cached")
    else:
        print(f"✓ Cache HIT")
        answer = cached
    
    elapsed1 = time.time() - start
    print(f"Time: {elapsed1:.2f}s")
    print(f"Answer: {answer[:100]}...\n")
    
    # Second call - hit
    print("Attempt 2: Same query...")
    start = time.time()
    cached = cache.get(query)
    
    if cached is None:
        print("❌ Cache MISS")
    else:
        print("✓ Cache HIT - No LLM call needed!")
        answer = cached
    
    elapsed2 = time.time() - start
    print(f"Time: {elapsed2:.2f}s")
    print(f"Answer: {answer[:100]}...")
    
    print(f"\n⚡ Speedup: {elapsed1/elapsed2:.1f}x faster")
    print(f"💰 Cost savings: ~100% (no LLM call)")


def demo_semantic_cache(llm, embeddings):
    """Demo 2: Semantic similarity caching"""
    
    print("\n" + "="*80)
    print("DEMO 2: Semantic Cache")
    print("="*80)
    print("Cache similar questions, not just exact matches\n")
    
    cache = SemanticCache(embeddings, similarity_threshold=0.9)
    
    # First query
    query1 = "What is machine learning?"
    print(f"Query 1: {query1}")
    
    cached = cache.get(query1)
    if cached is None:
        print("❌ Cache MISS - Generating answer...")
        prompt = ChatPromptTemplate.from_template("Answer: {query}")
        chain = LLMChain(llm=llm, prompt=prompt)
        answer = chain.run(query=query1)
        cache.set(query1, answer)
        print(f"✓ Answer cached")
    
    print(f"Answer: {answer[:80]}...\n")
    
    # Similar query (different wording)
    query2 = "Can you explain machine learning?"
    print(f"Query 2: {query2}")
    print("(Different wording, same meaning)")
    
    cached = cache.get(query2)
    if cached:
        print("✓ Cache HIT - Found semantically similar question!")
        print(f"Returning cached answer without LLM call")
        print(f"Answer: {cached[:80]}...")
    else:
        print("❌ Cache MISS")
    
    # Different query
    query3 = "What is deep learning?"
    print(f"\nQuery 3: {query3}")
    print("(Related but different topic)")
    
    cached = cache.get(query3)
    if cached:
        print("✓ Cache HIT")
    else:
        print("❌ Cache MISS - Different enough to require new answer")


def demo_cache_with_rag(llm, embeddings):
    """Demo 3: Cache + RAG combination"""
    
    print("\n" + "="*80)
    print("DEMO 3: Cache + RAG")
    print("="*80)
    print("Combine caching with RAG for best performance\n")
    
    # Setup RAG
    documents = [
        Document(page_content="LangChain is a framework for building LLM applications."),
        Document(page_content="Python is a high-level programming language."),
        Document(page_content="Machine learning enables systems to learn from data."),
    ]
    
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="cag_demo"
    )
    
    # Setup cache
    cache = SemanticCache(embeddings, similarity_threshold=0.92)
    
    def cached_rag_query(query: str) -> str:
        """RAG query with caching"""
        
        # Check cache first
        cached = cache.get(query)
        if cached:
            print("  ✓ Cache HIT - Returning cached answer")
            return cached
        
        print("  ❌ Cache MISS - Running RAG pipeline...")
        
        # RAG pipeline
        docs = vectorstore.similarity_search(query, k=2)
        context = "\n".join([doc.page_content for doc in docs])
        
        prompt = ChatPromptTemplate.from_template(
            "Context: {context}\n\nQuestion: {query}\n\nAnswer:"
        )
        chain = LLMChain(llm=llm, prompt=prompt)
        answer = chain.run(context=context, query=query)
        
        # Cache the answer
        cache.set(query, answer)
        print("  ✓ Answer cached for future use")
        
        return answer
    
    # Test queries
    queries = [
        "What is LangChain?",
        "Tell me about LangChain",  # Similar to first
        "What is Python?",
        "Explain Python programming",  # Similar to third
    ]
    
    for i, query in enumerate(queries, 1):
        print(f"\nQuery {i}: {query}")
        answer = cached_rag_query(query)
        print(f"  Answer: {answer[:60]}...")


def demo_cache_invalidation():
    """Demo 4: Cache invalidation strategies"""
    
    print("\n" + "="*80)
    print("DEMO 4: Cache Invalidation")
    print("="*80)
    
    # Time-based TTL
    print("\n1. Time-Based TTL (Time To Live)")
    cache = ExactMatchCache(ttl_seconds=2)  # 2 second TTL
    
    cache.set("test query", "test answer")
    print("   Cached answer with 2s TTL")
    
    print("   Immediate retrieval:", "HIT" if cache.get("test query") else "MISS")
    
    print("   Waiting 3 seconds...")
    time.sleep(3)
    
    print("   After TTL expired:", "HIT" if cache.get("test query") else "MISS")
    
    # Manual invalidation
    print("\n2. Manual Invalidation")
    cache = ExactMatchCache()
    cache.set("query1", "answer1")
    cache.set("query2", "answer2")
    print(f"   Cached 2 entries")
    
    cache.clear()
    print(f"   Cache cleared - all entries removed")
    
    # Conditional invalidation
    print("\n3. Conditional Invalidation (e.g., on data update)")
    print("   When knowledge base is updated:")
    print("   - Clear relevant cache entries")
    print("   - Or clear entire cache")
    print("   - Or use versioning")


def demo_cache_metrics():
    """Demo 5: Cache performance metrics"""
    
    print("\n" + "="*80)
    print("DEMO 5: Cache Metrics")
    print("="*80)
    
    class CacheWithMetrics(ExactMatchCache):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.hits = 0
            self.misses = 0
        
        def get(self, query: str) -> Optional[str]:
            result = super().get(query)
            if result:
                self.hits += 1
            else:
                self.misses += 1
            return result
        
        def hit_rate(self) -> float:
            total = self.hits + self.misses
            return self.hits / total if total > 0 else 0
        
        def get_stats(self) -> dict:
            return {
                "hits": self.hits,
                "misses": self.misses,
                "total_requests": self.hits + self.misses,
                "hit_rate": f"{self.hit_rate():.1%}",
                "cache_size": len(self.cache)
            }
    
    cache = CacheWithMetrics()
    
    # Simulate usage
    queries = [
        "query1", "query2", "query1",  # query1 repeats
        "query3", "query2", "query1",  # query1 and query2 repeat
        "query4", "query1", "query2"   # more repeats
    ]
    
    print("\nSimulating queries...")
    for query in queries:
        result = cache.get(query)
        if result is None:
            cache.set(query, f"answer_for_{query}")
    
    # Show metrics
    print("\n📊 Cache Performance Metrics:")
    stats = cache.get_stats()
    for key, value in stats.items():
        print(f"   {key}: {value}")


def main():
    """Main function"""
    
    print("="*80)
    print("CACHE AUGMENTED GENERATION (CAG)")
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
    
    demo_exact_match_cache(llm)
    demo_semantic_cache(llm, embeddings)
    demo_cache_with_rag(llm, embeddings)
    demo_cache_invalidation()
    demo_cache_metrics()
    
    print("\n" + "="*80)
    print("CACHE AUGMENTED GENERATION SUMMARY")
    print("="*80)
    print("""
CAG Architecture:

Query → Check Cache → Cache Hit? → Return Cached Answer
                          ↓ No
                    Run RAG Pipeline
                          ↓
                    Generate Answer
                          ↓
                    Cache Answer
                          ↓
                    Return Answer

Cache Types:

1. Exact Match Cache
   - Fast: O(1) lookup
   - Simple: Hash-based
   - Limited: Only exact matches
   Use: Repeated exact queries

2. Semantic Cache
   - Smart: Similar questions
   - Flexible: Paraphrasing
   - Slower: Embedding lookup
   Use: Similar question patterns

3. Hybrid Cache
   - Combined: Exact + Semantic
   - Two-tier: Fast exact, fallback semantic
   Use: Production systems

Cache Strategies:

Invalidation:
- Time-based (TTL)
- Manual/Event-driven
- LRU (Least Recently Used)
- Size-based eviction

Hit Rate Optimization:
- Normalize queries
- Adjust similarity threshold
- Pre-warm cache
- Monitor patterns

Benefits:

Performance:
⚡ Latency: 10-100x faster
💰 Cost: 90-95% reduction
🎯 Consistency: Same answers
📈 Throughput: Higher capacity

Trade-offs:

Pros:
✓ Massive speed improvement
✓ Cost reduction
✓ Reduced load on LLM
✓ Consistent responses

Cons:
✗ Stale data risk
✗ Storage overhead
✗ Cache management complexity
✗ Cold start latency

Best Practices:

1. Cache Frequently Asked Questions
   - Identify common patterns
   - Pre-warm cache
   - Monitor hit rates

2. Set Appropriate TTL
   - Stable content: Long TTL (hours/days)
   - Dynamic content: Short TTL (minutes)
   - Real-time: No cache

3. Monitor and Tune
   - Track hit/miss rates
   - Adjust thresholds
   - Analyze patterns

4. Invalidation Strategy
   - Clear on data updates
   - Version-based invalidation
   - Partial cache clears

Implementation:

```python
from langchain.cache import InMemoryCache
from langchain.globals import set_llm_cache

# Enable caching
set_llm_cache(InMemoryCache())

# Or use Redis
from langchain.cache import RedisCache
set_llm_cache(RedisCache(redis_url="redis://localhost:6379"))

# Semantic cache
from langchain.cache import GPTCache
```

Metrics to Track:
- Hit rate (target: >60%)
- Average latency (cache vs uncached)
- Cache size
- Cost savings
- Freshness/staleness

Recommended Setup:
- Exact cache for top 100 queries
- Semantic cache for variations
- TTL: 1-24 hours depending on domain
- Monitor and adjust thresholds
    """)
    print("="*80)


if __name__ == "__main__":
    main()

