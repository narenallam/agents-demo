"""
Graph RAG with Neo4j

This demonstrates:
- Creating knowledge graphs from documents
- Storing in Neo4j graph database
- Graph-based retrieval
- Relationship-aware querying
- Cypher query generation

Target Learning: Use graph databases for RAG
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain.prompts import ChatPromptTemplate
from langchain.chains import LLMChain
from typing import List, Dict, Tuple

load_dotenv()

# Simulated Neo4j operations (install py2neo or neo4j driver for real implementation)
class SimulatedNeo4jGraph:
    """Simulated Neo4j graph for demonstration"""
    
    def __init__(self):
        self.nodes = []
        self.relationships = []
    
    def add_node(self, label: str, properties: dict):
        """Add a node to the graph"""
        node_id = len(self.nodes)
        self.nodes.append({
            "id": node_id,
            "label": label,
            "properties": properties
        })
        return node_id
    
    def add_relationship(self, from_id: int, to_id: int, rel_type: str, properties: dict = None):
        """Add a relationship between nodes"""
        self.relationships.append({
            "from": from_id,
            "to": to_id,
            "type": rel_type,
            "properties": properties or {}
        })
    
    def query(self, cypher_query: str) -> List[Dict]:
        """Simulate Cypher query execution"""
        # Simplified: Return relevant nodes/relationships
        results = []
        
        if "MATCH" in cypher_query:
            # Return some nodes for demonstration
            for node in self.nodes[:3]:
                results.append(node)
        
        return results
    
    def get_neighbors(self, node_id: int, direction: str = "both") -> List[Dict]:
        """Get neighboring nodes"""
        neighbors = []
        
        for rel in self.relationships:
            if direction in ["outgoing", "both"] and rel["from"] == node_id:
                neighbor = next(n for n in self.nodes if n["id"] == rel["to"])
                neighbors.append({
                    "node": neighbor,
                    "relationship": rel["type"]
                })
            elif direction in ["incoming", "both"] and rel["to"] == node_id:
                neighbor = next(n for n in self.nodes if n["id"] == rel["from"])
                neighbors.append({
                    "node": neighbor,
                    "relationship": rel["type"]
                })
        
        return neighbors


def demo_knowledge_graph_creation():
    """Demo 1: Create knowledge graph from text"""
    
    print("\n" + "="*80)
    print("DEMO 1: Knowledge Graph Creation")
    print("="*80)
    
    text = """
    OpenAI is an AI research company founded in 2015. Sam Altman is the CEO of OpenAI.
    OpenAI developed GPT-4, which is a large language model. GPT-4 was released in March 2023.
    ChatGPT uses GPT models and has millions of users worldwide.
    """
    
    print(f"Source text:\n{text}\n")
    
    graph = SimulatedNeo4jGraph()
    
    # Create nodes
    print("Creating nodes...")
    openai_id = graph.add_node("Organization", {"name": "OpenAI", "type": "AI Research Company"})
    sam_id = graph.add_node("Person", {"name": "Sam Altman", "role": "CEO"})
    gpt4_id = graph.add_node("Product", {"name": "GPT-4", "type": "Language Model"})
    chatgpt_id = graph.add_node("Product", {"name": "ChatGPT", "type": "AI Assistant"})
    
    # Create relationships
    print("Creating relationships...")
    graph.add_relationship(sam_id, openai_id, "CEO_OF")
    graph.add_relationship(openai_id, gpt4_id, "DEVELOPED")
    graph.add_relationship(openai_id, chatgpt_id, "DEVELOPED")
    graph.add_relationship(chatgpt_id, gpt4_id, "USES")
    graph.add_relationship(openai_id, openai_id, "FOUNDED_IN", {"year": 2015})
    graph.add_relationship(gpt4_id, gpt4_id, "RELEASED_IN", {"date": "March 2023"})
    
    print(f"\n✓ Created graph with {len(graph.nodes)} nodes and {len(graph.relationships)} relationships")
    
    # Visualize structure
    print("\nGraph Structure:")
    print("Nodes:")
    for node in graph.nodes:
        print(f"  - {node['label']}: {node['properties']}")
    
    print("\nRelationships:")
    for rel in graph.relationships:
        from_node = graph.nodes[rel['from']]
        to_node = graph.nodes[rel['to']]
        print(f"  - {from_node['properties'].get('name', 'Node')} -{rel['type']}-> {to_node['properties'].get('name', 'Node')}")


def demo_graph_based_retrieval():
    """Demo 2: Retrieve information using graph structure"""
    
    print("\n" + "="*80)
    print("DEMO 2: Graph-Based Retrieval")
    print("="*80)
    
    graph = SimulatedNeo4jGraph()
    
    # Build graph
    python_id = graph.add_node("Language", {"name": "Python", "type": "Programming Language"})
    django_id = graph.add_node("Framework", {"name": "Django", "type": "Web Framework"})
    flask_id = graph.add_node("Framework", {"name": "Flask", "type": "Web Framework"})
    guido_id = graph.add_node("Person", {"name": "Guido van Rossum", "role": "Creator"})
    
    graph.add_relationship(guido_id, python_id, "CREATED")
    graph.add_relationship(django_id, python_id, "BUILT_WITH")
    graph.add_relationship(flask_id, python_id, "BUILT_WITH")
    
    print("Graph created: Python ecosystem\n")
    
    # Query 1: Find what Python is used for
    print("Query 1: What frameworks are built with Python?")
    python_node = next(n for n in graph.nodes if n['properties'].get('name') == 'Python')
    neighbors = graph.get_neighbors(python_node['id'], direction="incoming")
    
    print("Results:")
    for n in neighbors:
        if n['relationship'] == 'BUILT_WITH':
            print(f"  - {n['node']['properties']['name']} ({n['node']['properties']['type']})")
    
    # Query 2: Find creator
    print("\nQuery 2: Who created Python?")
    neighbors = graph.get_neighbors(python_node['id'], direction="incoming")
    
    for n in neighbors:
        if n['relationship'] == 'CREATED':
            print(f"  - {n['node']['properties']['name']}")


def demo_multi_hop_graph_query():
    """Demo 3: Multi-hop queries on graph"""
    
    print("\n" + "="*80)
    print("DEMO 3: Multi-Hop Graph Queries")
    print("="*80)
    
    graph = SimulatedNeo4jGraph()
    
    # Create a more complex graph
    company_id = graph.add_node("Company", {"name": "TechCorp"})
    ceo_id = graph.add_node("Person", {"name": "Alice Smith", "role": "CEO"})
    product_id = graph.add_node("Product", {"name": "CloudAPI"})
    tech_id = graph.add_node("Technology", {"name": "REST"})
    city_id = graph.add_node("Location", {"name": "San Francisco"})
    
    graph.add_relationship(ceo_id, company_id, "CEO_OF")
    graph.add_relationship(company_id, product_id, "PRODUCES")
    graph.add_relationship(product_id, tech_id, "USES")
    graph.add_relationship(company_id, city_id, "LOCATED_IN")
    
    print("Complex graph created\n")
    
    # Multi-hop query: CEO -> Company -> Location
    print("Query: Where is the company that Alice Smith leads located?")
    print("Path: Alice -> CEO_OF -> Company -> LOCATED_IN -> Location")
    
    # Hop 1
    alice_node = next(n for n in graph.nodes if n['properties'].get('name') == 'Alice Smith')
    hop1 = graph.get_neighbors(alice_node['id'], direction="outgoing")
    
    # Hop 2
    company_node = next(n['node'] for n in hop1 if n['relationship'] == 'CEO_OF')
    hop2 = graph.get_neighbors(company_node['id'], direction="outgoing")
    
    # Find location
    location = next(n['node'] for n in hop2 if n['relationship'] == 'LOCATED_IN')
    
    print(f"Answer: {location['properties']['name']}")


def demo_cypher_query_generation(llm):
    """Demo 4: Generate Cypher queries with LLM"""
    
    print("\n" + "="*80)
    print("DEMO 4: LLM-Generated Cypher Queries")
    print("="*80)
    
    # Schema description
    schema = """
    Nodes:
    - Person (properties: name, role)
    - Company (properties: name, industry)
    - Product (properties: name, type)
    
    Relationships:
    - (Person)-[:WORKS_AT]->(Company)
    - (Person)-[:CEO_OF]->(Company)
    - (Company)-[:PRODUCES]->(Product)
    """
    
    print(f"Graph Schema:\n{schema}\n")
    
    cypher_prompt = ChatPromptTemplate.from_template("""
Given this graph schema:
{schema}

Generate a Cypher query to answer this question:
{question}

Cypher query:""")
    
    chain = LLMChain(llm=llm, prompt=cypher_prompt)
    
    questions = [
        "Find all products produced by companies",
        "Who is the CEO of any company?",
        "List all people and where they work"
    ]
    
    for question in questions:
        print(f"Question: {question}")
        cypher = chain.run(schema=schema, question=question)
        print(f"Generated Cypher:\n{cypher}\n")


def demo_graph_rag_qa(llm):
    """Demo 5: Graph RAG for Q&A"""
    
    print("\n" + "="*80)
    print("DEMO 5: Graph RAG Q&A")
    print("="*80)
    
    graph = SimulatedNeo4jGraph()
    
    # Build knowledge graph
    ml_id = graph.add_node("Concept", {"name": "Machine Learning", "description": "Field of AI"})
    dl_id = graph.add_node("Concept", {"name": "Deep Learning", "description": "Subset of ML using neural networks"})
    nn_id = graph.add_node("Concept", {"name": "Neural Networks", "description": "Computing systems inspired by biological brains"})
    
    graph.add_relationship(dl_id, ml_id, "SUBSET_OF")
    graph.add_relationship(dl_id, nn_id, "USES")
    
    print("Knowledge graph created\n")
    
    # Query
    question = "What is deep learning and how does it relate to machine learning?"
    print(f"Question: {question}\n")
    
    # Find relevant nodes
    print("Step 1: Find relevant nodes")
    dl_node = next(n for n in graph.nodes if 'Deep Learning' in n['properties'].get('name', ''))
    print(f"Found: {dl_node['properties']['name']}")
    
    # Get relationships
    print("\nStep 2: Get relationships")
    neighbors = graph.get_neighbors(dl_node['id'])
    
    context_parts = [f"{dl_node['properties']['name']}: {dl_node['properties']['description']}"]
    
    for n in neighbors:
        rel_type = n['relationship']
        neighbor_name = n['node']['properties']['name']
        neighbor_desc = n['node']['properties'].get('description', '')
        
        context_parts.append(f"{neighbor_name}: {neighbor_desc}")
        context_parts.append(f"Relationship: Deep Learning {rel_type} {neighbor_name}")
    
    context = "\n".join(context_parts)
    print(f"Context from graph:\n{context}\n")
    
    # Generate answer
    print("Step 3: Generate answer")
    answer_prompt = ChatPromptTemplate.from_template("""
Using the following knowledge graph information:

{context}

Answer this question: {question}

Answer:""")
    
    chain = LLMChain(llm=llm, prompt=answer_prompt)
    answer = chain.run(context=context, question=question)
    
    print(f"Answer: {answer}")


def main():
    """Main function"""
    
    print("="*80)
    print("GRAPH RAG WITH NEO4J")
    print("="*80)
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3
    )
    
    demo_knowledge_graph_creation()
    demo_graph_based_retrieval()
    demo_multi_hop_graph_query()
    demo_cypher_query_generation(llm)
    demo_graph_rag_qa(llm)
    
    print("\n" + "="*80)
    print("GRAPH RAG SUMMARY")
    print("="*80)
    print("""
Graph RAG vs Vector RAG:

Vector RAG:
✓ Semantic similarity
✓ Fast approximate search
✗ No explicit relationships
✗ Can't traverse connections

Graph RAG:
✓ Explicit relationships
✓ Multi-hop reasoning
✓ Structured knowledge
✗ More complex queries
✗ Requires graph construction

Graph Components:

1. Nodes (Entities)
   - People, Organizations, Concepts
   - Properties: attributes
   - Labels: types

2. Relationships (Edges)
   - Directional connections
   - Typed (CEO_OF, USES, etc.)
   - Can have properties

3. Queries (Cypher)
   - Graph query language
   - Pattern matching
   - Traversal operations

Graph RAG Process:

1. Extract Entities & Relationships
   - NER (Named Entity Recognition)
   - Relation extraction
   - LLM-based extraction

2. Build Knowledge Graph
   - Create nodes
   - Create relationships
   - Store in Neo4j

3. Query Graph
   - Find relevant subgraph
   - Traverse relationships
   - Extract context

4. Generate Answer
   - Use graph context
   - LLM generates response
   - Include relationship info

Use Cases:
✓ Complex entity relationships
✓ Multi-hop reasoning needed
✓ Structured knowledge domains
✓ Compliance/lineage tracking
✓ Recommendation systems

Setup Neo4j:
```bash
# Docker
docker run -p 7474:7474 -p 7687:7687 neo4j

# Python driver
pip install neo4j

# LangChain integration
from langchain.graphs import Neo4jGraph
graph = Neo4jGraph(
    url="bolt://localhost:7687",
    username="neo4j",
    password="password"
)
```

Cypher Examples:
```cypher
// Find all products
MATCH (p:Product) RETURN p

// Find CEO
MATCH (person:Person)-[:CEO_OF]->(company:Company)
RETURN person.name, company.name

// Multi-hop
MATCH (p:Person)-[:CEO_OF]->(c:Company)-[:LOCATED_IN]->(loc:Location)
RETURN p.name, loc.name
```

Performance:
- Query latency: 10-100ms (vs 50-200ms vector)
- Multi-hop: Native support (vs multiple retrievals)
- Relationship queries: Excellent (vs not possible)
    """)
    print("="*80)


if __name__ == "__main__":
    main()

