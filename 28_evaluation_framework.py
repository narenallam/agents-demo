"""
Comprehensive Evaluation Framework for RAG Systems

This demonstrates:
- Creating evaluation datasets
- Multiple evaluation metrics (accuracy, relevance, faithfulness)
- Automated evaluation with LLM-as-judge
- Human evaluation setup
- A/B testing framework
- Performance benchmarking

Target Learning: Build robust evaluation systems for production RAG
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain.vectorstores import Chroma
from langchain.schema import Document
from langchain.prompts import ChatPromptTemplate
from langchain.chains import LLMChain, RetrievalQA
from typing import List, Dict, Tuple
import json
from dataclasses import dataclass, asdict
from enum import Enum

load_dotenv()


class MetricType(Enum):
    """Evaluation metric types"""
    ACCURACY = "accuracy"
    RELEVANCE = "relevance"
    FAITHFULNESS = "faithfulness"
    COHERENCE = "coherence"
    COMPLETENESS = "completeness"


@dataclass
class EvaluationExample:
    """Single evaluation example"""
    question: str
    ground_truth_answer: str
    context: str = ""
    metadata: Dict = None
    
    def to_dict(self):
        return asdict(self)


@dataclass
class EvaluationResult:
    """Evaluation result for a single example"""
    question: str
    generated_answer: str
    ground_truth: str
    retrieved_context: str
    scores: Dict[str, float]  # metric_name -> score
    passed: bool
    errors: List[str]
    
    def to_dict(self):
        return asdict(self)


class EvaluationDataset:
    """Manage evaluation datasets"""
    
    def __init__(self, name: str):
        self.name = name
        self.examples: List[EvaluationExample] = []
    
    def add_example(self, question: str, answer: str, context: str = "", metadata: Dict = None):
        """Add an evaluation example"""
        example = EvaluationExample(
            question=question,
            ground_truth_answer=answer,
            context=context,
            metadata=metadata or {}
        )
        self.examples.append(example)
    
    def save(self, filepath: str):
        """Save dataset to file"""
        data = {
            "name": self.name,
            "examples": [ex.to_dict() for ex in self.examples]
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, filepath: str):
        """Load dataset from file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        dataset = cls(data['name'])
        for ex in data['examples']:
            dataset.examples.append(EvaluationExample(**ex))
        
        return dataset
    
    def __len__(self):
        return len(self.examples)


class LLMEvaluator:
    """LLM-as-a-judge evaluator"""
    
    def __init__(self, llm):
        self.llm = llm
    
    def evaluate_relevance(self, question: str, answer: str) -> Tuple[float, str]:
        """Evaluate answer relevance to question"""
        
        prompt = ChatPromptTemplate.from_template("""
Evaluate if the answer is relevant to the question.

Question: {question}
Answer: {answer}

Rate the relevance on a scale of 0-10 where:
- 0: Completely irrelevant
- 5: Partially relevant
- 10: Perfectly relevant

Provide your rating and brief reasoning.

Format:
Score: [0-10]
Reasoning: [your explanation]
""")
        
        chain = LLMChain(llm=self.llm, prompt=prompt)
        response = chain.run(question=question, answer=answer)
        
        # Parse score
        try:
            score_line = [line for line in response.split('\n') if 'Score:' in line][0]
            score = float(score_line.split(':')[1].strip())
            score = max(0, min(10, score)) / 10  # Normalize to 0-1
        except:
            score = 0.5  # Default if parsing fails
        
        return score, response
    
    def evaluate_faithfulness(self, answer: str, context: str) -> Tuple[float, str]:
        """Evaluate if answer is faithful to context"""
        
        prompt = ChatPromptTemplate.from_template("""
Evaluate if the answer is faithful to the context (doesn't hallucinate).

Context: {context}
Answer: {answer}

Rate the faithfulness on a scale of 0-10 where:
- 0: Completely unfaithful, many hallucinations
- 5: Partially faithful, some unsupported claims
- 10: Perfectly faithful, all claims supported by context

Format:
Score: [0-10]
Reasoning: [your explanation]
""")
        
        chain = LLMChain(llm=self.llm, prompt=prompt)
        response = chain.run(context=context, answer=answer)
        
        try:
            score_line = [line for line in response.split('\n') if 'Score:' in line][0]
            score = float(score_line.split(':')[1].strip())
            score = max(0, min(10, score)) / 10
        except:
            score = 0.5
        
        return score, response
    
    def evaluate_coherence(self, answer: str) -> Tuple[float, str]:
        """Evaluate answer coherence and clarity"""
        
        prompt = ChatPromptTemplate.from_template("""
Evaluate the coherence and clarity of this answer.

Answer: {answer}

Rate on a scale of 0-10 where:
- 0: Incoherent, unclear
- 5: Somewhat clear but could be better
- 10: Very clear and well-structured

Format:
Score: [0-10]
Reasoning: [your explanation]
""")
        
        chain = LLMChain(llm=self.llm, prompt=prompt)
        response = chain.run(answer=answer)
        
        try:
            score_line = [line for line in response.split('\n') if 'Score:' in line][0]
            score = float(score_line.split(':')[1].strip())
            score = max(0, min(10, score)) / 10
        except:
            score = 0.5
        
        return score, response
    
    def evaluate_completeness(self, answer: str, ground_truth: str) -> Tuple[float, str]:
        """Evaluate if answer is complete compared to ground truth"""
        
        prompt = ChatPromptTemplate.from_template("""
Compare the generated answer with the ground truth.

Ground Truth: {ground_truth}
Generated Answer: {answer}

Rate completeness on a scale of 0-10 where:
- 0: Missing all key information
- 5: Has some key information but incomplete
- 10: Covers all key points from ground truth

Format:
Score: [0-10]
Reasoning: [your explanation]
""")
        
        chain = LLMChain(llm=self.llm, prompt=prompt)
        response = chain.run(ground_truth=ground_truth, answer=answer)
        
        try:
            score_line = [line for line in response.split('\n') if 'Score:' in line][0]
            score = float(score_line.split(':')[1].strip())
            score = max(0, min(10, score)) / 10
        except:
            score = 0.5
        
        return score, response


def create_sample_dataset() -> EvaluationDataset:
    """Create a sample evaluation dataset"""
    
    dataset = EvaluationDataset("ML_Basics_QA")
    
    # Add examples
    dataset.add_example(
        question="What is supervised learning?",
        answer="Supervised learning is a machine learning approach where the model learns from labeled training data. The algorithm is trained on input-output pairs, where the correct answer (label) is known. Common examples include classification and regression tasks.",
        context="Supervised learning uses labeled data to train models. Each training example has an input and a known output.",
        metadata={"difficulty": "easy", "category": "ml_fundamentals"}
    )
    
    dataset.add_example(
        question="What is the difference between classification and regression?",
        answer="Classification predicts discrete categories or classes (e.g., cat vs dog), while regression predicts continuous numerical values (e.g., house prices). Classification outputs are categorical, regression outputs are numerical.",
        context="Classification and regression are both supervised learning tasks. Classification deals with categorical outcomes, regression with continuous outcomes.",
        metadata={"difficulty": "medium", "category": "ml_tasks"}
    )
    
    dataset.add_example(
        question="What is overfitting?",
        answer="Overfitting occurs when a model learns the training data too well, including its noise and outliers. This results in high training accuracy but poor performance on new, unseen data. It happens when a model is too complex relative to the amount of training data.",
        context="Overfitting is when a model performs well on training data but poorly on test data. It learns noise instead of patterns.",
        metadata={"difficulty": "medium", "category": "ml_problems"}
    )
    
    dataset.add_example(
        question="What are common techniques to prevent overfitting?",
        answer="Common techniques include: 1) Regularization (L1, L2), 2) Cross-validation, 3) Early stopping, 4) Dropout (for neural networks), 5) Getting more training data, 6) Feature selection, 7) Ensemble methods.",
        context="Regularization, cross-validation, and early stopping are techniques to prevent overfitting. More data and simpler models also help.",
        metadata={"difficulty": "hard", "category": "ml_techniques"}
    )
    
    dataset.add_example(
        question="Explain the bias-variance tradeoff",
        answer="The bias-variance tradeoff is the balance between two sources of error: bias (error from wrong assumptions, leads to underfitting) and variance (error from sensitivity to training data fluctuations, leads to overfitting). Models with high bias are too simple, while high variance models are too complex. The goal is to find the sweet spot that minimizes total error.",
        context="Bias and variance are two types of errors in machine learning. High bias means underfitting, high variance means overfitting. There's a tradeoff between them.",
        metadata={"difficulty": "hard", "category": "ml_concepts"}
    )
    
    return dataset


def demo_dataset_creation():
    """Demo 1: Create and save evaluation dataset"""
    
    print("\n" + "="*80)
    print("DEMO 1: Evaluation Dataset Creation")
    print("="*80)
    
    dataset = create_sample_dataset()
    
    print(f"\nDataset: {dataset.name}")
    print(f"Examples: {len(dataset)}")
    
    print("\nSample examples:")
    for i, ex in enumerate(dataset.examples[:2], 1):
        print(f"\n{i}. Question: {ex.question}")
        print(f"   Ground Truth: {ex.ground_truth_answer[:100]}...")
        print(f"   Metadata: {ex.metadata}")


def demo_llm_evaluation(llm):
    """Demo 2: LLM-as-judge evaluation"""
    
    print("\n" + "="*80)
    print("DEMO 2: LLM-as-Judge Evaluation")
    print("="*80)
    
    evaluator = LLMEvaluator(llm)
    
    # Test case
    question = "What is supervised learning?"
    answer = "Supervised learning is when you teach a computer using examples that have correct answers."
    context = "Supervised learning uses labeled data to train models."
    ground_truth = "Supervised learning is a type of machine learning where the model learns from labeled training data."
    
    print(f"\nQuestion: {question}")
    print(f"Generated Answer: {answer}")
    print(f"Ground Truth: {ground_truth}")
    
    # Evaluate relevance
    print("\n1. Relevance Evaluation:")
    score, reasoning = evaluator.evaluate_relevance(question, answer)
    print(f"   Score: {score:.2f}")
    print(f"   {reasoning[:150]}...")
    
    # Evaluate faithfulness
    print("\n2. Faithfulness Evaluation:")
    score, reasoning = evaluator.evaluate_faithfulness(answer, context)
    print(f"   Score: {score:.2f}")
    print(f"   {reasoning[:150]}...")
    
    # Evaluate coherence
    print("\n3. Coherence Evaluation:")
    score, reasoning = evaluator.evaluate_coherence(answer)
    print(f"   Score: {score:.2f}")
    print(f"   {reasoning[:150]}...")
    
    # Evaluate completeness
    print("\n4. Completeness Evaluation:")
    score, reasoning = evaluator.evaluate_completeness(answer, ground_truth)
    print(f"   Score: {score:.2f}")
    print(f"   {reasoning[:150]}...")


def demo_rag_system_evaluation(llm, embeddings):
    """Demo 3: Evaluate complete RAG system"""
    
    print("\n" + "="*80)
    print("DEMO 3: RAG System Evaluation")
    print("="*80)
    
    # Setup RAG system
    documents = [
        Document(page_content="Supervised learning is a machine learning approach where models learn from labeled training data with known outputs."),
        Document(page_content="Classification predicts categories while regression predicts continuous values."),
        Document(page_content="Overfitting occurs when a model learns training data too well, including noise, resulting in poor generalization."),
    ]
    
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="eval_demo"
    )
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 2}),
        return_source_documents=True
    )
    
    # Create dataset
    dataset = create_sample_dataset()
    evaluator = LLMEvaluator(llm)
    
    # Evaluate first 2 examples
    results = []
    
    print(f"\nEvaluating {min(2, len(dataset))} examples...\n")
    
    for i, example in enumerate(dataset.examples[:2], 1):
        print(f"{'─'*80}")
        print(f"Example {i}: {example.question}")
        
        # Generate answer
        result = qa_chain.invoke({"query": example.question})
        generated_answer = result['result']
        retrieved_context = "\n".join([doc.page_content for doc in result['source_documents']])
        
        print(f"Generated: {generated_answer[:100]}...")
        
        # Evaluate
        scores = {}
        
        # Relevance
        score, _ = evaluator.evaluate_relevance(example.question, generated_answer)
        scores['relevance'] = score
        
        # Faithfulness
        score, _ = evaluator.evaluate_faithfulness(generated_answer, retrieved_context)
        scores['faithfulness'] = score
        
        # Completeness
        score, _ = evaluator.evaluate_completeness(generated_answer, example.ground_truth_answer)
        scores['completeness'] = score
        
        # Determine if passed (all scores > 0.7)
        passed = all(s > 0.7 for s in scores.values())
        
        eval_result = EvaluationResult(
            question=example.question,
            generated_answer=generated_answer,
            ground_truth=example.ground_truth_answer,
            retrieved_context=retrieved_context,
            scores=scores,
            passed=passed,
            errors=[]
        )
        
        results.append(eval_result)
        
        print(f"\nScores:")
        for metric, score in scores.items():
            status = "✓" if score > 0.7 else "✗"
            print(f"  {status} {metric}: {score:.2f}")
        
        print(f"Overall: {'PASS' if passed else 'FAIL'}")
    
    # Summary
    print(f"\n{'='*80}")
    print("EVALUATION SUMMARY")
    print(f"{'='*80}")
    
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    
    print(f"\nTotal examples: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    print(f"Pass rate: {passed/total:.1%}")
    
    # Average scores
    avg_scores = {}
    for metric in results[0].scores.keys():
        avg_scores[metric] = sum(r.scores[metric] for r in results) / len(results)
    
    print(f"\nAverage Scores:")
    for metric, score in avg_scores.items():
        print(f"  {metric}: {score:.2f}")


def demo_ab_testing_framework():
    """Demo 4: A/B testing framework"""
    
    print("\n" + "="*80)
    print("DEMO 4: A/B Testing Framework")
    print("="*80)
    
    print("""
A/B Testing for RAG Systems:

Setup:
- Control (A): Current RAG system
- Treatment (B): Improved RAG system

Example improvements to test:
- Different chunking strategies
- Different embedding models
- Different retrieval methods (semantic vs hybrid)
- Different reranking approaches
- Different prompt templates

Evaluation Process:
1. Split evaluation dataset 50/50
2. Run both systems on same examples
3. Compare metrics:
   - Relevance
   - Faithfulness
   - Latency
   - Cost per query
   - User satisfaction (if available)

Statistical Significance:
- Use t-test or Mann-Whitney U test
- Set significance level (e.g., p < 0.05)
- Calculate effect size
- Determine minimum sample size

Example Results:

System A (Control):
  Relevance: 0.82 ± 0.08
  Faithfulness: 0.85 ± 0.07
  Latency: 1.2s
  Cost: $0.003/query

System B (Treatment):
  Relevance: 0.88 ± 0.06 ✓ (+7.3%)
  Faithfulness: 0.89 ± 0.05 ✓ (+4.7%)
  Latency: 1.5s ✗ (+25%)
  Cost: $0.004/query ✗ (+33%)

Decision:
- B is more accurate but slower and more expensive
- Trade-off decision based on priorities
- Consider hybrid: B for complex queries, A for simple ones
    """)


def main():
    """Main function"""
    
    print("="*80)
    print("COMPREHENSIVE EVALUATION FRAMEWORK")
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
    
    demo_dataset_creation()
    demo_llm_evaluation(llm)
    demo_rag_system_evaluation(llm, embeddings)
    demo_ab_testing_framework()
    
    print("\n" + "="*80)
    print("EVALUATION BEST PRACTICES")
    print("="*80)
    print("""
1. Build Quality Evaluation Datasets:
   ✓ Representative of real queries
   ✓ Cover edge cases
   ✓ Include difficulty levels
   ✓ Regular updates
   ✓ Minimum 100-200 examples

2. Use Multiple Metrics:
   ✓ Relevance (answer matches question)
   ✓ Faithfulness (no hallucinations)
   ✓ Completeness (covers key points)
   ✓ Coherence (well-structured)
   ✓ Correctness (factually accurate)

3. Combine Evaluation Methods:
   ✓ LLM-as-judge (automated)
   ✓ Human evaluation (gold standard)
   ✓ Unit tests (regression prevention)
   ✓ Online metrics (production)

4. Track Over Time:
   ✓ Version control for datasets
   ✓ Baseline comparisons
   ✓ Regression detection
   ✓ Continuous evaluation

5. Production Monitoring:
   ✓ User feedback collection
   ✓ Thumbs up/down ratings
   ✓ Error rate tracking
   ✓ Latency monitoring
   ✓ Cost per query

Evaluation Tools:
- RAGAS (RAG Assessment)
- TruLens (observability)
- LangSmith (LangChain eval)
- Phoenix (Arize AI)
- Custom frameworks

Metrics to Track:
Component Metrics:
- Retrieval: Precision@K, Recall@K, MRR
- Generation: BLEU, ROUGE, BERTScore
- End-to-end: Context relevance, Answer relevance, Faithfulness

Business Metrics:
- User satisfaction
- Task completion rate
- Time to resolution
- Cost per interaction
- Retention/engagement

Sample Test Dataset Structure:
```json
{
  "name": "Production_QA_v1",
  "version": "1.0",
  "examples": [
    {
      "id": "q001",
      "question": "...",
      "ground_truth": "...",
      "context": "...",
      "metadata": {
        "category": "...",
        "difficulty": "...",
        "source": "..."
      }
    }
  ]
}
```

Evaluation Checklist:
☐ Evaluation dataset created (100+ examples)
☐ Multiple metrics defined
☐ Automated evaluation pipeline
☐ Human evaluation process
☐ Baseline established
☐ A/B testing framework
☐ CI/CD integration
☐ Production monitoring
☐ Regular dataset updates
☐ Stakeholder reporting
    """)
    print("="*80)


if __name__ == "__main__":
    main()

