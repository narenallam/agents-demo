"""
Swarm Intelligence Pattern

This demonstrates:
- Decentralized agent coordination
- Emergent behavior from simple rules
- Parallel agent execution
- Consensus-based decision making
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain.tools import tool
from typing import List, Dict, Any
from dataclasses import dataclass
import random

# Load environment variables
load_dotenv()


@dataclass
class SwarmAgent:
    """Individual agent in the swarm"""
    id: str
    position: Dict[str, Any]
    fitness: float = 0.0
    personal_best: Dict[str, Any] = None
    personal_best_fitness: float = float('-inf')
    
    def evaluate(self, objective_function) -> float:
        """Evaluate fitness for current position"""
        self.fitness = objective_function(self.position)
        
        # Update personal best
        if self.fitness > self.personal_best_fitness:
            self.personal_best = self.position.copy()
            self.personal_best_fitness = self.fitness
        
        return self.fitness
    
    def update_position(self, global_best: Dict[str, Any], 
                       inertia: float = 0.5,
                       cognitive: float = 1.5,
                       social: float = 1.5):
        """Update position based on personal and global best"""
        for key in self.position:
            # Velocity components
            inertia_component = inertia * random.random()
            cognitive_component = cognitive * random.random() * \
                                (self.personal_best[key] - self.position[key])
            social_component = social * random.random() * \
                             (global_best[key] - self.position[key])
            
            # Update position
            self.position[key] += (inertia_component + 
                                  cognitive_component + 
                                  social_component) * 0.1


class SwarmIntelligence:
    """Swarm-based optimization system"""
    
    def __init__(self, num_agents: int = 10):
        self.agents: List[SwarmAgent] = []
        self.num_agents = num_agents
        self.global_best = None
        self.global_best_fitness = float('-inf')
        self.iteration = 0
    
    def initialize_swarm(self, search_space: Dict[str, tuple]):
        """Initialize swarm with random positions"""
        print(f"\n🐝 Initializing swarm with {self.num_agents} agents...")
        
        for i in range(self.num_agents):
            position = {}
            for key, (min_val, max_val) in search_space.items():
                position[key] = random.uniform(min_val, max_val)
            
            agent = SwarmAgent(
                id=f"agent_{i}",
                position=position,
                personal_best=position.copy()
            )
            self.agents.append(agent)
        
        print(f"✓ Swarm initialized")
    
    def optimize(self, objective_function, iterations: int = 20):
        """Run swarm optimization"""
        print(f"\n🚀 Starting swarm optimization for {iterations} iterations...")
        
        for iteration in range(iterations):
            self.iteration = iteration + 1
            
            # Evaluate all agents
            fitnesses = []
            for agent in self.agents:
                fitness = agent.evaluate(objective_function)
                fitnesses.append(fitness)
                
                # Update global best
                if fitness > self.global_best_fitness:
                    self.global_best = agent.position.copy()
                    self.global_best_fitness = fitness
            
            # Show progress
            avg_fitness = sum(fitnesses) / len(fitnesses)
            if iteration % 5 == 0:
                print(f"\n  Iteration {iteration + 1}:")
                print(f"    Best fitness: {self.global_best_fitness:.4f}")
                print(f"    Avg fitness: {avg_fitness:.4f}")
                print(f"    Best position: {self.global_best}")
            
            # Update all agent positions
            for agent in self.agents:
                agent.update_position(self.global_best)
        
        print(f"\n✅ Optimization complete!")
        print(f"   Final best fitness: {self.global_best_fitness:.4f}")
        print(f"   Final best position: {self.global_best}")
        
        return self.global_best, self.global_best_fitness


class AgentConsensus:
    """Consensus-based decision making among agents"""
    
    def __init__(self, llm):
        self.llm = llm
        self.votes = {}
    
    def agent_vote(self, agent_id: str, options: List[str], 
                   context: str = "") -> str:
        """Agent casts a vote based on reasoning"""
        prompt = f"""As agent {agent_id}, analyze the following options and vote for the best one.

Context: {context}

Options:
{chr(10).join([f"{i+1}. {opt}" for i, opt in enumerate(options)])}

Think carefully and vote for ONE option. Respond with just the number (1, 2, or 3):"""
        
        response = self.llm.invoke(prompt)
        
        # Extract vote
        vote_text = response.content.strip()
        
        # Try to parse vote number
        for i, option in enumerate(options, 1):
            if str(i) in vote_text or option.lower() in vote_text.lower():
                return option
        
        # Default to first option
        return options[0]
    
    def run_consensus(self, num_agents: int, options: List[str], 
                      context: str = "") -> Dict[str, Any]:
        """Run consensus voting among multiple agents"""
        print(f"\n🗳️  Running consensus vote with {num_agents} agents...")
        print(f"   Options: {options}")
        
        votes = {option: 0 for option in options}
        
        # Collect votes
        for i in range(num_agents):
            agent_id = f"voter_{i+1}"
            vote = self.agent_vote(agent_id, options, context)
            votes[vote] += 1
            print(f"   {agent_id} voted for: {vote}")
        
        # Determine consensus
        winner = max(votes, key=votes.get)
        consensus_strength = votes[winner] / num_agents
        
        print(f"\n📊 Results:")
        for option, count in votes.items():
            percentage = (count / num_agents) * 100
            print(f"   {option}: {count} votes ({percentage:.1f}%)")
        
        print(f"\n🏆 Consensus: {winner}")
        print(f"   Strength: {consensus_strength:.1%}")
        
        return {
            "winner": winner,
            "votes": votes,
            "consensus_strength": consensus_strength
        }


def demo_swarm_intelligence():
    """Demonstrate swarm intelligence"""
    
    print("="*80)
    print("SWARM INTELLIGENCE DEMO")
    print("="*80)
    
    # Demo 1: Particle Swarm Optimization
    print("\n📍 DEMO 1: Particle Swarm Optimization")
    print("   Objective: Find maximum of f(x,y) = -(x^2 + y^2) + 10")
    
    def objective(pos):
        """Objective function to maximize"""
        x, y = pos['x'], pos['y']
        return -(x**2 + y**2) + 10
    
    swarm = SwarmIntelligence(num_agents=15)
    search_space = {
        'x': (-5, 5),
        'y': (-5, 5)
    }
    
    swarm.initialize_swarm(search_space)
    best_position, best_fitness = swarm.optimize(objective, iterations=30)
    
    print(f"\n   Solution: x={best_position['x']:.4f}, y={best_position['y']:.4f}")
    print(f"   Value: {best_fitness:.4f}")
    print(f"   Expected: x≈0, y≈0, value≈10")
    
    # Demo 2: Agent Consensus
    print(f"\n\n{'='*80}")
    print("📍 DEMO 2: Agent Consensus Voting")
    print("="*80)
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.7
    )
    
    consensus = AgentConsensus(llm)
    
    scenario = {
        "context": "Choosing the best programming language for a web application",
        "options": ["Python", "JavaScript", "Go"],
        "num_agents": 5
    }
    
    result = consensus.run_consensus(
        scenario["num_agents"],
        scenario["options"],
        scenario["context"]
    )
    
    print("\n" + "="*80)
    print("Swarm Intelligence Demos Complete!")
    print("="*80)


if __name__ == "__main__":
    demo_swarm_intelligence()
