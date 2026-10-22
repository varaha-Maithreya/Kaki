import time
import math
import json
import uuid
from typing import Callable, Dict, List, Optional, Set

from core.genetics import BoundedChromosome, evolve
from memory.embeddings import embed


def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    """Helper to calculate semantic closeness between two embeddings."""
    if len(v1) != len(v2):
        return 0.0          # vectors from different embedding backends aren't comparable
    dot = sum(a * b for a, b in zip(v1, v2))
    mag = math.sqrt(sum(a * a for a in v1)) * math.sqrt(sum(b * b for b in v2))
    return dot / mag if mag else 0.0


def mock_embed(text: str) -> List[float]:
    """Deprecated alias kept for old callers: now a real (or deterministic fallback) embedding.
    The old version seeded random vectors with Python's per-process randomized hash(), so the same
    text got a different vector after every restart and retrieval was meaningless."""
    return embed(text)


class PersonIsolationError(ValueError):
    """Something tried to join memories of two different people."""


class PyramidNode:
    def __init__(self, node_id: str, level: int, content: str, 
                 embedding: List[float], emotions: Dict[str, float], entities: Set[str]):
        self.node_id = node_id
        self.person_id = ""         # stamped by MemoryGraph.add_node ("" = the single owner)
        self.level = level  # 0: Base Journal, 1: Branch Summary, 2: Apex Axiom, -1: Deep Archive
        self.content = content
        
        # Multidimensional Metadata
        self.embedding = embedding
        self.emotions = emotions
        self.entities = entities
        self.timestamp = time.time()
        self.last_accessed = self.timestamp
        self.access_count = 0
        
        # Hierarchical Edges
        self.children_ids: List[str] = []
        self.parent_ids: List[str] = []

    def estimate_tokens(self) -> int:
        """Rough approximation: 1 token ≈ 0.75 words."""
        return max(1, int(len(self.content.split()) * 1.33))

    def calculate_relevance(self, query_embed: List[float], query_emotions: Dict[str, float], query_entities: Set[str]) -> float:
        """Scores node across semantic, emotional, and entity dimensions."""
        self.last_accessed = time.time()
        self.access_count += 1
        
        # Semantic Match (0.0 to 1.0)
        semantic_score = cosine_similarity(self.embedding, query_embed)
        
        # Entity Match (Jaccard Index)
        intersection = len(self.entities.intersection(query_entities))
        union = len(self.entities.union(query_entities))
        entity_score = intersection / union if union > 0 else 0.0
        
        # Emotional Match (Simple absolute distance inversion)
        emotion_score = 0.0
        if self.emotions and query_emotions:
            diffs = [abs(self.emotions.get(k, 0) - query_emotions.get(k, 0)) for k in set(self.emotions) | set(query_emotions)]
            emotion_score = max(0, 1.0 - (sum(diffs) / len(diffs)))

        # Weight the dimensions (Semantic is usually most critical)
        return (semantic_score * 0.5) + (emotion_score * 0.3) + (entity_score * 0.2)


class MemoryGraph:
    """One person's memory pyramid. A graph never holds, links or merges nodes of another person:
    multi-person mode (core/people.py) simply gives each person a graph of their own, and the guards
    below make a mix-up an error instead of a leak."""

    def __init__(self, person_id: str = ""):
        self.person_id = person_id
        self.nodes: Dict[str, PyramidNode] = {}
        # Indexed by level for rapid targeted traversal
        self.levels: Dict[int, List[str]] = {-1: [], 0: [], 1: [], 2: []}

    def add_node(self, node: PyramidNode):
        if node.person_id and node.person_id != self.person_id:
            raise PersonIsolationError("a node of another person can't enter this memory graph")
        node.person_id = self.person_id
        self.nodes[node.node_id] = node
        if node.level not in self.levels:
            self.levels[node.level] = []
        self.levels[node.level].append(node.node_id)

    def retrieve_context(self, query_embed: List[float], query_emotions: Dict[str, float], 
                         query_entities: Set[str], token_budget: int = 500) -> str:
        """
        Token-budgeted top-down traversal. 
        Guarantees Apex context, then cherry-picks relevant Branches and Bases.
        """
        selected_nodes: List[PyramidNode] = []
        current_tokens = 0

        # 1. Unconditional Apex Injection (Level 2)
        for node_id in self.levels[2]:
            node = self.nodes[node_id]
            cost = node.estimate_tokens()
            if current_tokens + cost <= token_budget:
                selected_nodes.append(node)
                current_tokens += cost

        # 2. Score and sort Branches (Level 1)
        level_1_nodes = [self.nodes[nid] for nid in self.levels.get(1, [])]
        level_1_scored = []
        for node in level_1_nodes:
            score = node.calculate_relevance(query_embed, query_emotions, query_entities)
            level_1_scored.append((score, node))
        
        level_1_scored.sort(key=lambda x: x[0], reverse=True)

        # 3. Dimensional Search & Deep Dive
        DEEP_DIVE_THRESHOLD = 0.75 # Score required to traverse down to Level 0
        
        for score, node in level_1_scored:
            if current_tokens >= token_budget:
                break
                
            cost = node.estimate_tokens()
            if current_tokens + cost <= token_budget:
                selected_nodes.append(node)
                current_tokens += cost
                
                # 4. Deep Dive: If a thematic branch is highly relevant, grab its atomic bases
                if score >= DEEP_DIVE_THRESHOLD:
                    child_nodes = [self.nodes[cid] for cid in node.children_ids if cid in self.nodes]
                    # Score children against the query to find the exact event
                    child_scored = [(c.calculate_relevance(query_embed, query_emotions, query_entities), c) for c in child_nodes]
                    child_scored.sort(key=lambda x: x[0], reverse=True)
                    
                    for child_score, child_node in child_scored:
                        child_cost = child_node.estimate_tokens()
                        if current_tokens + child_cost <= token_budget:
                            selected_nodes.append(child_node)
                            current_tokens += child_cost
                        else:
                            break # Budget exhausted during deep dive

        # 5. Format for the LLM Prompt
        translator = SynapseTranslator()
        context_blocks = {"Axioms (Level 2)": [], "Thematic History (Level 1)": [], "Specific Events (Level 0)": []}
        for node in selected_nodes:
            formatted_text = prepare_memory_for_prompt(node, translator)
            if node.level == 2: context_blocks["Axioms (Level 2)"].append(formatted_text)
            elif node.level == 1: context_blocks["Thematic History (Level 1)"].append(formatted_text)
            elif node.level == 0: context_blocks["Specific Events (Level 0)"].append(formatted_text)

        formatted_context = "<MEMORY_GRAPH>\n"
        for section, contents in context_blocks.items():
            if contents:
                formatted_context += f"--- {section} ---\n"
                for content in contents:
                    formatted_context += f"{content}\n"
        formatted_context += "</MEMORY_GRAPH>"

        return formatted_context


class MemoryConsolidator:
    def __init__(self, memory_graph, llm_client, similarity_threshold=0.75):
        self.graph = memory_graph
        self.llm = llm_client
        self.threshold = similarity_threshold

    def run_consolidation(self):
        """Background process to cluster and summarize Level 0 nodes."""
        unlinked_bases = [
            node for node in self.graph.nodes.values() 
            if node.level == 0 and not node.parent_ids
        ]
        
        if len(unlinked_bases) < 3:
            return 

        clusters = self._cluster_nodes(unlinked_bases)
        for cluster in clusters:
            if len(cluster) >= 2: 
                self._synthesize_level_1(cluster)

    def run_axiom_consolidation(self):
        """Background process to synthesize Level 1 themes into Level 2 Axioms."""
        unlinked_branches = [
            node for node in self.graph.nodes.values() 
            if node.level == 1 and not node.parent_ids
        ]
        
        if len(unlinked_branches) < 3: # Reduced to 3 for faster testing
            return 

        clusters = self._cluster_nodes(unlinked_branches)
        for cluster in clusters:
            if len(cluster) >= 2: 
                self._synthesize_level_2(cluster)

    def _cluster_nodes(self, nodes):
        """Groups nodes that meet the cosine similarity threshold."""
        clusters = []
        unassigned = set(nodes)

        while unassigned:
            seed = unassigned.pop()
            current_cluster = [seed]
            
            similar_nodes = [
                n for n in unassigned 
                if cosine_similarity(seed.embedding, n.embedding) >= self.threshold
            ]
            
            current_cluster.extend(similar_nodes)
            unassigned.difference_update(similar_nodes)
            clusters.append(current_cluster)
            
        return clusters

    def _synthesize_level_1(self, cluster):
        """Prompts the LLM to create a thematic branch from atomic bases."""
        texts = [f"- {node.content}" for node in cluster]
        combined_text = "\n".join(texts)
        
        prompt = f"""
        Analyze these recent journal entries. Identify the overarching theme or behavioral pattern.
        Output ONLY valid JSON with no markdown formatting:
        {{
            "summary": "A 1-sentence thematic summary",
            "entities": ["list", "of", "core", "nouns"],
            "dominant_emotions": {{"joy": 0.0, "sadness": 0.0, "fear": 0.0, "anger": 0.0, "affection": 0.0, "surprise": 0.0}}
        }}
        
        Entries:
        {combined_text}
        """
        
        try:
            messages = [{"role": "system", "content": prompt}]
            response = self.llm.chat(messages)
            raw = response.get("content", "").replace("```json", "").replace("```", "").strip()
            data = json.loads(raw)
            
            new_id = f"lvl1_{uuid.uuid4().hex[:8]}"
            summary_embedding = embed(data["summary"])
            
            level_1_node = PyramidNode(
                node_id=new_id,
                level=1,
                content=data["summary"],
                embedding=summary_embedding,
                emotions=data["dominant_emotions"],
                entities=set(data.get("entities", []))
            )
            
            for child in cluster:
                level_1_node.children_ids.append(child.node_id)
                child.parent_ids.append(level_1_node.node_id)
                
            self.graph.add_node(level_1_node)
            print(f"[Consolidator] Synthesized Level 1 Theme: {data['summary']}")
        except Exception as e:
            print(f"Level 1 Consolidation failed: {e}")

    def _synthesize_level_2(self, cluster):
        """Prompts the LLM to extract a permanent psychological or relational truth."""
        texts = [f"- {node.content}" for node in cluster]
        combined_text = "\n".join(texts)
        
        prompt = f"""
        Analyze these recurring behavioral themes and summaries about a user. 
        Extract the deep, underlying psychological rule, core personality trait, or relational boundary that connects them.
        This must be a permanent, fundamental axiom (e.g., "User requires validation of their competence and reacts poorly to dismissive behavior.")
        
        Output ONLY valid JSON with no markdown formatting:
        {{
            "axiom": "A 1-sentence fundamental truth",
            "entities": ["list", "of", "core", "nouns"],
            "baseline_emotion": {{"joy": 0.0, "sadness": 0.0, "fear": 0.0, "anger": 0.0, "affection": 0.0, "surprise": 0.0}}
        }}
        
        Recurring Themes:
        {combined_text}
        """
        
        try:
            messages = [{"role": "system", "content": prompt}]
            response = self.llm.chat(messages)
            raw = response.get("content", "").replace("```json", "").replace("```", "").strip()
            data = json.loads(raw)
            
            new_id = f"lvl2_{uuid.uuid4().hex[:8]}"
            axiom_embedding = embed(data["axiom"])
            
            level_2_node = PyramidNode(
                node_id=new_id,
                level=2,
                content=data["axiom"],
                embedding=axiom_embedding,
                emotions=data.get("baseline_emotion", {}),
                entities=set(data.get("entities", []))
            )
            
            for child in cluster:
                level_2_node.children_ids.append(child.node_id)
                child.parent_ids.append(level_2_node.node_id)
                
            self.graph.add_node(level_2_node)
            print(f"[Consolidator] Synthesized Level 2 Axiom: {data['axiom']}")
        except Exception as e:
            print(f"Level 2 Consolidation failed: {e}")


def judge_memory_conflict(llm_client, old_text: str, new_text: str, subject: str = "core axioms",
                          label: str = "Axiom") -> Optional[dict]:
    """
    Ask the LLM whether two overlapping memories contradict, show growth, or say the same thing.
    Shared by AxiomReconciler (pyramid axioms) and the emotion-gated plastic memory (single facts).
    -> {"action": "merge" | "keep_both" | "discard_new", "merged": "User used to X, but now Y"},
       or None when the model is unavailable or answers something unusable.
    """
    prompt = f"""
        You are managing a user's psychological profile. Compare these two {subject}.
        Old {label}: "{old_text}"
        New {label}: "{new_text}"
        
        Determine if they contradict, show personal growth, or represent the exact same trait.
        If they contradict or show growth, merge them into a single chronological truth (e.g., "User used to X, but now Y").
        
        Output ONLY valid JSON:
        {{
            "action": "merge" | "keep_both" | "discard_new",
            "merged_axiom": "The resolved 1-sentence truth (if action is merge)"
        }}
        """
    try:
        messages = [{"role": "system", "content": prompt}]
        response = llm_client.chat(messages)
        raw = response.get("content", "").replace("```json", "").replace("```", "").strip()
        data = json.loads(raw)
        action = data.get("action")
        if action not in ("merge", "keep_both", "discard_new"):
            return None
        return {"action": action, "merged": str(data.get("merged_axiom") or "")}
    except Exception as e:
        print(f"Reconciliation failed: {e}")
        return None


class AxiomReconciler:
    def __init__(self, memory_graph, llm_client, collision_threshold=0.65):
        self.graph = memory_graph
        self.llm = llm_client
        self.threshold = collision_threshold 
        # callback(old_axiom, new_axiom, merged_node) after a contradiction/growth merge, so other
        # memories (the emotion-gated plastic memory) can retire what the merge made stale.
        self.on_merge: List[Callable] = []

    def evaluate_new_axiom(self, new_axiom):
        """Checks a newly minted axiom against existing Level 2 nodes."""
        existing_axioms = [
            self.graph.nodes[nid] for nid in self.graph.levels.get(2, []) 
            if nid != new_axiom.node_id
        ]
        
        for old_axiom in existing_axioms:
            if new_axiom.level != 2:
                break               # already merged or discarded by an earlier collision
            similarity = cosine_similarity(new_axiom.embedding, old_axiom.embedding)
            if similarity >= self.threshold:
                self._resolve_collision(old_axiom, new_axiom)

    def _resolve_collision(self, old_axiom, new_axiom):
        """Prompts the LLM to determine if the overlapping axioms conflict."""
        verdict = judge_memory_conflict(self.llm, old_axiom.content, new_axiom.content)
        if verdict is None:
            return
        if verdict["action"] == "merge":
            self._execute_merge(old_axiom, new_axiom, verdict["merged"])
        elif verdict["action"] == "discard_new":
            self._archive_node(new_axiom)

    def _execute_merge(self, old_axiom, new_axiom, merged_content):
        """Replaces the conflicting nodes with a unified axiom and rewires the graph."""
        if old_axiom.person_id != new_axiom.person_id:
            raise PersonIsolationError("axioms of different people are never merged")
        merged_id = f"lvl2_{uuid.uuid4().hex[:8]}"
        
        merged_node = PyramidNode(
            node_id=merged_id,
            level=2,
            content=merged_content,
            embedding=new_axiom.embedding, 
            emotions=new_axiom.emotions,
            entities=old_axiom.entities.union(new_axiom.entities)
        )
        
        for child_id in old_axiom.children_ids + new_axiom.children_ids:
            if child_id in self.graph.nodes:
                child = self.graph.nodes[child_id]
                child.parent_ids = [pid for pid in child.parent_ids if pid not in (old_axiom.node_id, new_axiom.node_id)]
                child.parent_ids.append(merged_id)
                merged_node.children_ids.append(child_id)
                
        self.graph.add_node(merged_node)
        self._archive_node(old_axiom)
        self._archive_node(new_axiom)
        print(f"[Reconciler] Merged axiom: {merged_content}")
        for callback in list(self.on_merge):
            try:
                callback(old_axiom, new_axiom, merged_node)
            except Exception as e:
                print(f"[Reconciler] merge listener failed: {e!r}")
        return merged_node

    def _archive_node(self, node):
        """Removes the node from active Level 2 retrieval."""
        if node.node_id in self.graph.levels.get(2, []):
            self.graph.levels[2].remove(node.node_id)
        node.level = -1 


class MemoryArchiver:
    def __init__(self, graph, standard_decay_days=30, dream_decay_hours=24):
        self.graph = graph
        self.standard_decay = standard_decay_days * 86400
        # Dreams decay rapidly if not validated by the user
        self.dream_decay = dream_decay_hours * 3600 

    def apply_forgetting_curve(self):
        """Demotes old memories, with aggressive pruning for ignored dreams."""
        now = time.time()
        
        for node_id in list(self.graph.levels.get(0, [])):
            if node_id not in self.graph.nodes: continue
            node = self.graph.nodes[node_id]
            age = now - getattr(node, 'last_accessed', node.timestamp)
            access_count = getattr(node, 'access_count', 0)
            
            # 1. Identify Probationary Dream Memories
            is_dream = hasattr(node, 'synapse_weights') and node.synapse_weights is not None
            
            # 2. The Validation Check
            if is_dream and access_count >= 2:
                node.synapse_weights = None 
                is_dream = False # Memory now enjoys standard 30-day retention
                
            # 3. Determine the Active Decay Threshold
            decay_limit = self.dream_decay if is_dream else self.standard_decay
            
            # 4. Prune and Demote
            if age > decay_limit:
                self._demote_to_archive(node, is_dream)

    def _demote_to_archive(self, node, was_dream):
        """Moves the node to Level -1 and cleans up volatile edges."""
        if node.node_id in self.graph.levels[0]:
            self.graph.levels[0].remove(node.node_id)
        
        if -1 not in self.graph.levels:
            self.graph.levels[-1] = []
        self.graph.levels[-1].append(node.node_id)
        node.level = -1
        
        # If it was a rejected dream, sever the temporary parent-child edges
        if was_dream:
            for parent_id in list(node.parent_ids):
                if parent_id in self.graph.nodes:
                    parent = self.graph.nodes[parent_id]
                    if node.node_id in parent.children_ids:
                        parent.children_ids.remove(node.node_id)
            node.parent_ids.clear()
            node.synapse_weights = None


class DreamChromosome(BoundedChromosome):
    """
    A single 'Perspective' or 'Dream State' generated during REM sleep.
    It represents a set of multidimensional weights used to view memories.
    Weights: [semantic, joy, sadness, fear, anger, affection, entities], each in [0, 1]. The GA
    mechanics (mutation, crossover, the generational loop) live in core/genetics.py and are shared
    with the evolution of Kaki's drive parameters (emotion/drive_evolution.py).
    """
    N_WEIGHTS = 7

    def __init__(self, weights: List[float] = None, rng=None):
        # No weights: random neurological noise (0.0 to 1.0)
        super().__init__(weights, bounds=[(0.0, 1.0)] * self.N_WEIGHTS, rng=rng)

    @property
    def weights(self) -> List[float]:
        return self.genes

    @weights.setter
    def weights(self, value: List[float]):
        self.genes = list(value)

    def mutate(self, mutation_rate=0.15, sigma=None):
        """Simulates random REM spikes by wildly altering certain weights."""
        super().mutate(mutation_rate, sigma=sigma)

    def crossover(self, other_chromosome, jitter: float = 0.1) -> 'DreamChromosome':
        """Combines two successful dream states."""
        return super().crossover(other_chromosome, jitter=jitter)

class GeneticDreamEngine:
    def __init__(self, graph, pop_size=20, generations=15):
        self.graph = graph
        self.pop_size = pop_size
        self.generations = generations

    def _calculate_latent_distance(self, active_node, archived_node, chromosome: DreamChromosome) -> float:
        """Applies the chromosome's specific weights to score the connection."""
        w = chromosome.weights
        
        semantic_sim = cosine_similarity(active_node.embedding, archived_node.embedding)
        
        e1, e2 = active_node.emotions, archived_node.emotions
        joy_sim = 1.0 - abs(e1.get('joy', 0) - e2.get('joy', 0))
        sad_sim = 1.0 - abs(e1.get('sadness', 0) - e2.get('sadness', 0))
        fear_sim = 1.0 - abs(e1.get('fear', 0) - e2.get('fear', 0))
        ang_sim = 1.0 - abs(e1.get('anger', 0) - e2.get('anger', 0))
        aff_sim = 1.0 - abs(e1.get('affection', 0) - e2.get('affection', 0))
        
        intersection = len(active_node.entities.intersection(archived_node.entities))
        union = len(active_node.entities.union(archived_node.entities))
        ent_sim = intersection / union if union > 0 else 0.0

        weighted_score = (
            (w[0] * semantic_sim) +
            (w[1] * joy_sim) + (w[2] * sad_sim) + 
            (w[3] * fear_sim) + (w[4] * ang_sim) + (w[5] * aff_sim) +
            (w[6] * ent_sim)
        )
        
        s = sum(w)
        return weighted_score / s if s > 0 else 0.0

    def _fitness(self, active_node, archived_node, chromosome: DreamChromosome) -> float:
        """Abstract connection requires high latent score but LOW literal score."""
        latent_score = self._calculate_latent_distance(active_node, archived_node, chromosome)
        literal_semantic_score = cosine_similarity(active_node.embedding, archived_node.embedding)
        
        abstraction_bonus = 1.0 - literal_semantic_score
        return latent_score * abstraction_bonus

    def run_rem_cycle(self, recent_level_1_ids):
        """Executes the Genetic Algorithm during idle time."""
        if -1 not in self.graph.levels or not self.graph.levels[-1]:
            return

        for active_id in recent_level_1_ids:
            if active_id not in self.graph.nodes: continue
            active_node = self.graph.nodes[active_id]
            
            for archived_id in self.graph.levels[-1]:
                archived_node = self.graph.nodes[archived_id]
                
                population = [DreamChromosome() for _ in range(self.pop_size)]
                final_best_fitness, final_best_chrom = evolve(
                    population, lambda c: self._fitness(active_node, archived_node, c),
                    self.generations, survivor_frac=0.3, stop_at=0.85)
                
                if final_best_fitness > 0.80:
                    self._forge_synapse(active_node, archived_node, final_best_chrom)

    def _forge_synapse(self, active_node, archived_node, chromosome):
        """Mathematically links the nodes based on the winning chromosome."""
        if active_node.person_id != archived_node.person_id:
            raise PersonIsolationError("dreaming never links memories of different people")
        if archived_node.node_id in self.graph.levels[-1]:
            self.graph.levels[-1].remove(archived_node.node_id)
        if 0 not in self.graph.levels:
            self.graph.levels[0] = []
        self.graph.levels[0].append(archived_node.node_id)
        archived_node.level = 0
        archived_node.last_accessed = time.time()
        
        archived_node.parent_ids.append(active_node.node_id)
        active_node.children_ids.append(archived_node.node_id)
        
        archived_node.synapse_weights = chromosome.weights
        print(f"[Genetic Dream] Woke memory {archived_node.node_id} via abstract resonance.")


class SynapseTranslator:
    def __init__(self):
        self.dimension_map = {
            0: "literal subject matter",
            1: "shared joy and excitement",
            2: "underlying sadness or loss",
            3: "latent fear and anxiety",
            4: "frustration and anger",
            5: "warmth and affection",
            6: "recurring people or specific objects"
        }

    def translate(self, synapse_weights: List[float]) -> str:
        if not synapse_weights or len(synapse_weights) != 7:
            return ""

        indexed_weights = list(enumerate(synapse_weights))
        indexed_weights.sort(key=lambda x: x[1], reverse=True)
        
        primary_idx, primary_weight = indexed_weights[0]
        secondary_idx, secondary_weight = indexed_weights[1]

        if primary_idx == 0 and primary_weight > 0.6:
            return ""

        primary_trait = self.dimension_map[primary_idx]
        
        if secondary_weight > 0.4:
            secondary_trait = self.dimension_map[secondary_idx]
            reason = f"a combination of {primary_trait} and {secondary_trait}"
        else:
            reason = f"a strong current of {primary_trait}"

        return f"[SYSTEM NOTE: This archived memory surfaced abstractly due to {reason}, despite differing literal contexts. Use this to draw a psychological parallel.]"

def prepare_memory_for_prompt(node, translator):
    """Formats the node for the LLM context window."""
    base_text = f"- {node.content}"
    if getattr(node, "superseded", False):
        base_text += " (since updated)"
    
    if hasattr(node, 'synapse_weights') and node.synapse_weights:
        dream_context = translator.translate(node.synapse_weights)
        if dream_context:
            base_text += f"\n  {dream_context}"
            
    return base_text
