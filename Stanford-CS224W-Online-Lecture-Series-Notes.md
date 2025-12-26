# Machine Learning with Graphs

## 1.1 - Why Graphs?
Graphs are a general language for describing and analyzing entities with relations.
Many types of data can naturally be described efficiently by using graphs.
We can take knowledge and represent facts as relationships between different entities.

Information/knowledge are organized and linked

> Main Question: How do we take advantage of relational structure for better prediction?

Modern deep learning toolbox is designed for simple sequences (text/speech w/linear structure) & grids (images)
Graphs / Networks are complex, harder to process. No spatial locality. And often these networks are dynamic and have multi-model features.

> How can we develop neural networks that are much more broadly applicable?
> Graphs are the new frontier of deep learning

The goal is to be able to create neural networks that can take graphs/networks as input and produce predictions like Node labels, new links or even generated graphs and subgraphs.
In traditional machine learning approaches a lot of effort goes into designing proper ways to capture the structure of the data so that machine learning models can take advantage and learn from it.

**Representation learning** is about automatically extracting or learning features from in the graphs.
Map nodes to d-dimensional embeddings such that similar nodes in the network are embedded close together.

# 1.2 - Applications of Graph ML

Classic Graph ML Tasks are: 
* Node Classification : predict a property of a node
* Link Prediction: predict whether there are missing links between two nodes
* Graph classification: categorize different graphs
* Clustering: Detect if nodes form a community
* Graph generation
* Graph evolution 


## 1. Why Graph Machine Learning?

Many real-world systems are **not independent data points**, but **entities connected by relationships**.

Examples:
- Social networks (users connected by friendships)
- Biological systems (proteins interacting with proteins)
- Knowledge bases (entities linked by semantic relations)

Traditional ML assumes data is **i.i.d.**  
Graph ML explicitly models **dependencies and structure**.

---

## 2. What Is a Graph?

A graph is defined as:

- **Nodes (vertices):** entities (users, papers, proteins, items)
- **Edges:** relationships (friendship, citation, interaction)
- **Attributes (features):**
  - Node features (e.g., profile info)
  - Edge features (e.g., type of relationship)
  - Graph-level features (e.g., global properties)

Graphs can be:
- Directed / undirected
- Weighted / unweighted
- Homogeneous / heterogeneous
- Static / dynamic (temporal)


---

## 3. Types of Graph ML Tasks

### 3.1 Node-Level Tasks
Predict properties of individual nodes.

Examples:
- Classifying users in a social network
- Detecting spam accounts
- Predicting research paper topics

Output: **node labels or embeddings**

---

### 3.2 Edge-Level Tasks
Predict relationships between nodes.

Examples:
- Link prediction (friend recommendation)
- Knowledge graph completion
- Fraud detection (suspicious transactions)

Output: **existence, type, or strength of edges**

---

### 3.3 Graph-Level Tasks
Predict properties of an entire graph.

Examples:
- Molecule property prediction
- Program classification
- Document or scene classification

Output: **single label or score per graph**

---

## 4. Application Domains

### 4.1 Social Networks
- Friend recommendation
- Community detection
- Influence and information spread
- Fake account and bot detection

Graph ML captures:
- Homophily (similar nodes connect)
- Network effects

---

### 4.2 Knowledge Graphs
Graphs of entities and relations.

Tasks:
- Entity classification
- Relation prediction
- Question answering
- Semantic search

Key challenge:
- Large-scale, sparse, multi-relational graphs

---

### 4.3 Recommender Systems
Users and items as nodes, interactions as edges.

Applications:
- Product recommendation
- Content ranking
- Personalized feeds

Graph ML models:
- Collaborative filtering
- Higher-order connectivity patterns

---

### 4.4 Biology & Chemistry
- Protein–protein interaction networks
- Drug–target interaction graphs
- Molecular graphs

Why graphs?
- Molecules naturally form graph structures
- Local substructures determine global properties

---

### 4.5 Infrastructure & Industry
- Traffic networks
- Power grids
- Communication networks
- Financial transaction graphs

Use cases:
- Anomaly detection
- Failure prediction
- Optimization and control

---

## 5. Why Not Use Standard ML?

Flattening graph data:
- Loses relational information
- Breaks structural dependencies
- Fails to capture higher-order interactions

Graph ML advantages:
- Models **connectivity**
- Exploits **neighborhood context**
- Learns **structure-aware representations**

---

## 6. Representation Learning on Graphs

Goal:
> Learn vector embeddings for nodes, edges, or graphs  
> while preserving graph structure and semantics

Key idea:
- Nodes with similar neighborhoods → similar embeddings

Applications:
- Classification
- Clustering
- Visualization
- Downstream ML tasks

---

## 7. Key Challenges in Graph ML

- Scalability (graphs with billions of nodes)
- Sparsity and noise
- Dynamic / temporal graphs
- Heterogeneous node and edge types
- Lack of labeled data


# CS224W – Machine Learning with Graphs (2021)
## Lecture 11.1: Reasoning in Knowledge Graphs

---

## 1. Motivation: Why Reasoning in Knowledge Graphs?

Knowledge Graphs (KGs) store facts as **triples**:
\[
(head,\ relation,\ tail)
\]

Example:
- (Paris, capital_of, France)

However, KGs are:
- **Incomplete** (many facts are missing)
- **Noisy** (facts may be incorrect)

Goal of reasoning:
> Infer **new facts** from existing ones by exploiting graph structure.

---

## 2. What Is Reasoning in KGs?

Reasoning answers queries such as:
- *Is this fact likely true?*
- *What entity completes this query?*
- *Is there a logical path connecting two entities?*

Example query:
- (Barack Obama, born_in, ?)

Reasoning requires **multi-hop inference**, not just local neighborhood information.

---

## 3. Reasoning vs Link Prediction

### Link Prediction:
- Predict missing edges using embeddings
- Mostly **pattern-based**
- Limited interpretability

### Reasoning:
- Uses **paths, rules, or logical structure**
- Can explain *why* a fact is inferred
- Handles complex multi-step queries

---

## 4. Path-Based Reasoning

Key idea: Relations can be composed along paths in the graph.

Example:
- (A, parent_of, B)
- (B, parent_of, C)
→ infer (A, grandparent_of, C)

Paths act as **evidence** for inference.

---

## 5. Rule-Based Reasoning

Logical rules take the form:
\[
r_1(x,y) \wedge r_2(y,z) \Rightarrow r_3(x,z)
\]

Advantages:
- Interpretable
- Explicit logical structure

Limitations:
- Hard to scale
- Rule mining is expensive
- Fragile to noise

---

## 6. Neural Reasoning over KGs

Instead of hand-crafted rules, neural models learn to reason:

Key ideas:
- Learn **soft logical rules**
- Operate on paths or subgraphs
- End-to-end trainable

Neural reasoning models balance: 
- Expressiveness
- Scalability
- Generalization

---

## 7. Embedding-Based Reasoning Limitations

Standard KG embeddings:
- Encode facts into vectors
- Are good at **1-hop prediction**
- Struggle with **long logical chains**

Reason:
- Embeddings compress structure
- Logical compositionality is not explicit

---

## 8. Query-Based Reasoning

KG queries can be complex:
- Multi-hop
- Conjunctive
- Existential

Example:
- Find entities that are *actors* AND *directed by the same person*

Reasoning models aim to answer **structured queries**, not just triples.

---

## 9. Key Challenges

- Scalability to large KGs
- Long reasoning chains
- Noise and uncertainty
- Interpretability vs performance trade-off

---


## Comparison of Rule-Based and Neural Knowledge Graph Reasoning

| Aspect | Rule-Based KG Reasoning | Neural KG Reasoning |
|------|-------------------------|---------------------|
| Core Idea | Uses explicit logical rules to infer new facts | Learns reasoning patterns implicitly from data |
| Representation | Symbolic rules (e.g., Horn clauses) | Continuous vector representations (embeddings, neural networks) |
| Reasoning Mechanism | Deterministic or probabilistic logical inference | Soft, differentiable inference over graph structure |
| Interpretability | High – rules are human-readable and explainable | Low to medium – reasoning is implicit in learned parameters |
| Scalability | Limited – rule mining and inference are computationally expensive | High – scalable to large knowledge graphs |
| Robustness to Noise | Low – sensitive to missing or incorrect facts | Higher – can tolerate noisy and incomplete data |
| Multi-Hop Reasoning | Explicit and exact through rule chains | Learned implicitly through path aggregation or neural operators |
| Generalization | Limited – struggles with unseen patterns | Strong – can generalize to unseen entities and relations |
| Data Requirement | Low – can work with small datasets | High – requires large amounts of training data |
| Flexibility | Rigid – requires manual or automated rule design | Flexible – adapts to different graph structures and tasks |
| Learning Capability | No learning or limited statistical learning | End-to-end learning via gradient descent |
| Typical Use Cases | Expert systems, ontology reasoning, symbolic AI | KG completion, question answering, semantic search |
| Example Methods | Horn rules, AMIE, logical inference engines | GNN-based reasoning, neural symbolic models |
| Performance Trade-off | High precision, low recall | Higher recall, sometimes lower precision |
| Explainability vs Accuracy | Prioritizes explainability | Prioritizes predictive performance |


