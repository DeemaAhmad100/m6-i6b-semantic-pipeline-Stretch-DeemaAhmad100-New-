"""
Module 6 Week B — Integration: NER + Embeddings Semantic Pipeline

Build an end-to-end NLP pipeline that combines named entity recognition
(Week A) with embedding-based semantic search (Week B) on a climate
article corpus.
"""

import numpy as np
import pandas as pd
import spacy


def load_and_preprocess(filepath):
    """Load the climate articles dataset and prepare texts for processing.

    Args:
        filepath: Path to the CSV file (e.g., 'data/climate_articles.csv').

    Returns:
        pandas DataFrame with at least columns: 'text', plus any
        preprocessing columns you add (e.g., cleaned text).
    """
    df = pd.read_csv(filepath)
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""]
    if "language" in df.columns:
        df = df[df["language"] == "en"]
    df = df.reset_index(drop=True)
    return df


def run_ner(texts):
    """Run named entity recognition on a list of texts using spaCy.

    Args:
        texts: List of strings to process.

    Returns:
        pandas DataFrame with columns: 'text_index', 'entity_text',
        'entity_label'. Each row is one extracted entity.
    """
    nlp = spacy.load("en_core_web_sm")
    records = []
    for idx, text in enumerate(texts):
        doc = nlp(text)
        for ent in doc.ents:
            records.append({
                "text_index": idx,
                "entity_text": ent.text,
                "entity_label": ent.label_,
            })
    entity_df = pd.DataFrame(records, columns=["text_index", "entity_text", "entity_label"])
    entity_df["text_index"] = entity_df["text_index"].astype(int)
    return entity_df


def compute_embeddings(texts, tokenizer, model):
    """Compute DistilBERT embeddings for a list of texts.

    Tokenize each text, pass through the model, and mean-pool the
    last hidden state to produce a single vector per text.

    Args:
        texts: List of strings.
        tokenizer: Hugging Face tokenizer.
        model: Hugging Face model.

    Returns:
        numpy array of shape (n_texts, 768).
    """
    import torch
    all_embeddings = []
    for text in texts:
        encoded = tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        with torch.no_grad():
            outputs = model(**encoded)
        last_hidden = outputs.last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).float()
        pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        all_embeddings.append(pooled.squeeze(0).numpy())
    return np.array(all_embeddings)


def semantic_search(query, corpus_embeddings, corpus_texts, top_k=5):
    """Find the top-k most similar texts to the query using cosine similarity.

    Args:
        query: numpy array of shape (768,) — the query embedding.
        corpus_embeddings: numpy array of shape (n, 768) — corpus embeddings.
        corpus_texts: List of strings — the original texts.
        top_k: Number of results to return.

    Returns:
        List of (text, similarity_score) tuples, sorted by similarity descending.
    """
    query_norm = query / (np.linalg.norm(query) + 1e-9)
    corpus_norms = np.linalg.norm(corpus_embeddings, axis=1, keepdims=True) + 1e-9
    corpus_normalized = corpus_embeddings / corpus_norms
    similarities = corpus_normalized.dot(query_norm)
    top_indices = np.argsort(similarities)[::-1][:top_k]
    return [(corpus_texts[i], float(similarities[i])) for i in top_indices]


def enrich_with_entities(search_results, entity_df, corpus_texts):
    """Enrich semantic search results with NER entities.

    For each search result, look up its position in corpus_texts to get the
    text_index, then attach the matching entities from entity_df.

    Args:
        search_results: List of (text, score) tuples from semantic_search.
        entity_df: DataFrame from run_ner with columns:
                   'text_index', 'entity_text', 'entity_label'.
        corpus_texts: List of strings — the original corpus passed to
                      run_ner. Used to map a result text to its text_index.

    Returns:
        List of dictionaries, each with keys:
        'text', 'similarity', 'entities' (list of {'text': ..., 'label': ...}).
    """
    enriched = []
    for result_text, score in search_results:
        try:
            text_index = corpus_texts.index(result_text)
        except ValueError:
            text_index = -1
        matching = entity_df[entity_df["text_index"] == text_index]
        entities = [
            {"text": row["entity_text"], "label": row["entity_label"]}
            for _, row in matching.iterrows()
        ]
        enriched.append({
            "text": result_text,
            "similarity": score,
            "entities": entities,
        })
    return enriched


def demonstrate_pipeline(corpus_df, entity_df, embeddings, queries,
                         tokenizer, model):
    """Run the full pipeline demonstration on example queries.

    For each query string:
    1. Compute the query embedding (using the injected tokenizer and model)
    2. Perform semantic search against the corpus embeddings
    3. Enrich results with entities

    Args:
        corpus_df: DataFrame from load_and_preprocess.
        entity_df: DataFrame from run_ner.
        embeddings: numpy array of shape (n, 768) from compute_embeddings.
        queries: List of query strings.
        tokenizer: Hugging Face tokenizer (already loaded by the caller).
        model: Hugging Face model in eval mode (already loaded by the caller).

    Returns:
        Dictionary mapping each query string to its enriched results list.
    """
    corpus_texts = corpus_df["text"].tolist()
    results = {}
    for query in queries:
        query_emb = compute_embeddings([query], tokenizer, model)[0]
        search_results = semantic_search(query_emb, embeddings, corpus_texts)
        enriched = enrich_with_entities(search_results, entity_df, corpus_texts)
        results[query] = enriched
    return results


# ── Challenge Tier 1: Hybrid Search ──────────────────────────────────────────

def tfidf_search(query_text, corpus_texts, top_k=5):
    """Rank corpus texts against a query using TF-IDF cosine similarity.

    Args:
        query_text: Raw query string.
        corpus_texts: List of strings.
        top_k: Number of results to return.

    Returns:
        List of (text, tfidf_score) tuples sorted by score descending.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus_texts)
    query_vec = vectorizer.transform([query_text])
    scores = (tfidf_matrix * query_vec.T).toarray().flatten()
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(corpus_texts[i], float(scores[i])) for i in top_indices]


def hybrid_search(query_text, query_emb, corpus_embeddings, corpus_texts,
                  alpha=0.5, top_k=5):
    """Combine semantic and TF-IDF scores into a single hybrid ranking.

    hybrid_score = alpha * semantic_score + (1 - alpha) * tfidf_score

    Both score types are min-max normalised to [0, 1] before combining so
    they share a common scale.

    Args:
        query_text: Raw query string (used for TF-IDF).
        query_emb: numpy array of shape (768,) — pre-computed query embedding.
        corpus_embeddings: numpy array of shape (n, 768).
        corpus_texts: List of strings.
        alpha: Weight for semantic score in [0, 1].
        top_k: Number of results to return.

    Returns:
        List of (text, hybrid_score) tuples sorted by hybrid_score descending.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    # Semantic scores (cosine similarity, already in [-1, 1])
    query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-9)
    corpus_norms = np.linalg.norm(corpus_embeddings, axis=1, keepdims=True) + 1e-9
    sem_scores = (corpus_embeddings / corpus_norms).dot(query_norm)

    # TF-IDF scores
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus_texts)
    query_vec = vectorizer.transform([query_text])
    tfidf_scores = (tfidf_matrix * query_vec.T).toarray().flatten()

    # Min-max normalise both to [0, 1]
    def _minmax(arr):
        mn, mx = arr.min(), arr.max()
        return (arr - mn) / (mx - mn + 1e-9)

    sem_norm = _minmax(sem_scores)
    tfidf_norm = _minmax(tfidf_scores)

    hybrid_scores = alpha * sem_norm + (1 - alpha) * tfidf_norm
    top_indices = np.argsort(hybrid_scores)[::-1][:top_k]
    return [(corpus_texts[i], float(hybrid_scores[i])) for i in top_indices]


def run_hybrid_demo(queries, query_embeddings, corpus_texts, corpus_embeddings,
                    alphas=(0.3, 0.5, 0.7, 1.0), top_k=5):
    """Run hybrid search for every query × alpha combination and print results.

    Args:
        queries: List of query strings.
        query_embeddings: List of numpy arrays, one per query.
        corpus_texts: List of corpus strings.
        corpus_embeddings: numpy array of shape (n, 768).
        alphas: Iterable of alpha values to evaluate.
        top_k: Number of results per run.

    Returns:
        Nested dict: {query: {alpha: [(text, score), ...]}}
    """
    all_results = {}
    for query, q_emb in zip(queries, query_embeddings):
        all_results[query] = {}
        print(f"\n{'='*70}")
        print(f"HYBRID SEARCH | Query: {query}")
        for alpha in alphas:
            results = hybrid_search(query, q_emb, corpus_embeddings,
                                    corpus_texts, alpha=alpha, top_k=top_k)
            all_results[query][alpha] = results
            print(f"\n  alpha={alpha:.1f}:")
            for rank, (text, score) in enumerate(results, 1):
                print(f"    {rank}. [{score:.4f}] {text[:90]}...")
    return all_results


# ── Challenge Tier 2: Entity-Aware Search ─────────────────────────────────────

def entity_type_filter(search_results, entity_df, corpus_texts, entity_type):
    """Filter semantic search results to documents containing a given entity type.

    Args:
        search_results: List of (text, score) tuples from semantic_search.
        entity_df: DataFrame with columns text_index, entity_text, entity_label.
        corpus_texts: List of original corpus strings (used to resolve text_index).
        entity_type: spaCy entity label string, e.g. 'ORG', 'GPE', 'LOC'.

    Returns:
        List of (text, score) tuples — only documents that contain at least one
        entity with the requested label, preserving the original rank order.
    """
    # Build set of text_indices that have the target entity type
    matching_indices = set(
        entity_df.loc[entity_df["entity_label"] == entity_type, "text_index"]
    )
    filtered = []
    for text, score in search_results:
        try:
            idx = corpus_texts.index(text)
        except ValueError:
            continue
        if idx in matching_indices:
            filtered.append((text, score))
    return filtered


def entity_boost_search(query_emb, corpus_embeddings, corpus_texts, entity_df,
                        boost_entity, boost_factor=0.1, top_k=5):
    """Semantic search with a score boost for documents mentioning a specific entity.

    Args:
        query_emb: numpy array of shape (768,) — pre-computed query embedding.
        corpus_embeddings: numpy array of shape (n, 768).
        corpus_texts: List of corpus strings.
        entity_df: DataFrame with columns text_index, entity_text, entity_label.
        boost_entity: Entity string to match (case-insensitive substring match
                      against entity_text).
        boost_factor: Amount added to the normalised cosine similarity score
                      for documents that contain the boost entity.
        top_k: Number of results to return.

    Returns:
        List of (text, boosted_score) tuples sorted by boosted_score descending.
    """
    # Base cosine similarities
    query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-9)
    corpus_norms = np.linalg.norm(corpus_embeddings, axis=1, keepdims=True) + 1e-9
    similarities = (corpus_embeddings / corpus_norms).dot(query_norm)

    # Build set of indices whose entities contain the boost string
    mask = entity_df["entity_text"].str.lower().str.contains(
        boost_entity.lower(), regex=False
    )
    boosted_indices = set(entity_df.loc[mask, "text_index"])

    boosted_scores = similarities.copy()
    for idx in boosted_indices:
        if 0 <= idx < len(corpus_texts):
            boosted_scores[idx] += boost_factor

    top_indices = np.argsort(boosted_scores)[::-1][:top_k]
    return [(corpus_texts[i], float(boosted_scores[i])) for i in top_indices]


# ── Challenge Tier 3: Indexer & Searcher for Scale ────────────────────────────

import json
import os
import time


class Indexer:
    """One-time indexing step: embed corpus and extract entities, persist to disk.

    Usage::

        indexer = Indexer()
        indexer.build(texts, tokenizer, model)
        indexer.save("index/")

        # Later, load without recomputing:
        indexer2 = Indexer()
        indexer2.load("index/")
    """

    def __init__(self):
        self.embeddings = None      # numpy array (n, 768)
        self.texts = []             # parallel list of strings
        self.entity_df = None       # DataFrame with text_index, entity_text, entity_label

    def build(self, texts, tokenizer, model, spacy_model="en_core_web_sm"):
        """Compute embeddings and extract entities for the given texts.

        Args:
            texts: List of strings.
            tokenizer: Hugging Face tokenizer.
            model: Hugging Face model in eval mode.
            spacy_model: spaCy model name for NER.
        """
        self.texts = list(texts)
        self.embeddings = compute_embeddings(self.texts, tokenizer, model)
        self.entity_df = run_ner(self.texts)

    def save(self, directory):
        """Persist embeddings (numpy) and entities (JSON) to *directory*.

        Args:
            directory: Path to folder (created if absent).
        """
        os.makedirs(directory, exist_ok=True)
        np.save(os.path.join(directory, "embeddings.npy"), self.embeddings)
        with open(os.path.join(directory, "texts.json"), "w", encoding="utf-8") as fh:
            json.dump(self.texts, fh, ensure_ascii=False)
        self.entity_df.to_json(
            os.path.join(directory, "entities.json"), orient="records", force_ascii=False
        )

    def load(self, directory):
        """Load a pre-built index from *directory* without recomputing anything.

        Args:
            directory: Path to folder created by :meth:`save`.
        """
        self.embeddings = np.load(os.path.join(directory, "embeddings.npy"))
        with open(os.path.join(directory, "texts.json"), encoding="utf-8") as fh:
            self.texts = json.load(fh)
        self.entity_df = pd.read_json(
            os.path.join(directory, "entities.json"), orient="records"
        )
        self.entity_df["text_index"] = self.entity_df["text_index"].astype(int)

    def add_documents(self, new_texts, tokenizer, model,
                      spacy_model="en_core_web_sm"):
        """Append new documents to the index without recomputing existing embeddings.

        Args:
            new_texts: List of new strings to add.
            tokenizer: Hugging Face tokenizer.
            model: Hugging Face model in eval mode.
            spacy_model: spaCy model name for NER.
        """
        offset = len(self.texts)
        new_embs = compute_embeddings(new_texts, tokenizer, model)
        new_entities = run_ner(new_texts)
        # Shift text_index values so they align with the extended texts list
        new_entities["text_index"] = new_entities["text_index"] + offset

        self.texts.extend(new_texts)
        self.embeddings = np.vstack([self.embeddings, new_embs])
        self.entity_df = pd.concat(
            [self.entity_df, new_entities], ignore_index=True
        )
        self.entity_df["text_index"] = self.entity_df["text_index"].astype(int)


class Searcher:
    """Query interface over a pre-built Indexer.  No corpus re-computation.

    Usage::

        searcher = Searcher(indexer)
        results = searcher.search("climate agreements", tokenizer, model)
    """

    def __init__(self, indexer):
        """
        Args:
            indexer: A fully built (or loaded) :class:`Indexer` instance.
        """
        self._indexer = indexer

    def search(self, query_text, tokenizer, model, top_k=5):
        """Embed the query and return enriched results using the stored index.

        The corpus embeddings are never recomputed — only the single query
        string is passed through the model.

        Args:
            query_text: Raw query string.
            tokenizer: Hugging Face tokenizer (for the query only).
            model: Hugging Face model in eval mode (for the query only).
            top_k: Number of results to return.

        Returns:
            List of enriched result dicts (keys: text, similarity, entities).
        """
        query_emb = compute_embeddings([query_text], tokenizer, model)[0]
        search_results = semantic_search(
            query_emb, self._indexer.embeddings,
            self._indexer.texts, top_k=top_k
        )
        return enrich_with_entities(
            search_results, self._indexer.entity_df, self._indexer.texts
        )


def benchmark_latency(query_text, tokenizer, model, indexer, n_runs=5):
    """Compare query latency: pre-built index vs. on-the-fly embedding.

    Args:
        query_text: Query string.
        tokenizer: Hugging Face tokenizer.
        model: Hugging Face model.
        indexer: A built :class:`Indexer` instance.
        n_runs: Number of repetitions for each approach.

    Returns:
        dict with keys 'precomputed_ms' and 'on_the_fly_ms' (average ms).
    """
    searcher = Searcher(indexer)

    # Pre-computed: only embed the query, search against stored embeddings
    start = time.perf_counter()
    for _ in range(n_runs):
        searcher.search(query_text, tokenizer, model)
    precomputed_ms = (time.perf_counter() - start) / n_runs * 1000

    # On-the-fly: re-embed the entire corpus + query each time
    start = time.perf_counter()
    for _ in range(n_runs):
        corpus_embs = compute_embeddings(indexer.texts, tokenizer, model)
        query_emb = compute_embeddings([query_text], tokenizer, model)[0]
        semantic_search(query_emb, corpus_embs, indexer.texts)
    on_the_fly_ms = (time.perf_counter() - start) / n_runs * 1000

    print(f"\nLatency benchmark ({n_runs} runs, {len(indexer.texts)} docs)")
    print(f"  Pre-computed index : {precomputed_ms:.1f} ms / query")
    print(f"  On-the-fly         : {on_the_fly_ms:.1f} ms / query")
    print(f"  Speedup            : {on_the_fly_ms / (precomputed_ms + 1e-9):.1f}x")
    return {"precomputed_ms": precomputed_ms, "on_the_fly_ms": on_the_fly_ms}


if __name__ == "__main__":
    from transformers import AutoTokenizer, AutoModel

    # ── Base pipeline ──────────────────────────────────────────────────────────
    df = load_and_preprocess("data/climate_articles.csv")
    if df is None:
        raise SystemExit("Could not load dataset.")

    texts = df["text"].tolist()
    print(f"Loaded {len(texts)} texts")

    entities = run_ner(texts)
    print(f"Extracted {len(entities)} entities")

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()
    embs = compute_embeddings(texts, tokenizer, model)
    print(f"Embedding matrix shape: {embs.shape}")

    with open("data/example_queries.txt") as f:
        queries = [line.strip() for line in f if line.strip()]

    print("\n" + "=" * 70)
    print("BASE PIPELINE — DEMO")
    print("=" * 70)
    results = demonstrate_pipeline(df, entities, embs, queries, tokenizer, model)
    for q, enriched in results.items():
        print(f"\nQuery: {q}")
        for r in enriched[:3]:
            print(f"  Score: {r['similarity']:.4f}")
            print(f"  Text : {r['text'][:100]}...")
            print(f"  Ents : {r['entities'][:5]}")

    # ── Tier 1: Hybrid Search ──────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("TIER 1 — HYBRID SEARCH")
    print("=" * 70)
    query_embs = [compute_embeddings([q], tokenizer, model)[0] for q in queries]
    run_hybrid_demo(queries, query_embs, texts, embs, alphas=(0.3, 0.5, 0.7, 1.0))

    # ── Tier 2: Entity-Aware Search ────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("TIER 2 — ENTITY-AWARE SEARCH")
    print("=" * 70)
    demo_query = queries[0]
    demo_qemb = query_embs[0]

    # 2a: entity-type filter — keep only results that mention an ORG
    all_results = semantic_search(demo_qemb, embs, texts, top_k=len(texts))
    filtered = entity_type_filter(all_results, entities, texts, "ORG")
    print(f"\n[Filter] Query: {demo_query}")
    print(f"  Semantic results: {len(all_results)} | After ORG filter: {len(filtered)}")
    for text, score in filtered[:3]:
        print(f"  [{score:.4f}] {text[:90]}...")

    # 2b: entity boost — surface documents mentioning "IPCC"
    boosted = entity_boost_search(
        demo_qemb, embs, texts, entities,
        boost_entity="IPCC", boost_factor=0.15, top_k=5
    )
    print(f"\n[Boost 'IPCC'] Query: {demo_query}")
    for text, score in boosted:
        print(f"  [{score:.4f}] {text[:90]}...")

    # ── Tier 3: Indexer / Searcher for Scale ──────────────────────────────────
    print("\n" + "=" * 70)
    print("TIER 3 — INDEXER / SEARCHER (SCALE ARCHITECTURE)")
    print("=" * 70)

    # Build and save index
    indexer = Indexer()
    indexer.build(texts, tokenizer, model)
    indexer.save("index/")
    print(f"Index saved: {len(indexer.texts)} docs, embeddings {indexer.embeddings.shape}")

    # Load index from disk (simulating a separate query process)
    indexer2 = Indexer()
    indexer2.load("index/")
    print(f"Index loaded: {len(indexer2.texts)} docs")

    # Add new documents without recomputing existing embeddings
    new_docs = ["Offshore wind farms in the North Sea are expanding rapidly."]
    indexer2.add_documents(new_docs, tokenizer, model)
    print(f"After add_documents: {len(indexer2.texts)} docs")

    # Searcher — corpus embeddings never recomputed
    searcher = Searcher(indexer2)
    print(f"\n[Searcher] Query: {queries[0]}")
    for r in searcher.search(queries[0], tokenizer, model, top_k=3):
        print(f"  [{r['similarity']:.4f}] {r['text'][:90]}...")
        print(f"           Ents: {r['entities'][:3]}")

    # Latency benchmark
    benchmark_latency(queries[0], tokenizer, model, indexer2, n_runs=3)
