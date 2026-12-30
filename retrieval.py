"""
AGY Memory Engine - Unified Hybrid Retrieval Core

Single source of truth for multilingual tokenization, vocabulary caching,
weighted BM25 FTS5 search, cosine sqlite-vec search with distance cutoff,
Reciprocal Rank Fusion (RRF) with episode status weighting, typo fallback,
1-hop entity graph expansion, and optional Jev relevance gating.
"""

import difflib
import re
import sqlite3
import time
from typing import Dict, List, Optional

from config import VECTOR_MAX_COSINE_DISTANCE, VECTOR_SEARCH_ENABLED
from jev_gate import gate_relevant
from schema import HAS_SQLITE_VEC, get_db_generation

try:
    from embedder import embed_text, log_vec_query_failure, reciprocal_rank_fusion
    HAS_EMBEDDER = True
except ImportError:
    embed_text = None
    log_vec_query_failure = None
    reciprocal_rank_fusion = None
    HAS_EMBEDDER = False

try:
    from vector_index import get_active_model_fingerprint
except ImportError:
    get_active_model_fingerprint = None


_VOCABULARY_CACHE = {}

PREFERENCE_CATEGORIES = frozenset({"preference", "rule", "preferences"})

EPISODE_STATUS_WEIGHTS = {
    "active": 1.25,
    "cooling": 1.0,
    "historic": 0.80,
    "resolved": 0.75,
    "_default": 0.85,
}

STOPWORDS = {
    # German (de)
    "wie", "was", "wer", "wo", "wann", "warum", "welches", "welche", "welcher", "woher", "wohin",
    "ist", "sind", "war", "waren", "wird", "werden", "habe", "hat", "haben", "auf", "mit", "von",
    "aus", "für", "der", "die", "das", "den", "dem", "des", "ein", "eine", "einer", "einem", "einen",
    "und", "oder", "aber", "auch", "noch", "nur", "schon", "immer", "wieder", "heute", "gestern",
    "morgen", "mein", "meine", "meinen", "meiner", "meinem", "unser", "unsere", "unserem", "unseren",
    "lautet", "läuft", "geht", "bekommt", "macht", "gibt", "zeigt", "registriert", "geregelt",
    "schau", "sag", "zeig", "prüfe", "checke", "bitte", "mal", "uns", "ihr", "ihre", "ihrem", "ihren",
    "bei", "beim", "über", "unter", "vor", "nach", "zu", "zum", "zur", "im", "in", "am", "an",
    "um", "durch", "gegen", "ohne", "zwischen", "seit", "bis", "ich", "du", "er", "sie", "es",
    "wir", "mir", "dir", "mich", "dich", "sich", "euch", "nicht", "kein", "keine", "keinen",
    "keinem", "keiner", "kann", "kannst", "können", "könnte", "soll", "sollst", "sollen", "sollte",
    "will", "willst", "wollen", "muss", "musst", "müssen", "musste", "darf", "dürfen", "mag",
    "möchte", "hatte", "hatten", "wurde", "wurden", "bin", "bist", "seid", "gewesen", "nochmal",
    "denn", "doch", "wohl", "halt", "eben", "etwa", "sehr", "viel", "viele", "mehr", "alles",
    "alle", "etwas", "nichts", "hier", "dort", "da", "dann", "so", "als", "wenn", "weil", "dass",
    "ob", "damit", "sowie", "gab", "aktuell", "aktuelle", "aktueller", "aktuellen", "stand", "danke",

    # English (en)
    "the", "and", "is", "are", "was", "were", "what", "where", "when", "how", "who", "why",
    "which", "with", "from", "for", "about", "can", "could", "would", "should", "have", "has",
    "had", "our", "my", "your", "his", "her", "their", "its", "show", "tell", "check", "find",
    "that", "this", "then", "them", "they", "been", "into", "some", "more", "most", "such",
    "will", "shall", "does", "did", "done", "give", "look", "here", "there",

    # French (fr)
    "le", "la", "les", "un", "une", "des", "du", "de", "et", "ou", "mais", "donc", "car", "ni",
    "dans", "sur", "sous", "avec", "sans", "pour", "par", "ce", "cet", "cette", "ces",
    "mon", "ma", "mes", "ton", "ta", "tes", "son", "sa", "ses", "notre", "votre", "leur",
    "leurs", "nous", "vous", "ils", "elles", "qui", "que", "quoi", "quand", "comment", "pourquoi",
    "est", "sont", "ete", "être", "avoir", "fait", "faire", "montre", "donne",

    # Italian (it)
    "il", "lo", "la", "i", "gli", "le", "un", "uno", "una", "e", "ed", "o", "ma", "anche", "se",
    "per", "con", "su", "tra", "fra", "da", "in", "del", "dello", "della", "dei", "degli", "delle",
    "mio", "mia", "miei", "mie", "tuo", "tua", "tuoi", "tue", "suo", "sua", "suoi", "sue",
    "nostro", "nostra", "nostri", "nostre", "vostro", "vostra", "vostri", "vostre", "loro",
    "che", "chi", "cosa", "quando", "come", "dove", "perche", "perché", "sono", "siamo", "siete",
    "stato", "stata", "fare", "mostra", "dimmi",

    # Spanish (es)
    "el", "la", "los", "las", "un", "una", "unos", "unas", "y", "o", "pero", "sino", "de", "del",
    "a", "al", "en", "con", "por", "para", "sobre", "sin", "mi", "mis", "tu", "tus", "su", "sus",
    "nuestro", "nuestra", "nuestros", "nuestras", "que", "qué", "quien", "quién", "como", "cómo",
    "cuando", "cuándo", "donde", "dónde", "porque", "porqué", "es", "son", "fue", "eran", "sido",
    "ser", "estar", "haber", "hacer", "muestra", "dime",

    # Dutch (nl)
    "de", "het", "een", "en", "of", "maar", "want", "dus", "in", "op", "van", "met", "voor",
    "naar", "uit", "over", "aan", "bij", "om", "door", "mijn", "jouw", "zijn", "haar", "onze",
    "jullie", "hun", "wie", "wat", "waar", "wanneer", "waarom", "hoe", "zijn", "was", "waren",
    "heeft", "hebben", "worden", "wordt", "toon", "laat",

    # Scandinavian (sv / da / no)
    "den", "det", "ett", "og", "och", "eller", "men", "som", "på", "till", "från", "fra",
    "mitt", "mina", "ditt", "dina", "hans", "hennes", "vår", "vårt", "våra", "vad", "hvem",
    "vem", "hvor", "var", "när", "når", "har", "hade", "haft", "bli", "blive", "blivit",

    # Latin / Generic
    "est", "non", "sed", "et", "aut", "cum", "per",
}

STEM_SUFFIXES = (
    "ungen", "heiten", "keiten", "schaft", "lichen", "ischen", "enden", "ation", "ations", "azioni", "azione",
    "aciones", "acion", "menti", "mento", "mente", "ings", "ing", "ies", "ied", "ers", "ung", "heit", "keit",
    "lich", "isch", "end", "ern", "en", "er", "es", "em", "ed", "ly", "os", "as", "es", "ando", "endo", "anti", "ante",
)

SHORT_INFLECTION_SUFFIXES = frozenset({"en", "er", "es", "em", "ed", "ly", "os", "as"})

FUGEN_MORPHEMES = ("s", "en", "n", "er", "e")


def clear_vocabulary_cache() -> None:
    """Clear the cached DB vocabulary (called after writes)."""
    _VOCABULARY_CACHE.clear()


def get_all_vocabulary(cursor) -> set:
    """Retrieve indexed vocabulary tokens from all tables for fuzzy correction and compound validation."""
    import os

    path = cursor.execute("PRAGMA database_list").fetchone()[2]
    # File identity prevents cache reuse after a DB is replaced at the same path.
    identity = (path, os.stat(path).st_ino) if path else None
    cached = _VOCABULARY_CACHE.get(identity) if identity else None
    if cached and time.monotonic() - cached[0] < 60:
        return set(cached[1])
    vocab = set()
    cursor.execute("SELECT id, category, fact, keywords FROM memories")
    for fid, cat, fact, kws in cursor.fetchall():
        tokens = re.findall(r"[\w]{2,}", f"{fid} {cat or ''} {fact} {kws or ''}".lower(), re.UNICODE)
        vocab.update(tokens)

    cursor.execute("SELECT id, topic, title, narrative, entities, stance, keywords FROM episodes")
    for row in cursor.fetchall():
        text = " ".join(str(x) for x in row if x)
        tokens = re.findall(r"[\w]{2,}", text.lower(), re.UNICODE)
        vocab.update(tokens)

    cursor.execute("SELECT id, category, insight, context, keywords FROM learnings")
    for row in cursor.fetchall():
        text = " ".join(str(x) for x in row if x)
        tokens = re.findall(r"[\w]{2,}", text.lower(), re.UNICODE)
        vocab.update(tokens)

    cursor.execute("SELECT source_id, target_id, relation FROM entity_links")
    for row in cursor.fetchall():
        tokens = re.findall(r"[\w]{2,}", f"{row[0]} {row[1]} {row[2]}".lower(), re.UNICODE)
        vocab.update(tokens)

    if identity:
        _VOCABULARY_CACHE[identity] = (time.monotonic(), frozenset(vocab))
    return vocab


def extract_multilingual_tokens(query: str, vocab: set = None) -> List[str]:
    """Extract search terms, perform conservative multilingual suffix stemming,
    and decompose unseen compound nouns with Fugenmorphemes & vocabulary validation.
    """
    raw_words = re.findall(r"[\w]+", query.lower(), re.UNICODE)
    base_words = [w for w in raw_words if len(w) >= 2 and w not in STOPWORDS]

    expanded_words = set(base_words)

    for w in base_words:
        # 1. Conservative Morphological Stemming / Suffix Normalization
        if len(w) >= 5:
            for sfx in STEM_SUFFIXES:
                if w.endswith(sfx):
                    stem = w[:-len(sfx)]
                    if sfx in SHORT_INFLECTION_SUFFIXES:
                        if len(stem) < 4:
                            continue
                        if vocab and w in vocab and stem not in vocab:
                            continue
                    elif len(stem) < 3:
                        continue
                    if stem not in STOPWORDS:
                        expanded_words.add(stem)
                        break

        # 2. Multilingual Compound Sub-Token Splitting (skip words already in vocab)
        if len(w) >= 8 and not (vocab and w in vocab):
            vocab_matches = set()
            unmatched_candidates = set()

            for split_len in range(4, len(w) - 3):
                p1, p2 = w[:split_len], w[split_len:]
                pairs = [(p1, p2)]

                # Interfix / Fugenmorpheme Handling
                for f in FUGEN_MORPHEMES:
                    if p1.endswith(f) and len(p1) - len(f) >= 3:
                        pairs.append((p1[:-len(f)], p2))

                for part1, part2 in pairs:
                    if part1 not in STOPWORDS and len(part1) >= 4 and part2 not in STOPWORDS and len(part2) >= 4:
                        if vocab and (part1 in vocab or part2 in vocab):
                            if part1 in vocab:
                                vocab_matches.add(part1)
                            if part2 in vocab:
                                vocab_matches.add(part2)
                        else:
                            unmatched_candidates.add(part1)
                            unmatched_candidates.add(part2)

            if vocab_matches:
                expanded_words.update(vocab_matches)
            elif not vocab:
                expanded_words.update(unmatched_candidates)

    return sorted(expanded_words)


def _build_fts_query(words: List[str]) -> str:
    return " OR ".join(f'"{w}"*' if len(w) >= 4 else f'"{w}"' for w in words)


def _fts_search_facts(cursor, fts_query: str, pool: int, exclude_preference_facts: bool) -> List[dict]:
    try:
        cursor.execute(
            """
            SELECT m.id, m.category, m.fact
            FROM memories m
            JOIN memories_fts f ON m.id = f.id
            WHERE memories_fts MATCH ?
            ORDER BY bm25(memories_fts, 3.0, 1.0, 2.0, 4.0) ASC
            LIMIT ?
            """,
            (fts_query, pool),
        )
        rows = cursor.fetchall()
    except sqlite3.OperationalError:
        return []
    out = []
    for fid, cat, fact in rows:
        if exclude_preference_facts and cat in PREFERENCE_CATEGORIES:
            continue
        out.append({"id": fid, "category": cat, "fact": fact})
    return out


def _fts_search_episodes(cursor, fts_query: str, pool: int) -> List[dict]:
    try:
        cursor.execute(
            """
            SELECT e.id, e.topic, e.title, e.period, e.status, e.narrative, e.entities, e.stance
            FROM episodes e
            JOIN episodes_fts f ON e.id = f.id
            WHERE episodes_fts MATCH ?
            ORDER BY bm25(episodes_fts, 2.0, 1.5, 4.0, 1.0, 3.0, 1.5, 4.0) ASC
            LIMIT ?
            """,
            (fts_query, pool),
        )
        rows = cursor.fetchall()
    except sqlite3.OperationalError:
        return []
    return [
        {
            "id": r[0],
            "topic": r[1],
            "title": r[2],
            "period": r[3],
            "status": r[4],
            "narrative": r[5],
            "entities": r[6],
            "stance": r[7],
        }
        for r in rows
    ]


def _fts_search_learnings(cursor, fts_query: str, pool: int) -> List[dict]:
    try:
        cursor.execute(
            """
            SELECT l.id, l.category, l.insight, l.context
            FROM learnings l
            JOIN learnings_fts f ON l.id = f.id
            WHERE learnings_fts MATCH ?
            ORDER BY bm25(learnings_fts, 2.0, 1.0, 3.0, 1.0, 4.0) ASC
            LIMIT ?
            """,
            (fts_query, pool),
        )
        rows = cursor.fetchall()
    except sqlite3.OperationalError:
        return []
    return [
        {"id": r[0], "category": r[1], "insight": r[2], "context": r[3]}
        for r in rows
    ]


def _vec_search_facts(cursor, cur_gen: str, active_fp: str, query_emb, pool: int, cutoff: float, exclude_preference_facts: bool) -> List[dict]:
    try:
        cursor.execute(
            """
            WITH eligible AS (
                SELECT s.entity_id
                FROM vector_index_state s
                JOIN memories m ON m.id = s.entity_id
                JOIN entity_revisions r ON r.entity_type = 'memories' AND r.entity_id = s.entity_id
                WHERE s.entity_type = 'memories'
                  AND s.indexed_revision = r.revision
                  AND s.generation = ?
                  AND s.model_fingerprint = ?
            )
            SELECT m.id, m.category, m.fact, v.distance
            FROM vec_memories v
            JOIN memories m ON m.id = v.id
            WHERE v.embedding MATCH ? AND k = ? AND v.id IN eligible
            ORDER BY v.distance ASC
            """,
            (cur_gen, active_fp, query_emb, pool),
        )
        rows = cursor.fetchall()
    except Exception as e:
        if log_vec_query_failure:
            log_vec_query_failure("vec_memories", e)
        return []
    out = []
    for fid, cat, fact, dist in rows:
        if dist is not None and dist > cutoff:
            continue
        if exclude_preference_facts and cat in PREFERENCE_CATEGORIES:
            continue
        out.append({"id": fid, "category": cat, "fact": fact, "distance": dist})
    return out


def _vec_search_episodes(cursor, cur_gen: str, active_fp: str, query_emb, pool: int, cutoff: float) -> List[dict]:
    try:
        cursor.execute(
            """
            WITH eligible AS (
                SELECT s.entity_id
                FROM vector_index_state s
                JOIN episodes e ON e.id = s.entity_id
                JOIN entity_revisions r ON r.entity_type = 'episodes' AND r.entity_id = s.entity_id
                WHERE s.entity_type = 'episodes'
                  AND s.indexed_revision = r.revision
                  AND s.generation = ?
                  AND s.model_fingerprint = ?
            )
            SELECT e.id, e.topic, e.title, e.period, e.status, e.narrative, e.entities, e.stance, v.distance
            FROM vec_episodes v
            JOIN episodes e ON e.id = v.id
            WHERE v.embedding MATCH ? AND k = ? AND v.id IN eligible
            ORDER BY v.distance ASC
            """,
            (cur_gen, active_fp, query_emb, pool),
        )
        rows = cursor.fetchall()
    except Exception as e:
        if log_vec_query_failure:
            log_vec_query_failure("vec_episodes", e)
        return []
    return [
        {
            "id": r[0],
            "topic": r[1],
            "title": r[2],
            "period": r[3],
            "status": r[4],
            "narrative": r[5],
            "entities": r[6],
            "stance": r[7],
            "distance": r[8],
        }
        for r in rows
        if r[8] is None or r[8] <= cutoff
    ]


def _vec_search_learnings(cursor, cur_gen: str, active_fp: str, query_emb, pool: int, cutoff: float) -> List[dict]:
    try:
        cursor.execute(
            """
            WITH eligible AS (
                SELECT s.entity_id
                FROM vector_index_state s
                JOIN learnings l ON l.id = s.entity_id
                JOIN entity_revisions r ON r.entity_type = 'learnings' AND r.entity_id = s.entity_id
                WHERE s.entity_type = 'learnings'
                  AND s.indexed_revision = r.revision
                  AND s.generation = ?
                  AND s.model_fingerprint = ?
            )
            SELECT l.id, l.category, l.insight, l.context, v.distance
            FROM vec_learnings v
            JOIN learnings l ON l.id = v.id
            WHERE v.embedding MATCH ? AND k = ? AND v.id IN eligible
            ORDER BY v.distance ASC
            """,
            (cur_gen, active_fp, query_emb, pool),
        )
        rows = cursor.fetchall()
    except Exception as e:
        if log_vec_query_failure:
            log_vec_query_failure("vec_learnings", e)
        return []
    return [
        {"id": r[0], "category": r[1], "insight": r[2], "context": r[3], "distance": r[4]}
        for r in rows
        if r[4] is None or r[4] <= cutoff
    ]


def hybrid_retrieve(
    conn,
    query: str,
    *,
    limit_facts: int = 5,
    limit_episodes: int = 5,
    limit_learnings: int = 5,
    include_preferences: bool = False,
    exclude_preference_facts: bool = False,
    use_vectors: bool = True,
    max_cosine_distance: Optional[float] = None,
    include_graph_links: bool = True,
    graph_link_limit: int = 5,
    apply_jev_gate: bool = True,
) -> Dict[str, list]:
    """Unified multi-layer hybrid retrieval across memories, episodes, learnings, and entity links."""
    cursor = conn.cursor()
    preferences: List[dict] = []
    if include_preferences:
        cursor.execute(
            """
            SELECT id, category, fact
            FROM memories
            WHERE category IN ('preference', 'rule', 'preferences')
            ORDER BY id ASC LIMIT 100
            """
        )
        preferences = [{"id": r[0], "category": r[1], "fact": r[2]} for r in cursor.fetchall()]

    if not query or not str(query).strip() or not re.search(r"\w", str(query), re.UNICODE):
        return {
            "tokens": [],
            "preferences": preferences,
            "facts": [],
            "episodes": [],
            "learnings": [],
            "linked_context": [],
            "entity_links": [],
        }

    q_str = str(query).strip()
    vocab = get_all_vocabulary(cursor)
    words = extract_multilingual_tokens(q_str, vocab)[:32]

    pref_pad = len(preferences) if exclude_preference_facts else 0
    pool_facts = min(100, max(20, limit_facts * 4) + pref_pad) if limit_facts > 0 else 0
    pool_episodes = min(100, max(20, limit_episodes * 4)) if limit_episodes > 0 else 0
    pool_learnings = min(100, max(20, limit_learnings * 4)) if limit_learnings > 0 else 0

    # --- 1. Lexical Search (FTS5 with weighted BM25 & over-fetching) ---
    fts_facts: List[dict] = []
    fts_episodes: List[dict] = []
    fts_learnings: List[dict] = []
    fts_query: Optional[str] = None
    if words:
        fts_query = _build_fts_query(words)
        if pool_facts:
            fts_facts = _fts_search_facts(cursor, fts_query, pool_facts, exclude_preference_facts)
        if pool_episodes:
            fts_episodes = _fts_search_episodes(cursor, fts_query, pool_episodes)
        if pool_learnings:
            fts_learnings = _fts_search_learnings(cursor, fts_query, pool_learnings)

    # --- 2. Semantic Vector Search (sqlite-vec cosine distance with cutoff) ---
    vec_facts: List[dict] = []
    vec_episodes: List[dict] = []
    vec_learnings: List[dict] = []
    cutoff = VECTOR_MAX_COSINE_DISTANCE if max_cosine_distance is None else float(max_cosine_distance)
    if (
        use_vectors
        and HAS_EMBEDDER
        and HAS_SQLITE_VEC
        and VECTOR_SEARCH_ENABLED
        and embed_text is not None
        and get_active_model_fingerprint is not None
    ):
        cur_gen = get_db_generation(conn)
        active_fp = get_active_model_fingerprint(conn)
        has_indexed = None
        try:
            has_indexed = cursor.execute(
                "SELECT 1 FROM vector_index_state WHERE generation = ? AND model_fingerprint = ? LIMIT 1",
                (cur_gen, active_fp),
            ).fetchone()
        except sqlite3.OperationalError:
            has_indexed = None

        if has_indexed:
            query_emb = embed_text(q_str)
            if query_emb is not None:
                if pool_facts:
                    vec_facts = _vec_search_facts(
                        cursor, cur_gen, active_fp, query_emb, pool_facts, cutoff, exclude_preference_facts
                    )
                if pool_episodes:
                    vec_episodes = _vec_search_episodes(
                        cursor, cur_gen, active_fp, query_emb, pool_episodes, cutoff
                    )
                if pool_learnings:
                    vec_learnings = _vec_search_learnings(
                        cursor, cur_gen, active_fp, query_emb, pool_learnings, cutoff
                    )

    # --- 3. Typo / Fuzzy Fallback (only when both FTS and vector return no facts/episodes) ---
    if (
        words
        and not fts_facts
        and not vec_facts
        and not fts_episodes
        and not vec_episodes
        and any(len(w) >= 4 for w in words)
    ):
        corrected_words = []
        for w in words:
            if len(w) >= 4 and w not in vocab:
                sim_cutoff = 0.75 if len(w) >= 5 else 0.80
                closest = difflib.get_close_matches(w, vocab, n=1, cutoff=sim_cutoff)
                if closest:
                    corrected_words.append(closest[0])
            elif w in vocab:
                corrected_words.append(w)

        if corrected_words:
            fuzzy_fts = _build_fts_query(corrected_words)
            if pool_facts:
                fts_facts = _fts_search_facts(cursor, fuzzy_fts, pool_facts, exclude_preference_facts)
            if pool_episodes:
                fts_episodes = _fts_search_episodes(cursor, fuzzy_fts, pool_episodes)

    # --- 4. Reciprocal Rank Fusion (with post-RRF episode status weighting) ---
    if HAS_EMBEDDER and reciprocal_rank_fusion:
        facts = reciprocal_rank_fusion(fts_facts, vec_facts, limit=limit_facts) if limit_facts > 0 else []
        episodes = (
            reciprocal_rank_fusion(
                fts_episodes, vec_episodes, limit=limit_episodes, status_weights=EPISODE_STATUS_WEIGHTS
            )
            if limit_episodes > 0
            else []
        )
        learnings = (
            reciprocal_rank_fusion(fts_learnings, vec_learnings, limit=limit_learnings)
            if limit_learnings > 0
            else []
        )
    else:
        facts = fts_facts[:limit_facts] if limit_facts > 0 else []
        if limit_episodes > 0:
            default_w = EPISODE_STATUS_WEIGHTS["_default"]
            episodes = sorted(
                fts_episodes,
                key=lambda r: EPISODE_STATUS_WEIGHTS.get(r.get("status"), default_w),
                reverse=True,
            )[:limit_episodes]
        else:
            episodes = []
        learnings = fts_learnings[:limit_learnings] if limit_learnings > 0 else []

    # --- 5. 1-Hop Entity Graph Expansion & Link Search ---
    linked_context: List[str] = []
    entity_links: List[dict] = []
    if include_graph_links:
        seen_fact_ids = {r["id"] for r in preferences} | {r["id"] for r in facts}
        seen_episode_ids = {r["id"] for r in episodes}
        seen_learning_ids = {r["id"] for r in learnings}
        matched_ids = [r["id"] for r in facts] + [r["id"] for r in episodes] + [r["id"] for r in learnings]
        seen_edges = set()

        if matched_ids and graph_link_limit > 0:
            placeholders = ",".join("?" * len(matched_ids))
            cursor.execute(
                f"""
                SELECT source_id, target_id, relation FROM entity_links
                WHERE source_id IN ({placeholders}) OR target_id IN ({placeholders})
                LIMIT ?
                """,
                matched_ids + matched_ids + [graph_link_limit],
            )
            links = cursor.fetchall()
            matched_set = set(matched_ids)
            for src, tgt, rel in links:
                edge_key = (src, tgt, rel)
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    entity_links.append({"source": src, "target": tgt, "relation": rel})

                linked_target = tgt if src in matched_set else src
                if linked_target not in (seen_fact_ids | seen_episode_ids | seen_learning_ids):
                    mf = cursor.execute(
                        "SELECT id, category, fact FROM memories WHERE id = ?", (linked_target,)
                    ).fetchone()
                    if mf:
                        linked_context.append(f"Linked Fact via '{rel}': ({mf[1]}) {mf[2]}")
                        seen_fact_ids.add(mf[0])
                        continue
                    me = cursor.execute(
                        "SELECT id, title, status, narrative FROM episodes WHERE id = ?", (linked_target,)
                    ).fetchone()
                    if me:
                        linked_context.append(f"Linked Episode via '{rel}': [{me[1]} | {me[2]}] {me[3]}")
                        seen_episode_ids.add(me[0])
                        continue
                    ml = cursor.execute(
                        "SELECT id, category, insight, context FROM learnings WHERE id = ?", (linked_target,)
                    ).fetchone()
                    if ml:
                        linked_context.append(
                            f"Linked Learning via '{rel}': ({ml[1]}) {ml[2]} [Context: {ml[3] or ''}]"
                        )
                        seen_learning_ids.add(ml[0])

        edge_cap = max(graph_link_limit, limit_facts)
        if words and fts_query and len(entity_links) < edge_cap:
            try:
                cursor.execute(
                    """
                    SELECT l.source_id, l.target_id, l.relation
                    FROM entity_links l
                    JOIN entity_links_fts f
                      ON l.source_id = f.source_id AND l.target_id = f.target_id AND l.relation = f.relation
                    WHERE entity_links_fts MATCH ?
                    LIMIT ?
                    """,
                    (fts_query, edge_cap),
                )
                for src, tgt, rel in cursor.fetchall():
                    edge_key = (src, tgt, rel)
                    if edge_key not in seen_edges:
                        seen_edges.add(edge_key)
                        entity_links.append({"source": src, "target": tgt, "relation": rel})
                        if len(entity_links) >= edge_cap:
                            break
            except sqlite3.OperationalError:
                pass

    # --- 6. Optional Jev Relevance Gate (single call, fail-open; no-op when disabled) ---
    if apply_jev_gate:
        fact_group = preferences + facts
        groups = [fact_group, episodes, learnings, linked_context]
        gate_texts = (
            [r["fact"] for r in fact_group]
            + [f"{r['title']} {r['narrative']} {r.get('stance') or ''}" for r in episodes]
            + [f"{r['insight']} {r.get('context') or ''}" for r in learnings]
            + linked_context
        )
        mask = gate_relevant(q_str, gate_texts)
        pos = 0
        for i, rows in enumerate(groups):
            span = len(rows)
            groups[i] = [row for row, keep in zip(rows, mask[pos:pos + span]) if keep]
            pos += span
        if include_preferences:
            kept_fact_ids = {r["id"] for r in groups[0]}
            preferences = [r for r in preferences if r["id"] in kept_fact_ids]
            facts = [r for r in facts if r["id"] in kept_fact_ids]
        else:
            facts = groups[0]
        episodes, learnings, linked_context = groups[1], groups[2], groups[3]

    return {
        "tokens": words,
        "preferences": preferences,
        "facts": facts,
        "episodes": episodes,
        "learnings": learnings,
        "linked_context": linked_context,
        "entity_links": entity_links,
    }
