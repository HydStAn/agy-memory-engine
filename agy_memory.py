#!/usr/bin/env python3
"""
AGY Memory Engine - Multi-Layer Cognitive Memory Component
- Layer 1: Semantic Fact-Store (SQLite FTS5: IPs, configs, hardware, master data)
- Layer 2: Narrative & Episodic Store (Themen-Dossiers, Chroniken, Beziehungsdynamiken, Verläufe)
- Layer 3: Experiential & Learnings Store (Erkenntnisse, Heuristiken, Urteile, Haltungen)
- Feature: Entity Graph & Relationships (Entity Linking)
- Feature: Automatic Episode Aging & State Decay (active -> cooling -> historic)
"""

import sys
import os
import sqlite3
import argparse
import re
import subprocess
import json
import difflib
import datetime
import logging
import tempfile
import time
from pathlib import Path
from contextlib import contextmanager, nullcontext, closing

import schema
from schema import db_session, DB_PATH, PROTECTED_CATEGORIES
from jev_gate import gate_relevant
from config import (
    MODEL_NAME,
    CONSOLIDATION_MODEL_NAME,
    DEFAULT_MODEL,
    CACHE_PATH,
    AGY_BIN, MODEL_EXPLICIT, archive_path, sync_lock_path, STRICT_GRAPH
)
try:
    from embedder import upsert_vector, delete_vector, build_text_repr
except ImportError:
    upsert_vector = None
    delete_vector = None
    build_text_repr = None

__version__ = "2.7.0"

logger = logging.getLogger("agy_memory")
if not logger.handlers:
    logger.addHandler(logging.StreamHandler(sys.stderr))
logger.setLevel(logging.INFO)
logger.propagate = False
_VOCABULARY_CACHE = {}


class SyncBusyError(RuntimeError):
    """Extraction could not acquire its lock; the turn must be retried."""


class SyncExtractionError(RuntimeError):
    """Extraction or persistence failed; the turn must not be acknowledged."""


@contextmanager
def _writer(connection=None):
    """Reuse the caller's transaction, or commit one standalone operation."""
    if connection is not None:
        yield connection
    else:
        with db_session() as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
    _VOCABULARY_CACHE.clear()


from taxonomy import (
    CANONICAL_FACT_CATEGORIES, CANONICAL_LEARNING_CATEGORIES,
    CANONICAL_EPISODE_TOPICS, CANONICAL_RELATIONS, CANONICAL_EPISODE_STATUSES,
    _CATEGORY_ALIASES, _normalize_category, validate_category, require_text, map_relation,
)


STOPWORDS = {
    # German (de)
    "wie", "was", "wer", "wo", "wann", "warum", "welches", "welche", "welcher", "woher", "wohin",
    "ist", "sind", "war", "waren", "wird", "werden", "habe", "hat", "haben", "auf", "mit", "von",
    "aus", "für", "der", "die", "das", "den", "dem", "des", "ein", "eine", "einer", "einem", "einen",
    "und", "oder", "aber", "auch", "noch", "nur", "schon", "immer", "wieder", "heute", "gestern",
    "morgen", "mein", "meine", "meinen", "meiner", "meinem", "unser", "unsere", "unserem", "unseren",
    "lautet", "läuft", "geht", "bekommt", "macht", "gibt", "zeigt", "registriert", "geregelt",
    "schau", "sag", "zeig", "prüfe", "checke", "bitte", "mal", "uns", "ihr", "ihre", "ihrem", "ihren",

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
    "est", "non", "sed", "et", "aut", "cum", "per"
}

STEM_SUFFIXES = (
    "ungen", "heiten", "keiten", "schaft", "lichen", "ischen", "enden", "ation", "ations", "azioni", "azione",
    "aciones", "acion", "menti", "mento", "mente", "ings", "ing", "ies", "ied", "ers", "ung", "heit", "keit",
    "lich", "isch", "end", "ern", "en", "er", "es", "em", "ed", "ly", "os", "as", "es", "ando", "endo", "anti", "ante"
)

FUGEN_MORPHEMES = ("s", "en", "n", "er", "e")

def extract_multilingual_tokens(query: str, vocab: set = None) -> list[str]:
    """Extract search terms, perform multilingual morphological suffix stemming,
    and decompose compound nouns with Fugenmorphemes & database vocabulary validation.
    """
    raw_words = re.findall(r'[\w]+', query.lower(), re.UNICODE)
    base_words = [w for w in raw_words if len(w) >= 2 and w not in STOPWORDS]

    expanded_words = set(base_words)

    for w in base_words:
        # 1. Morphological Stemming / Suffix Normalization
        if len(w) >= 5:
            for sfx in STEM_SUFFIXES:
                if w.endswith(sfx) and len(w) - len(sfx) >= 3:
                    stem = w[:-len(sfx)]
                    if stem not in STOPWORDS and len(stem) >= 3:
                        expanded_words.add(stem)
                        break

        # 2. Multilingual Compound Sub-Token Splitting with Vocabulary Validation
        if len(w) >= 8:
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

TRIVIAL_PROMPT_RE = re.compile(
    r'^(yes|no|ok|okay|sure|thanks|thank you|y|n|yep|nope|yeah|nah|'
    r'hi|hey|hello|yo|sup|1|2|3|4|5|'
    r'continue|go ahead|do it|proceed|got it|cool|nice|great|done|next|lgtm|k)'
    r'[\s!?.:;,"\'' + r'~\u2018\u2019\u201c\u201d\u2014\u2013\u2026()\[\]{}<>*&^%$#@!+=`\u00a0]*$',
    re.IGNORECASE,
)

def get_existing_database_inventory() -> dict:
    """Retrieve the full inventory of existing keys/IDs across all three layers and entity links."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM memories")
        fact_keys = [row[0] for row in cursor.fetchall()]
        cursor.execute("SELECT id, title, topic, status FROM episodes")
        episode_keys = [{"id": row[0], "title": row[1], "topic": row[2], "status": row[3]} for row in cursor.fetchall()]
        cursor.execute("SELECT id, category FROM learnings")
        learning_keys = [{"id": row[0], "category": row[1]} for row in cursor.fetchall()]
        cursor.execute("SELECT source_id, target_id, relation FROM entity_links")
        link_keys = [{"source": row[0], "target": row[1], "relation": row[2]} for row in cursor.fetchall()]
        return {
            "fact_keys": fact_keys,
            "episodes": episode_keys,
            "learnings": learning_keys,
            "entity_links": link_keys
        }

def get_cached_model() -> str:
    """Read model from config (.env/env var) or cached file on disk, otherwise return default."""
    if MODEL_EXPLICIT or (MODEL_NAME and MODEL_NAME != DEFAULT_MODEL):
        return MODEL_NAME
    if os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, "r", encoding="utf-8") as f:
                val = f.read().strip()
                if val:
                    return val
        except Exception:
            pass
    return MODEL_NAME or DEFAULT_MODEL

def discover_and_cache_latest_flash_low_model() -> str:
    """Scan agy models list for the newest Gemini Flash model and persist it to disk."""
    try:
        res = subprocess.run([AGY_BIN, "models"], capture_output=True, text=True, timeout=10,
                             env=dict(os.environ, AGY_INTERNAL_INVOCATION="1", AGY_SAGE_DISABLED="1"))
        lines = res.stdout.splitlines()
        for line in lines:
            parts = line.strip().split()
            if parts and ("flash" in parts[0].lower() or "hydrogen" in parts[0].lower()) and "low" in parts[0].lower():
                model_id = parts[0]
                try:
                    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
                    with open(CACHE_PATH, "w", encoding="utf-8") as f:
                        f.write(model_id)
                except Exception:
                    pass
                return model_id
    except Exception:
        pass
    return DEFAULT_MODEL

def is_trivial_prompt(text: str) -> bool:
    """Check if a prompt is too trivial to warrant memory processing."""
    if not text or not text.strip():
        return True
    stripped = text.strip()
    if stripped.split(maxsplit=1)[0] in {"/help", "/clear", "/status", "/model", "/compact", "/new"}:
        return True
    return bool(TRIVIAL_PROMPT_RE.match(stripped))

def get_all_vocabulary(cursor) -> set:
    """Retrieve indexed vocabulary tokens from all tables for fast fuzzy/typo correction and compound validation."""
    path = cursor.execute("PRAGMA database_list").fetchone()[2]
    # File identity prevents cache reuse after a DB is replaced at the same path.
    identity = (path, os.stat(path).st_ino) if path else None
    cached = _VOCABULARY_CACHE.get(identity) if identity else None
    if cached and time.monotonic() - cached[0] < 60:
        return set(cached[1])
    vocab = set()
    cursor.execute("SELECT id, category, fact, keywords FROM memories")
    for fid, cat, fact, kws in cursor.fetchall():
        tokens = re.findall(r'[\w]{2,}', f"{fid} {cat or ''} {fact} {kws or ''}".lower(), re.UNICODE)
        vocab.update(tokens)
    
    cursor.execute("SELECT id, topic, title, narrative, entities, stance, keywords FROM episodes")
    for row in cursor.fetchall():
        text = " ".join([str(x) for x in row if x])
        tokens = re.findall(r'[\w]{2,}', text.lower(), re.UNICODE)
        vocab.update(tokens)

    cursor.execute("SELECT id, category, insight, context, keywords FROM learnings")
    for row in cursor.fetchall():
        text = " ".join([str(x) for x in row if x])
        tokens = re.findall(r'[\w]{2,}', text.lower(), re.UNICODE)
        vocab.update(tokens)

    cursor.execute("SELECT source_id, target_id, relation FROM entity_links")
    for row in cursor.fetchall():
        tokens = re.findall(r'[\w]{2,}', f"{row[0]} {row[1]} {row[2]}".lower(), re.UNICODE)
        vocab.update(tokens)

    if identity:
        _VOCABULARY_CACHE[identity] = (time.monotonic(), frozenset(vocab))
    return vocab

def _assert_entity_identity(conn, table, entity_id):
    for other in ('memories','episodes','learnings'):
        if other != table and conn.execute(f'SELECT 1 FROM {other} WHERE id=?', (entity_id,)).fetchone():
            raise ValueError(f'Entity ID already belongs to {other}: {entity_id}')


def link_entities(source_id: str, target_id: str, relation: str, connection=None):
    """Create or update a directional entity link / relationship."""
    source_id, target_id, relation = map_relation(require_text(source_id, 'source'), require_text(target_id, 'target'), relation)
    with _writer(connection) as conn:
        for endpoint in (source_id,target_id):
            count = sum(bool(conn.execute(f'SELECT 1 FROM {table} WHERE id=?', (endpoint,)).fetchone()) for table in ('memories','episodes','learnings'))
            if count != 1:
                raise ValueError(f'Graph endpoint must identify exactly one content entity: {endpoint}')
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO entity_links (source_id, target_id, relation)
            VALUES (?, ?, ?)
            ON CONFLICT(source_id, target_id, relation) DO NOTHING;
        """, (source_id.strip(), target_id.strip(), relation.strip()))

def unlink_entities(source_id: str, target_id: str, relation: str = None):
    """Remove entity link(s) between two IDs."""
    if relation is not None:
        source_id, target_id, relation = map_relation(source_id.strip(), target_id.strip(), relation)
    with db_session() as conn:
        cursor = conn.cursor()
        if relation:
            cursor.execute("DELETE FROM entity_links WHERE source_id = ? AND target_id = ? AND relation = ?", (source_id, target_id, relation))
        else:
            cursor.execute("DELETE FROM entity_links WHERE (source_id = ? AND target_id = ?) OR (source_id = ? AND target_id = ?)", (source_id, target_id, target_id, source_id))
        conn.commit()

def list_entity_links(entity_id: str = None) -> list:
    """Retrieve entity links, optionally filtered by entity."""
    with db_session() as conn:
        cursor = conn.cursor()
        if entity_id:
            cursor.execute("""
                SELECT source_id, target_id, relation FROM entity_links
                WHERE source_id = ? OR target_id = ?
                ORDER BY source_id, target_id
            """, (entity_id, entity_id))
        else:
            cursor.execute("SELECT source_id, target_id, relation FROM entity_links ORDER BY source_id, target_id")
        return cursor.fetchall()

def age_episodes(days_to_cooling: int = 30, days_to_historic: int = 90) -> dict:
    """Evaluate and transition episode lifecycles based on updated_at age:
    - 'active' -> 'cooling' if not updated for > days_to_cooling (default: 30 days)
    - 'cooling' -> 'historic' if not updated for > days_to_historic (default: 90 days)
    - 'resolved' remains 'resolved'.
    """
    cooled = []
    historied = []
    with db_session() as conn:
        cursor = conn.cursor()
        
        # 1. active -> cooling
        cursor.execute("""
            SELECT id, title, updated_at FROM episodes
            WHERE status = 'active'
            AND updated_at < datetime('now', '-' || ? || ' days')
        """, (days_to_cooling,))
        to_cool = cursor.fetchall()
        for eid, title, updated in to_cool:
            cursor.execute("UPDATE episodes SET status = 'cooling' WHERE id = ?", (eid,))
            cooled.append((eid, title, updated))

        # 2. cooling -> historic
        cursor.execute("""
            SELECT id, title, updated_at FROM episodes
            WHERE status = 'cooling'
            AND updated_at < datetime('now', '-' || ? || ' days')
        """, (days_to_historic,))
        to_historic = cursor.fetchall()
        for eid, title, updated in to_historic:
            cursor.execute("UPDATE episodes SET status = 'historic' WHERE id = ?", (eid,))
            historied.append((eid, title, updated))

        conn.commit()

    return {"cooled": cooled, "historied": historied}

def prefetch(query: str, limit_facts: int = 3, limit_episodes: int = 2, limit_learnings: int = 2, quiet: bool = False, max_context_bytes: int = 24000):
    """Multi-layer prefetch with:
    1. Persistent preferences & rules (Layer 1)
    2. FTS5 exact + typo fuzzy search (Facts, Episodes with status weighting, Learnings)
    3. Entity Graph Expansion (1-hop linked facts/episodes/learnings)
    """
    if not isinstance(query, str) or len(query) > 16000:
        raise ValueError('Query must be text up to 16000 characters')
    limit_facts, limit_episodes, limit_learnings = [max(0, min(int(n), 100)) for n in (limit_facts, limit_episodes, limit_learnings)]
    max_context_bytes = max(256, min(int(max_context_bytes), 1_000_000))
    if is_trivial_prompt(query):
        return {} if quiet else None

    with db_session() as conn:
        cursor = conn.cursor()

        # 1. Always load persistent preferences and rules
        cursor.execute("""
            SELECT id, category, fact 
            FROM memories 
            WHERE category IN ('preference', 'rule', 'preferences')
            ORDER BY id ASC LIMIT 100
        """)
        pref_rows = cursor.fetchall()
        seen_fact_ids = {r[0] for r in pref_rows}
        query_matched_fact_ids = set()
        seen_episode_ids = set()
        seen_learning_ids = set()

        # 2. Extract search terms & multilingual compound sub-tokens with vocabulary validation
        vocab = get_all_vocabulary(cursor)
        words = extract_multilingual_tokens(query, vocab)[:32]

        fact_rows = []
        episode_rows = []
        learning_rows = []

        if words:
            fts_terms = [f'"{w}"*' if len(w) >= 4 else f'"{w}"' for w in words]
            fts_query = " OR ".join(fts_terms)

            # Query Memories FTS via JOIN
            try:
                cursor.execute("""
                    SELECT m.id, m.category, m.fact 
                    FROM memories m
                    JOIN memories_fts f ON m.id = f.id
                    WHERE memories_fts MATCH ?
                    ORDER BY f.rank
                    LIMIT ?;
                """, (fts_query, limit_facts + len(seen_fact_ids)))
                for r in cursor.fetchall():
                    if r[0] not in seen_fact_ids and r[1] not in ('preference', 'rule', 'preferences'):
                        fact_rows.append(r)
                        seen_fact_ids.add(r[0])
                        query_matched_fact_ids.add(r[0])
                        if len(fact_rows) >= limit_facts:
                            break
            except sqlite3.OperationalError:
                fact_rows = []

            # Query Episodes FTS via JOIN (with Status Aging Weighting: active > cooling > historic/resolved)
            try:
                cursor.execute("""
                    SELECT e.id, e.topic, e.title, e.period, e.status, e.narrative, e.entities, e.stance 
                    FROM episodes e
                    JOIN episodes_fts f ON e.id = f.id
                    WHERE episodes_fts MATCH ?
                    ORDER BY 
                        CASE e.status 
                            WHEN 'active' THEN 1 
                            WHEN 'cooling' THEN 2 
                            ELSE 3 
                        END ASC,
                        f.rank ASC
                    LIMIT ?;
                """, (fts_query, limit_episodes))
                for r in cursor.fetchall():
                    episode_rows.append(r)
                    seen_episode_ids.add(r[0])
            except sqlite3.OperationalError:
                episode_rows = []

            # Query Learnings FTS via JOIN
            try:
                cursor.execute("""
                    SELECT l.id, l.category, l.insight, l.context 
                    FROM learnings l
                    JOIN learnings_fts f ON l.id = f.id
                    WHERE learnings_fts MATCH ?
                    ORDER BY f.rank
                    LIMIT ?;
                """, (fts_query, limit_learnings))
                for r in cursor.fetchall():
                    learning_rows.append(r)
                    seen_learning_ids.add(r[0])
            except sqlite3.OperationalError:
                learning_rows = []

            # Fuzzy / Typo Fallback if no matching results found
            if not fact_rows and not episode_rows and any(len(w) >= 4 for w in words):
                vocab = get_all_vocabulary(cursor)
                corrected_words = []
                for w in words:
                    if len(w) >= 4 and w not in vocab:
                        cutoff = 0.75 if len(w) >= 5 else 0.80
                        closest = difflib.get_close_matches(w, vocab, n=1, cutoff=cutoff)
                        if closest:
                            corrected_words.append(closest[0])
                    elif w in vocab:
                        corrected_words.append(w)

                if corrected_words:
                    fuzzy_fts = " OR ".join([f'"{cw}"*' if len(cw) >= 4 else f'"{cw}"' for cw in corrected_words])
                    try:
                        cursor.execute("""
                            SELECT m.id, m.category, m.fact 
                            FROM memories m
                            JOIN memories_fts f ON m.id = f.id
                            WHERE memories_fts MATCH ?
                            ORDER BY f.rank
                            LIMIT ?;
                        """, (fuzzy_fts, limit_facts + len(seen_fact_ids)))
                        for r in cursor.fetchall():
                            if r[0] not in seen_fact_ids and r[1] not in ('preference', 'rule', 'preferences'):
                                fact_rows.append(r)
                                seen_fact_ids.add(r[0])
                                query_matched_fact_ids.add(r[0])
                                if len(fact_rows) >= limit_facts:
                                    break
                    except sqlite3.OperationalError:
                        pass

                    try:
                        cursor.execute("""
                            SELECT e.id, e.topic, e.title, e.period, e.status, e.narrative, e.entities, e.stance 
                            FROM episodes e
                            JOIN episodes_fts f ON e.id = f.id
                            WHERE episodes_fts MATCH ?
                            ORDER BY 
                                CASE e.status 
                                    WHEN 'active' THEN 1 
                                    WHEN 'cooling' THEN 2 
                                    ELSE 3 
                                END ASC,
                                f.rank ASC
                            LIMIT ?;
                        """, (fuzzy_fts, limit_episodes))
                        for r in cursor.fetchall():
                            if r[0] not in seen_episode_ids:
                                episode_rows.append(r)
                                seen_episode_ids.add(r[0])
                    except sqlite3.OperationalError:
                        pass

            # 3. Entity Graph Expansion (1-hop Linked Entities based only on search matches, not static preferences)
            matched_ids = list(query_matched_fact_ids | seen_episode_ids | seen_learning_ids)
            linked_context = []
            if matched_ids:
                placeholders = ",".join("?" * len(matched_ids))
                cursor.execute(f"""
                    SELECT source_id, target_id, relation FROM entity_links
                    WHERE source_id IN ({placeholders}) OR target_id IN ({placeholders})
                    LIMIT 5
                """, matched_ids + matched_ids)
                links = cursor.fetchall()
                for src, tgt, rel in links:
                    linked_target = tgt if src in matched_ids else src
                    if linked_target not in seen_fact_ids | seen_episode_ids | seen_learning_ids:
                        cursor.execute("SELECT id, category, fact FROM memories WHERE id = ?", (linked_target,))
                        mf = cursor.fetchone()
                        if mf:
                            linked_context.append(f"Linked Fact via '{rel}': ({mf[1]}) {mf[2]}")
                            seen_fact_ids.add(mf[0])
                        else:
                            cursor.execute("SELECT id, title, status, narrative FROM episodes WHERE id = ?", (linked_target,))
                            me = cursor.fetchone()
                            if me:
                                linked_context.append(f"Linked Episode via '{rel}': [{me[1]} | {me[2]}] {me[3]}")
                                seen_episode_ids.add(me[0])
                            else:
                                ml = cursor.execute("SELECT id, category, insight, context FROM learnings WHERE id = ?", (linked_target,)).fetchone()
                                if ml:
                                    linked_context.append(f"Linked Learning via '{rel}': ({ml[1]}) {ml[2]} [Context: {ml[3] or ''}]")
                                    seen_learning_ids.add(ml[0])

        # One Jev call drops candidates that do not serve the query (fail-open).
        linked_list = list(locals().get('linked_context', []))
        groups = [pref_rows + fact_rows, episode_rows, learning_rows, linked_list]
        gate_texts = ([r[2] for r in groups[0]]
                      + [f"{r[2]} {r[5]} {r[7]}" for r in groups[1]]
                      + [f"{r[2]} {r[3]}" for r in groups[2]]
                      + linked_list)
        mask = gate_relevant(query, gate_texts)
        pos = 0
        for i, rows in enumerate(groups):
            span = len(rows)
            groups[i] = [row for row, keep in zip(rows, mask[pos:pos + span]) if keep]
            pos += span
        pref_rows, fact_rows = [], groups[0]
        episode_rows, learning_rows, linked_context = groups[1], groups[2], groups[3]

        # Bound the serialized context, including always-loaded preferences.
        result = {'facts': [], 'episodes': [], 'learnings': [], 'linked_context': []}
        for key, rows in (('facts', pref_rows + fact_rows), ('episodes', episode_rows),
                          ('learnings', learning_rows), ('linked_context', locals().get('linked_context', []))):
            for row in rows:
                result[key].append(row)
                if len(json.dumps(result, ensure_ascii=False).encode('utf-8')) > max_context_bytes:
                    result[key].pop()
        total_facts, episode_rows, learning_rows, linked_context = (result[key] for key in ('facts','episodes','learnings','linked_context'))
        if quiet:
            return result

        if total_facts or episode_rows or learning_rows or (words and 'linked_context' in locals() and linked_context):
            if total_facts:
                logger.info("[🧠 Memory Context - Facts]")
                for _, cat, fact in total_facts:
                    prefix = f"({cat}) " if cat else ""
                    logger.info(f"• {prefix}{fact}")

            if episode_rows:
                logger.info("\n[📖 Narrative Context - Episodic Memory]")
                for eid, topic, title, period, status, narrative, entities, stance in episode_rows:
                    period_str = f" | {period}" if period else ""
                    status_str = f" | {status}" if status else ""
                    logger.info(f"• [{title}{period_str}{status_str}]")
                    logger.info(f"  Kontext: {narrative}")
                    if stance:
                        logger.info(f"  Haltung/Stance: {stance}")
                    if entities:
                        logger.info(f"  Beteiligte/Entitäten: {entities}")

            if learning_rows:
                logger.info("\n[💡 Learnings & Heuristics]")
                for lid, cat, insight, context in learning_rows:
                    prefix = f"({cat}) " if cat else ""
                    ctx_str = f" [Kontext: {context}]" if context else ""
                    logger.info(f"• {prefix}{insight}{ctx_str}")

            if 'linked_context' in locals() and linked_context:
                logger.info("\n[🔗 Linked Entity Relations]")
                for lc in linked_context:
                    logger.info(f"• {lc}")



def upsert_fact(fact_id: str, category: str, fact: str, keywords: str = "", connection=None):
    """Insert or update an atomic fact in the memories table and vector index."""
    fact_id = require_text(fact_id, "id")
    fact = require_text(fact, "fact")
    category = validate_category(category, CANONICAL_FACT_CATEGORIES)
    with _writer(connection) as conn:
        _assert_entity_identity(conn, "memories", fact_id)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO memories (id, category, fact, keywords, updated_at)
            VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(id) DO UPDATE SET
                category = excluded.category,
                fact = excluded.fact,
                keywords = excluded.keywords,
                updated_at = CURRENT_TIMESTAMP;
        """, (fact_id, category, fact, keywords))


def upsert_episode(episode_id: str, topic: str, title: str, narrative: str, period: str = "", status: str = "active", entities: str = "", stance: str = "", keywords: str = "", connection=None):
    """Insert or update a narrative chronicle/episode and vector index."""
    episode_id = require_text(episode_id, 'id')
    title = require_text(title, 'title')
    narrative = require_text(narrative, 'narrative')
    topic = validate_category(topic, CANONICAL_EPISODE_TOPICS)
    status = require_text(status, 'status').lower()
    if status not in CANONICAL_EPISODE_STATUSES:
        raise ValueError(f'Unknown episode status: {status}')
    with _writer(connection) as conn:
        _assert_entity_identity(conn, "episodes", episode_id)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO episodes (id, topic, title, period, status, narrative, entities, stance, keywords, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(id) DO UPDATE SET
                topic = excluded.topic,
                title = excluded.title,
                period = excluded.period,
                status = excluded.status,
                narrative = excluded.narrative,
                entities = excluded.entities,
                stance = excluded.stance,
                keywords = excluded.keywords,
                updated_at = CURRENT_TIMESTAMP;
        """, (episode_id, topic, title, period, status, narrative, entities, stance, keywords))


def upsert_learning(learning_id: str, category: str, insight: str, context: str = "", keywords: str = "", connection=None):
    """Insert or update an experiential learning/heuristic and vector index."""
    learning_id = require_text(learning_id, "id")
    insight = require_text(insight, "insight")
    category = validate_category(category, CANONICAL_LEARNING_CATEGORIES)
    with _writer(connection) as conn:
        _assert_entity_identity(conn, "learnings", learning_id)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO learnings (id, category, insight, context, keywords, updated_at)
            VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(id) DO UPDATE SET
                category = excluded.category,
                insight = excluded.insight,
                context = excluded.context,
                keywords = excluded.keywords,
                updated_at = CURRENT_TIMESTAMP;
        """, (learning_id, category, insight, context, keywords))

def list_all():
    """Print a formatted overview of all stored facts, episodes, learnings, and entity relations."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id, category, fact FROM memories ORDER BY category, id")
        facts = cursor.fetchall()
        cursor.execute("SELECT id, topic, title, period, status, narrative, stance FROM episodes ORDER BY topic, id")
        episodes = cursor.fetchall()
        cursor.execute("SELECT id, category, insight, context FROM learnings ORDER BY category, id")
        learnings = cursor.fetchall()
        cursor.execute("SELECT source_id, target_id, relation FROM entity_links ORDER BY source_id, target_id")
        links = cursor.fetchall()

        logger.info("=" * 80)
        logger.info(f"SEMANTIC FACTS ({len(facts)})")
        logger.info("=" * 80)
        for fid, cat, fact in facts:
            logger.info(f"{fid:<25} | {(cat or ''):<12} | {fact}")

        logger.info("\n" + "=" * 80)
        logger.info(f"NARRATIVE CHRONICLES & EPISODES ({len(episodes)})")
        logger.info("=" * 80)
        for eid, topic, title, period, status, narrative, stance in episodes:
            p_str = f" ({period})" if period else ""
            s_str = f" [{status}]" if status else ""
            logger.info(f"\n▶ [{eid}] {title}{p_str}{s_str} (Topic: {topic})")
            logger.info(f"  Narrative: {narrative}")
            if stance:
                logger.info(f"  Stance:    {stance}")

        logger.info("\n" + "=" * 80)
        logger.info(f"EXPERIENTIAL LEARNINGS & HEURISTICS ({len(learnings)})")
        logger.info("=" * 80)
        for lid, cat, insight, context in learnings:
            ctx = f" (Context: {context})" if context else ""
            logger.info(f"{lid:<25} | {(cat or ''):<12} | {insight}{ctx}")

        logger.info("\n" + "=" * 80)
        logger.info(f"ENTITY GRAPH LINKS & RELATIONS ({len(links)})")
        logger.info("=" * 80)
        for src, tgt, rel in links:
            logger.info(f"{src:<30} --[{rel}]--> {tgt}")

_HARD_DETAIL_RE = re.compile(
    r'(?:https?://[^\s,;\)\]]+'
    r'|\b\d{1,3}(?:\.\d{1,3}){3}(?::\d{1,5})?\b'
    r'|\b\d{2}\.\d{2}\.\d{2,4}\b'
    r'|\b\d{4}-\d{2}-\d{2}\b'
    r'|\b(?:CHF|EUR|USD|ISK|MAD)\s*[\d\'\.,]+\b'
    r'|\b[\d\'\.,]+\s*(?:CHF|EUR|USD|ISK|MAD|€)\b'
    r'|\+?\d[\d\s\-]{6,}\d'
    r'|\b[A-Z]{2,}[0-9][A-Z0-9_\-]{1,}\b'
    r'|(?<![A-Za-z0-9_])/[A-Za-z0-9_\-\./]{3,}'
    r'|\b[A-Za-z]:\\[^\s,;\)\]]+'
    r'|\b\d+(?:[.,]\d+)?\s*(?:GB|TB|MB|GiB|MiB|Gbit/s|Mbit/s|kW|kWh|Wh|Hz|MHz|GHz|mm|cm|km|kg|mg|ml|%|°C)\b)',
    re.IGNORECASE,
)


def _extract_hard_details(text: str) -> set[str]:
    """Extract structured factual tokens (IPs, dates, amounts, paths, URLs, IDs, units)."""
    if not text:
        return set()
    return {re.sub(r'\s+', ' ', m.group(0).strip().lower()) for m in _HARD_DETAIL_RE.finditer(text)}


def _token_overlap(old_text: str, new_text: str) -> float:
    """Fraction of meaningful prior words retained in new_text."""
    old_words = {w for w in re.findall(r'[\w]{4,}', (old_text or '').lower()) if not w.isdigit()}
    if not old_words:
        return 1.0
    new_words = set(re.findall(r'[\w]{4,}', (new_text or '').lower()))
    return len(old_words & new_words) / len(old_words)


def _check_lossless_merge(source_texts: list[str], merged_text: str) -> tuple[bool, str]:
    """Reject consolidation merges that drop hard factual details or over-compress."""
    combined_before = [t for t in source_texts if t]
    if not combined_before:
        return True, ""
    total_before = sum(len(t) for t in combined_before)
    details_before = set()
    for t in combined_before:
        details_before |= _extract_hard_details(t)
    details_after = _extract_hard_details(merged_text)
    lost_details = sorted(details_before - details_after)

    if len(lost_details) >= 2:
        return False, f"drops {len(lost_details)} hard details ({', '.join(lost_details[:5])})"
    if total_before >= 250 and len(merged_text) < total_before * 0.55 and len(lost_details) >= 1:
        return False, f"compressed {total_before}c->{len(merged_text)}c while losing hard detail ({lost_details[0]})"
    if total_before >= 300 and len(merged_text) < total_before * 0.40:
        return False, f"excessive compression {total_before}c->{len(merged_text)}c (<40% retained)"
    return True, ""


def _guard_non_destructive_update(old_text: str, new_text: str, kind: str = "fact") -> str:
    """Prevent blind overwrites when sync_turn updates an existing entry without carrying prior details."""
    if not old_text or not new_text:
        return new_text
    if old_text.strip() == new_text.strip():
        return new_text
    old_details = _extract_hard_details(old_text)
    new_details = _extract_hard_details(new_text)
    lost_details = sorted(old_details - new_details)
    overlap = _token_overlap(old_text, new_text)

    severe_shrink = len(old_text) >= 180 and len(new_text) < len(old_text) * 0.60 and overlap < 0.50
    detail_wipe = len(lost_details) >= 2 and overlap < 0.55

    if not (severe_shrink or detail_wipe):
        return new_text

    if new_text.strip() in old_text:
        return old_text
    sep = "\n\n[Update]: " if kind == "episode" else " | Update: "
    combined = f"{old_text.rstrip()}{sep}{new_text.strip()}"
    max_len = 3000 if kind == "episode" else 2200
    if len(combined) > max_len:
        if len(old_text) < max_len - 200:
            available = max(200, max_len - len(old_text) - len(sep))
            combined = f"{old_text.rstrip()}{sep}{new_text.strip()[:available]}"
        else:
            tail_new = new_text.strip()[:800]
            keep_old = max(200, max_len - len(sep) - len(tail_new) - 3)
            combined = f"{old_text[:keep_old].rstrip()}...{sep}{tail_new}"
    logger.warning(
        "[ANTI-WIPE] Preserved prior %s content on destructive update (old=%dc, new=%dc, lost_details=%d, overlap=%.2f)",
        kind, len(old_text), len(new_text), len(lost_details), overlap,
    )
    return combined


def _fetch_relevant_existing_context(query: str, limit_facts: int = 12, limit_episodes: int = 6,
                                     limit_learnings: int = 4, max_chars: int = 10000) -> dict:
    """Read-before-write helper: fetch full current text of relevant existing items via local FTS5."""
    result = {"facts": [], "episodes": [], "learnings": []}
    if not query or not query.strip():
        return result
    with db_session() as conn:
        cursor = conn.cursor()
        vocab = get_all_vocabulary(cursor)
        words = extract_multilingual_tokens(query[:12000], vocab)[:32]
        if not words:
            return result
        fts_terms = [f'"{w}"*' if len(w) >= 4 else f'"{w}"' for w in words]
        fts_query = " OR ".join(fts_terms)

        used_chars = 0

        def _append_bounded(bucket: str, entry: dict) -> bool:
            nonlocal used_chars
            size = len(json.dumps(entry, ensure_ascii=False))
            if used_chars + size > max_chars:
                return False
            result[bucket].append(entry)
            used_chars += size
            return True

        try:
            rows = cursor.execute("""
                SELECT m.id, m.category, m.fact, m.keywords
                FROM memories m
                JOIN memories_fts f ON m.id = f.id
                WHERE memories_fts MATCH ?
                ORDER BY f.rank
                LIMIT ?
            """, (fts_query, limit_facts)).fetchall()
            for mid, cat, fact, kw in rows:
                if not _append_bounded("facts", {"id": mid, "category": cat, "fact": fact, "keywords": kw or ""}):
                    break
        except sqlite3.OperationalError:
            pass

        try:
            rows = cursor.execute("""
                SELECT e.id, e.topic, e.title, e.status, e.narrative, e.stance
                FROM episodes e
                JOIN episodes_fts f ON e.id = f.id
                WHERE episodes_fts MATCH ?
                ORDER BY f.rank
                LIMIT ?
            """, (fts_query, limit_episodes)).fetchall()
            for eid, topic, title, status, nar, stance in rows:
                if not _append_bounded("episodes", {
                    "id": eid, "topic": topic, "title": title, "status": status,
                    "narrative": nar, "stance": stance or ""
                }):
                    break
        except sqlite3.OperationalError:
            pass

        try:
            rows = cursor.execute("""
                SELECT l.id, l.category, l.insight, l.context
                FROM learnings l
                JOIN learnings_fts f ON l.id = f.id
                WHERE learnings_fts MATCH ?
                ORDER BY f.rank
                LIMIT ?
            """, (fts_query, limit_learnings)).fetchall()
            for lid, cat, insight, ctx in rows:
                if not _append_bounded("learnings", {
                    "id": lid, "category": cat, "insight": insight, "context": ctx or ""
                }):
                    break
        except sqlite3.OperationalError:
            pass

    return result


def _is_protected_key(key_id: str, existing: dict = None) -> bool:
    """Protect persisted categories, category tokens in an ID, and canonical *.profile master records."""
    lowered = key_id.lower()
    if lowered.endswith(".profile"):
        return True
    if any(part in PROTECTED_CATEGORIES for part in re.split(r"[._-]", lowered)):
        return True
    if existing is not None:
        return (existing.get("category") or existing.get("topic") or "").lower() in PROTECTED_CATEGORIES
    with db_session() as conn:
        for table, column in (("memories", "category"), ("learnings", "category"), ("episodes", "topic")):
            row = conn.execute(f"SELECT {column} FROM {table} WHERE id = ?", (key_id,)).fetchone()
            if row and (row[0] or "").lower() in PROTECTED_CATEGORIES:
                return True
    return False

def _get_existing_value(key_id: str, table: str, connection=None) -> dict | None:
    """Retrieve existing entry from a table by ID for diff comparison."""
    with nullcontext(connection) if connection is not None else db_session() as conn:
        cursor = conn.cursor()
        if table == "memories":
            cursor.execute("SELECT id, category, fact, keywords FROM memories WHERE id = ?", (key_id,))
            row = cursor.fetchone()
            return {"id": row[0], "category": row[1], "fact": row[2], "keywords": row[3]} if row else None
        elif table == "episodes":
            cursor.execute("SELECT id, topic, title, period, status, narrative, entities, stance, keywords FROM episodes WHERE id = ?", (key_id,))
            row = cursor.fetchone()
            return {"id": row[0], "topic": row[1], "title": row[2], "period": row[3], "status": row[4], "narrative": row[5], "entities": row[6], "stance": row[7], "keywords": row[8]} if row else None
        elif table == "learnings":
            cursor.execute("SELECT id, category, insight, context, keywords FROM learnings WHERE id = ?", (key_id,))
            row = cursor.fetchone()
            return {"id": row[0], "category": row[1], "insight": row[2], "context": row[3], "keywords": row[4]} if row else None
    return None

def _format_diff(old: dict | None, new: dict, label: str) -> str:
    """Format a human-readable diff between old and new values."""
    if old is None:
        return f"  [NEW] {label}: {new.get('id', '?')}"
    
    changes = []
    for key in new:
        old_val = old.get(key, "")
        new_val = new.get(key, "")
        if str(old_val) != str(new_val):
            changes.append(f"    {key}: \"{old_val}\" → \"{new_val}\"")
    
    if changes:
        protected_marker = " 🔒 PROTECTED" if _is_protected_key(new.get("id", ""), old) else ""
        return f"  [UPDATE{protected_marker}] {label}: {new.get('id', '?')}\n" + "\n".join(changes)
    return ""

def sync_turn(user_prompt: str, assistant_response: str, dry_run: bool = False, batch_id: str = None) -> dict:
    """Extract persistent information from a conversation turn and sync to memory.
    
    Args:
        user_prompt: The user's message text.
        assistant_response: The assistant's response text.
        dry_run: If True, only show what would change without writing to DB.

    Returns:
        dict: Summary of applied changes with keys 'facts', 'episodes', 'learnings', 'entity_links'.
    """
    import fcntl
    import tempfile

    lock_path = sync_lock_path(schema.DB_PATH)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock_fd = open(lock_path, "w")
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        # Preserve the turn for retry rather than reporting an empty extraction.
        sys.stderr.write("agy_memory: sync-turn already running; retry required.\n")
        lock_fd.close()
        raise SyncBusyError("sync-turn already running")

    try:
        return _sync_turn_inner(user_prompt, assistant_response, dry_run, batch_id=batch_id)
    except (SyncBusyError, SyncExtractionError):
        raise
    except sqlite3.OperationalError as error:
        if getattr(error, "sqlite_errorcode", 0) & 255 in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise SyncBusyError(str(error)) from error
        raise SyncExtractionError(str(error)) from error
    except Exception as error:
        raise SyncExtractionError(str(error)) from error
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()


def _infer_json(prompt, timeout, model=None):
    """A bounded subprocess with no tools; never launch an unrestricted agent."""
    selected_model = model or get_cached_model()
    try:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).with_name('memory_inference.py')), '--model', selected_model],
            input=prompt, capture_output=True, text=True, timeout=timeout,
            env=dict(os.environ, AGY_INTERNAL_INVOCATION='1', AGY_SAGE_DISABLED='1'))
    except subprocess.TimeoutExpired as error:
        raise SyncExtractionError('Inference timed out; retry required') from error
    except OSError as error:
        raise SyncExtractionError('Cannot launch inference process') from error
    if result.returncode != 0 or not result.stdout.strip():
        raise SyncExtractionError('Inference failed; check AGY_MEMORY_INFERENCE_URL or Antigravity CLI configuration')
    return result.stdout.strip()


def _validate_extraction(data):
    """Reject malformed items before any database write or queue acknowledgement."""
    required = {"facts": ("id", "fact"), "episodes": ("id", "narrative"),
                "learnings": ("id", "insight"), "entity_links": ("source", "target", "relation")}
    if not isinstance(data, dict) or not any(key in data for key in required):
        raise SyncExtractionError("Extraction must contain recognized entity lists")
    for key, fields in required.items():
        items = data.get(key, [])
        if not isinstance(items, list):
            raise SyncExtractionError(f"{key} must be a list")
        for item in items:
            if not isinstance(item, dict) or any(not isinstance(item.get(f), str) or not item[f].strip() for f in fields):
                raise SyncExtractionError(f"Invalid {key} item")
            if any(not isinstance(value, str) for value in item.values()):
                raise SyncExtractionError(f"Non-text field in {key}")
            for field in ("id", "source", "target"):
                if field in item:
                    item[field] = item[field].strip()


def _sync_turn_inner(user_prompt: str, assistant_response: str, dry_run: bool = False, batch_id: str = None) -> dict:
    """Inner implementation of sync_turn, called only when lock is held."""
    empty_res = {"facts": [], "episodes": [], "learnings": [], "entity_links": []}
    with db_session() as conn:
        if batch_id and not dry_run:
            receipt = conn.execute('SELECT result_json FROM batch_receipts WHERE batch_id=?', (batch_id,)).fetchone()
            if receipt:
                return json.loads(receipt[0])
        revisions = {(kind, key): rev for kind, key, rev in conn.execute('SELECT * FROM entity_revisions')}
        db_gen = schema.get_db_generation(conn)
    if is_trivial_prompt(user_prompt):
        if batch_id and not dry_run:
            with db_session() as conn, conn:
                conn.execute('INSERT OR IGNORE INTO batch_receipts(batch_id,result_json) VALUES (?,?)', (batch_id, json.dumps(empty_res)))
        return empty_res

    relevant_existing = _fetch_relevant_existing_context(f"{user_prompt}\n{assistant_response}")
    inv_for_prompt = {
        "facts": [e["id"] for e in relevant_existing.get("facts", [])],
        "episodes": [
            {"id": e["id"], "title": e.get("title", ""), "topic": e.get("topic", ""), "status": e.get("status", "")}
            for e in relevant_existing.get("episodes", [])
        ],
        "learnings": [e["id"] for e in relevant_existing.get("learnings", [])],
    }
    inv_context = (
        json.dumps(inv_for_prompt, ensure_ascii=False)
        if any(inv_for_prompt.values())
        else "(No matching existing entries found for this turn — create specific new IDs if persisting.)"
    )
    existing_content_block = ""
    if any(relevant_existing.values()):
        existing_content_block = (
            "\n## Existing Relevant Entries (Current Content — MUST PRESERVE valid details when updating!):\n"
            + json.dumps(relevant_existing, ensure_ascii=False)
            + "\n"
        )

    prompt = f"""You are the Multi-Layer Cognitive Memory Engine for the user.
Analyze the conversation turn below and extract ONLY genuinely persistent, reusable information.

## Layer Definitions

1. ATOMIC FACTS ("facts"): Hard facts, IPs, specs, master data, device IDs, account names, medications, config parameters, enduring dates/deadlines, contact details.
   ALLOWED CATEGORIES: {', '.join(sorted(CANONICAL_FACT_CATEGORIES))}
   🚫 DO NOT store: Ephemeral calendar appointments, day schedules, one-off meetings, or tasks that belong in Google Calendar / Tasks. Only store enduring master dates (e.g. birthdays, anniversaries) or official contract/legal deadlines.

2. NARRATIVE CHRONICLES & EPISODES ("episodes"): Background histories, disputes, social/relationship dynamics, sentiment/stances, multi-event story arcs.
   - Status: "active" (ongoing), "cooling" (cooling down), "historic" (concluded past), "resolved" (fixed/completed).
   ALLOWED TOPICS: family, health, travel, finance, home, dev, infra, insurance, music, work, realestate, trading, general

3. EXPERIENTIAL LEARNINGS ("learnings"):
   DEFAULT TO EMPTY: "learnings": []
   Extract a learning ONLY when at least one of these 3 specific trigger conditions is met:
   a) USER CORRECTION & DIRECTIVE: The user corrects an assumption, behavior, or approach ("Nein, nicht so...", "Mach das künftig über...", "Wir handhaben das immer so...").
   b) EXPLICIT RULE / HEURISTIC: The user explicitly declares an enduring rule, heuristic, or guideline (e.g. "/learn", "Merk dir:", "Regel:", "Faustregel:").
   c) ENDURING PERSONAL PREFERENCE: The user communicates a stable personal, behavioral, or communication preference (e.g. formatting styles, preferred communication channels).
   ALLOWED CATEGORIES: {', '.join(sorted(CANONICAL_LEARNING_CATEGORIES))}

   🚫 NEVER store as learnings:
   - Technical dead-ends, architecture patterns, hardware protocol barriers, framework quirks, or OS/system workarounds (even if reusable) — these belong in git commits, code comments, or project docs/skills.
   - Any rules, guidelines, deductions, or best practices proposed or formulated by the ASSISTANT. Learnings MUST strictly originate directly from the USER.
   - Routine coding, debugging, refactoring, or implementation steps (even if a clever trick was found).
   - One-time bug fixes or simple troubleshooting sessions ("Fixed SQLite UTC conversion in dashboard.py").
   - Ordinary library quirks, CLI flags, syntax fixes, or tool configuration steps.
   - Assistant reflections, technical summaries, or self-congratulatory lessons.
   - Specific pricing, cancellation terms, fees, or reservation conditions for a single venue/restaurant/shop.
   - Version-specific migration notes.
   Routine technical takeaways belong in git commit messages, code comments, or documentation — NEVER in learnings.
   If none of the 3 trigger conditions (a-c) apply or if the insight was formulated by the assistant, ALWAYS return "learnings": [].

4. ENTITY LINKS ("entity_links"): Structural relationships between existing entities.
   You MUST use ONLY these canonical relation types:
   {', '.join(sorted(CANONICAL_RELATIONS))}
   Do not invent relation types. Omit ambiguous relations.
   🚫 Avoid overusing 'related_to'. Use specific semantic relations ('runs_on', 'part_of', 'monitors', 'uses', etc.). Do not link unrelated entities just because they appeared in the same conversation.

## Existing Database Keys & Topics:
{inv_context}
{existing_content_block}
## Rules:
- If updating an existing item, reuse its EXACT existing ID from the inventory.
- LOSSLESS UPDATES (CRITICAL): When updating an existing fact or episode, you MUST integrate the new information WITH the existing content above and PRESERVE all still-valid hard details (birthdates, dates, IPs, ports, paths, URLs, contract/order/booking IDs, amounts, specs, names). NEVER replace an existing entry with only a partial snippet from the current turn.
- DISTINCT PROJECTS / INCIDENTS: For a new unrelated project, song, or incident under a broad topic, ALWAYS create a NEW specific ID instead of overwriting an existing episode about a different project.
- Keep facts atomic and dense, without dropping hard identifiers or numbers.
- Keep episodes rich with context, chronology, and stance (3-6 sentences).
- Include multilingual keywords (German/English synonyms, related query terms).
- CRITICAL: Prefer EMPTY arrays over low-value entries. When in doubt, do NOT store it.
- A learning must pass this test: "Did the USER explicitly state this as an enduring correction, rule, or personal preference?" If the insight was derived by the assistant or concerns technical architecture/workarounds/dead-ends, return empty array [].
- Entity links must use ONLY the canonical relation types listed above.

User: {user_prompt}
Assistant: {assistant_response}

Output ONLY a single valid JSON object (or {{"facts":[], "episodes":[], "learnings":[], "entity_links":[]}} if nothing worth persisting):
{{
  "facts": [
    {{
      "id": "...",
      "category": "...",
      "fact": "...",
      "keywords": "..."
    }}
  ],
  "episodes": [
    {{
      "id": "...",
      "topic": "...",
      "title": "...",
      "period": "...",
      "status": "active|cooling|historic|resolved",
      "narrative": "...",
      "entities": "...",
      "stance": "...",
      "keywords": "..."
    }}
  ],
  "learnings": [
    {{
      "id": "...",
      "category": "...",
      "insight": "...",
      "context": "...",
      "keywords": "..."
    }}
  ],
  "entity_links": [
    {{
      "source": "...",
      "target": "...",
      "relation": "..."
    }}
  ]
}}
"""

    out = _infer_json(prompt, timeout=90)

    applied_changes = {
        "facts": [],
        "episodes": [],
        "learnings": [],
        "entity_links": []
    }

    json_match = re.fullmatch(r'\{.*\}', out.strip(), re.DOTALL)
    if not json_match:
        raise SyncExtractionError("Model output contains no JSON object")
    if json_match:
        try:
            data = json.loads(json_match.group(0))
            _validate_extraction(data)
            with db_session() as transaction, transaction:
                if not dry_run:
                    transaction.execute("BEGIN IMMEDIATE")
                    if schema.get_db_generation(transaction) != db_gen:
                        raise SyncExtractionError("Database generation changed during inference; aborting stale commit")
                    if batch_id:
                        receipt = transaction.execute('SELECT result_json FROM batch_receipts WHERE batch_id=?', (batch_id,)).fetchone()
                        if receipt:
                            return json.loads(receipt[0])
                    for layer, table in (('facts','memories'), ('episodes','episodes'), ('learnings','learnings')):
                        for item in data.get(layer, []):
                            row = transaction.execute('SELECT revision FROM entity_revisions WHERE entity_type=? AND entity_id=?', (table,item['id'])).fetchone()
                            if (row[0] if row else None) != revisions.get((table,item['id'])):
                                raise SyncExtractionError(f"Concurrent edit conflict: {table}/{item['id']}")
                diff_lines = []
                skipped_protected = []

                # --- Facts ---
                for f in data.get("facts", []):
                    if isinstance(f, dict) and "id" in f and "fact" in f:
                        existing = _get_existing_value(f["id"], "memories", connection=transaction)
                        f = dict(existing or {}, **f)
                        if existing and not _is_protected_key(f["id"], existing):
                            f["fact"] = _guard_non_destructive_update(existing["fact"], f["fact"], kind="fact")
                        diff = _format_diff(existing, f, "Fact")
                        if diff:
                            diff_lines.append(diff)
                        
                        if dry_run:
                            continue
                        
                        # Protected category guard: skip updates to existing protected entries
                        if existing and _is_protected_key(f["id"], existing):
                            skipped_protected.append(f["id"])
                            sys.stderr.write(f"[PROTECTED] Skipping update to protected fact '{f['id']}' — use manual 'add' to update.\n")
                            continue
                        
                        norm_cat = validate_category(f.get("category", "general"), CANONICAL_FACT_CATEGORIES)
                        upsert_fact(f["id"], norm_cat, f["fact"], f.get("keywords", ""), connection=transaction)
                        applied_changes["facts"].append({
                            "id": f["id"],
                            "category": norm_cat,
                            "fact": f["fact"],
                            "is_update": existing is not None
                        })

                # --- Episodes ---
                for ep in data.get("episodes", []):
                    if isinstance(ep, dict) and "id" in ep and "narrative" in ep:
                        existing = _get_existing_value(ep["id"], "episodes", connection=transaction)
                        ep = dict(existing or {}, **ep)
                        if existing and not _is_protected_key(ep["id"], existing):
                            ep["narrative"] = _guard_non_destructive_update(existing["narrative"], ep["narrative"], kind="episode")
                        diff = _format_diff(existing, ep, "Episode")
                        if diff:
                            diff_lines.append(diff)
                        
                        if dry_run:
                            continue
                        
                        if existing and _is_protected_key(ep["id"], existing):
                            skipped_protected.append(ep["id"])
                            sys.stderr.write(f"[PROTECTED] Skipping update to protected episode '{ep['id']}' — use manual 'add-episode' to update.\n")
                            continue
                        
                        norm_topic = validate_category(ep.get("topic", "general"), CANONICAL_EPISODE_TOPICS)
                        upsert_episode(
                            ep["id"],
                            norm_topic,
                            ep.get("title", ep["id"]),
                            ep["narrative"],
                            period=ep.get("period", ""),
                            status=ep.get("status", "active"),
                            entities=ep.get("entities", ""),
                            stance=ep.get("stance", ""),
                            keywords=ep.get("keywords", ""), connection=transaction
                        )
                        applied_changes["episodes"].append({
                            "id": ep["id"],
                            "topic": norm_topic,
                            "title": ep.get("title", ep["id"]),
                            "status": ep.get("status", "active"),
                            "is_update": existing is not None
                        })

                # --- Learnings ---
                for lr in data.get("learnings", []):
                    if isinstance(lr, dict) and "id" in lr and "insight" in lr:
                        existing = _get_existing_value(lr["id"], "learnings", connection=transaction)
                        lr = dict(existing or {}, **lr)
                        diff = _format_diff(existing, lr, "Learning")
                        if diff:
                            diff_lines.append(diff)
                        
                        if dry_run:
                            continue
                        
                        if existing and _is_protected_key(lr["id"], existing):
                            skipped_protected.append(lr["id"])
                            continue
                        norm_lcat = validate_category(lr.get("category", "general"), CANONICAL_LEARNING_CATEGORIES)
                        upsert_learning(
                            lr["id"],
                            norm_lcat,
                            lr["insight"],
                            context=lr.get("context", ""),
                            keywords=lr.get("keywords", ""), connection=transaction
                        )
                        applied_changes["learnings"].append({
                            "id": lr["id"],
                            "category": norm_lcat,
                            "insight": lr["insight"],
                            "is_update": existing is not None
                        })

                # --- Entity Links ---
                for el in data.get("entity_links", []):
                    if isinstance(el, dict) and "source" in el and "target" in el and "relation" in el:
                        source, target, relation = map_relation(el['source'], el['target'], el['relation'])
                        el = dict(el, source=source, target=target)
                        if dry_run:
                            diff_lines.append(f"  [NEW] Entity Link: {el['source']} --[{relation}]--> {el['target']}")
                            continue
                        valid_endpoints = True
                        for endpoint in (el["source"], el["target"]):
                            if not any(transaction.execute(f"SELECT 1 FROM {table} WHERE id = ?", (endpoint,)).fetchone()
                                       for table in ("memories", "episodes", "learnings")):
                                if STRICT_GRAPH:
                                    raise SyncExtractionError(f"Unknown graph endpoint: {endpoint}")
                                logger.warning(f"Skipping entity link with unknown graph endpoint: {endpoint}")
                                valid_endpoints = False
                                break
                        if not valid_endpoints:
                            continue
                        link_entities(el["source"], el["target"], relation, connection=transaction)
                        applied_changes["entity_links"].append({
                            "source": el["source"],
                            "target": el["target"],
                            "relation": relation
                        })

                if batch_id and not dry_run:
                    transaction.execute('INSERT INTO batch_receipts(batch_id,result_json) VALUES (?,?)', (batch_id,json.dumps(applied_changes)))

                # Print diff summary
                if dry_run and diff_lines:
                    logger.info("\n[DRY-RUN] Proposed changes:")
                    for dl in diff_lines:
                        logger.info(dl)
                    if not diff_lines:
                        logger.info("  (no changes detected)")
                elif dry_run:
                    logger.info("[DRY-RUN] No changes detected.")

                if skipped_protected:
                    logger.info(f"\n[INFO] {len(skipped_protected)} protected entry/entries skipped: {', '.join(skipped_protected)}")

        except json.JSONDecodeError as e:
            raise SyncExtractionError("Invalid extraction JSON") from e
        except sqlite3.OperationalError as e:
            if getattr(e, "sqlite_errorcode", 0) & 255 in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise SyncBusyError(f"Database contention: {e}") from e
            raise SyncExtractionError(f"Extraction transaction failed: {e}") from e
        except Exception as e:
            raise SyncExtractionError(f"Extraction transaction failed: {e}") from e

    _VOCABULARY_CACHE.clear()
    if not dry_run:
        logger.info("Memory sync committed: %s", {key: len(items) for key, items in applied_changes.items()})
    return applied_changes

def _propose_consolidations(categories_to_check: dict) -> dict:
    """Ask the extraction LLM for merge proposals over the grouped facts."""
    canonical_cats = ", ".join(sorted(CANONICAL_FACT_CATEGORIES))
    consolidations = []

    batches = []
    total_facts_count = sum(len(v) for v in categories_to_check.values())
    if total_facts_count <= 25:
        batches.append(categories_to_check)
    else:
        for cat_name, facts in sorted(categories_to_check.items()):
            if len(facts) <= 30:
                batches.append({cat_name: facts})
            else:
                chunk_size = 25
                for i in range(0, len(facts), chunk_size):
                    chunk = facts[i:i+chunk_size]
                    if len(chunk) < 2 and batches:
                        prev_cat = list(batches[-1].keys())[0]
                        if prev_cat == cat_name:
                            batches[-1][cat_name].extend(chunk)
                            continue
                    batches.append({cat_name: chunk})

    for batch_categories in batches:
        facts_json = json.dumps(batch_categories, ensure_ascii=False, indent=2)
        prompt = f"""You are the Memory Consolidation Engine for the user.
Review the following atomic facts grouped by category.
Identify any facts within each category that are duplicates, heavily overlapping, redundant, or represent the same information across different keys.

Categories and Facts:
{facts_json}

INSTRUCTIONS:
1. Only merge facts that are true duplicates or direct fragments of the EXACT same entity/configuration. When in doubt, do NOT merge.
2. STRICT LOSSLESS MERGE: You MUST preserve ALL concrete hard details from every merged fact — including dates, birthdates, IPs, ports, URLs, file paths, model/serial/order/booking/contract numbers, prices/amounts, and technical parameters. Never summarize away specifics.
3. Choose an accurate canonical primary ID (target_id). NEVER merge an unrelated item into a narrowly named key (e.g. do not merge a second product into a single-product key).
4. List the redundant IDs that must be DELETED (merged_ids).
5. Combine the keywords/tags cleanly without duplicates.
6. Provide a short rationale explaining why these were merged.
7. If no facts need to be merged in a category, do not create a merge entry for it.
8. The category MUST be one of: {canonical_cats}
   If the existing category is not in this list, map it to the closest canonical one.

Respond ONLY with valid JSON in this exact structure:
{{
  "merges": [
    {{
      "target_id": "authoritative.key.name",
      "category": "health",
      "fact": "Authoritative lossless consolidated fact text preserving all numbers, IDs, dates, paths...",
      "keywords": "combined keyword tags",
      "merged_ids": ["redundant.key.1", "redundant.key.2"],
      "rationale": "Merged daily intake and brand information into single routine entry."
    }}
  ]
}}
"""
        out = _infer_json(prompt, timeout=120, model=CONSOLIDATION_MODEL_NAME) if CONSOLIDATION_MODEL_NAME else _infer_json(prompt, timeout=120)

        json_match = re.fullmatch(r'\{.*\}', out.strip(), re.DOTALL)
        if not json_match:
            raise SyncExtractionError("Consolidation output must be a JSON object")
        try:
            batch_data = json.loads(json_match.group(0))
            if isinstance(batch_data, dict) and isinstance(batch_data.get("merges"), list):
                consolidations.extend(batch_data["merges"])
        except ValueError as e:
            raise SyncExtractionError(f"Consolidation failed: {e}") from e

    return {"merges": consolidations}


def export_consolidation_snapshot(category: str = None, entity_type: str = "memories") -> dict:
    """Entities (facts or learnings) grouped by category plus the revision state that
    a later proposal apply is checked against."""
    if entity_type not in ("memories", "learnings"):
        raise ValueError(f"Unsupported entity_type: {entity_type}")
    with db_session() as conn:
        if entity_type == "memories":
            rows = conn.execute("SELECT id, category, fact, keywords FROM memories ORDER BY category, id").fetchall()
        else:
            rows = conn.execute("SELECT id, category, insight, context, keywords FROM learnings ORDER BY category, id").fetchall()
        revisions = dict(conn.execute("SELECT entity_id, revision FROM entity_revisions WHERE entity_type=?", (entity_type,)))
        generation = schema.get_db_generation(conn)
    categories = {}
    if entity_type == "memories":
        for fid, cat, fact, kws in rows:
            cat_name = cat or "general"
            if category and cat_name != category:
                continue
            categories.setdefault(cat_name, []).append({
                "id": fid,
                "category": cat_name,
                "fact": fact,
                "keywords": kws or ""
            })
        categories = {k: v for k, v in categories.items() if len(v) >= 2}
    else:
        for lid, cat, insight, ctx, kws in rows:
            cat_name = cat or "general"
            if category and cat_name != category:
                continue
            categories.setdefault(cat_name, []).append({
                "id": lid,
                "category": cat_name,
                "insight": insight,
                "context": ctx or "",
                "keywords": kws or ""
            })
        categories = {k: v for k, v in categories.items() if len(v) >= 1}

    exported = {item["id"] for items in categories.values() for item in items}
    return {
        "entity_type": entity_type,
        "generation": generation,
        "revisions": {fid: rev for fid, rev in revisions.items() if fid in exported},
        "categories": categories,
    }


def consolidate_memories(dry_run: bool = False, proposals: dict = None, snapshot: dict = None) -> list:
    """Analyze all stored atomic facts per category with Gemini LLM,
    detect duplicate/overlapping facts, merge them cleanly into a single authoritative record,
    delete the redundant entries, and log everything to consolidation_log.

    With proposals and the snapshot they were written against, apply externally
    authored merges instead of calling the LLM; the same staleness guards apply.
    """
    if proposals is not None and snapshot is None:
        raise SyncExtractionError("Consolidation proposals require the snapshot they were written against")
    if snapshot is None:
        snapshot = export_consolidation_snapshot()
    if not isinstance(snapshot, dict) or not all(k in snapshot for k in ("categories", "revisions", "generation")):
        raise SyncExtractionError("Consolidation snapshot must come from export_consolidation_snapshot")
    categories_to_check = snapshot["categories"]
    consolidation_revisions = snapshot["revisions"]
    consolidation_gen = snapshot["generation"]

    if not categories_to_check:
        logger.info("[CONSOLIDATE] No categories with 2+ facts to consolidate.")
        return []

    if proposals is None:
        proposals = _propose_consolidations(categories_to_check)

    consolidations = []
    data = proposals
    try:
        if not isinstance(data, dict) or not isinstance(data.get('merges'), list):
            raise SyncExtractionError('Consolidation requires a merges list')
        for merge in data['merges']:
            if not isinstance(merge,dict) or not isinstance(merge.get('merged_ids'),list) or any(not isinstance(mid,str) or not mid.strip() for mid in merge['merged_ids']):
                raise SyncExtractionError('Malformed consolidation proposal')
            for field in ('target_id','category','fact'):
                require_text(merge.get(field), field)
        for merge in data['merges']:
            target_id = require_text(merge.get("target_id"), "target_id")
            raw_cat = require_text(merge.get("category", "general"), "category")
            cat_name = _normalize_category(raw_cat, CANONICAL_FACT_CATEGORIES)
            fact_text = require_text(merge.get("fact"), "fact")
            kws = merge.get("keywords", "")
            rationale = merge.get("rationale", "")

            raw_merged = merge.get("merged_ids", [])
            merged_ids = []
            for m in raw_merged:
                mid = require_text(m, "merged_id")
                if mid != target_id and mid not in merged_ids:
                    merged_ids.append(mid)

            if not target_id or not merged_ids or not fact_text:
                continue

            category_facts = categories_to_check.get(raw_cat, categories_to_check.get(cat_name, []))
            existing_merged = [m for m in merged_ids if any(f["id"] == m for f in category_facts)]
            existing_merged = [m for m in existing_merged if m != target_id]
            if not existing_merged:
                continue

            diff_summary = f"Merged [{', '.join(existing_merged)}] into [{target_id}]"

            with db_session() as conn, conn:
                if not dry_run:
                    conn.execute("BEGIN IMMEDIATE")
                if schema.get_db_generation(conn) != consolidation_gen:
                    logger.warning('Rejected stale consolidation proposal for %s: database generation changed', target_id)
                    continue
                stale = False
                for entity_id in set(existing_merged + [target_id]):
                    row = conn.execute("SELECT revision FROM entity_revisions WHERE entity_type='memories' AND entity_id=?", (entity_id,)).fetchone()
                    if (row[0] if row else None) != consolidation_revisions.get(entity_id):
                        stale = True
                if stale:
                    logger.warning('Rejected stale consolidation proposal for %s', target_id)
                    continue
                target = conn.execute("SELECT id, category, fact, keywords FROM memories WHERE id = ?", (target_id,)).fetchone()
                allowed_ids = {f["id"] for f in category_facts}
                if target and (target_id not in allowed_ids or _is_protected_key(target_id, {"category": target[1]})):
                    continue
                # A new fact ID must not collide with another entity layer.
                if not target and any(conn.execute(f"SELECT 1 FROM {table} WHERE id = ?", (target_id,)).fetchone() for table in ("episodes", "learnings")):
                    continue
                sources = []
                for mid in existing_merged:
                    row = conn.execute("SELECT id, category, fact, keywords FROM memories WHERE id = ?", (mid,)).fetchone()
                    if not row or row[1] != raw_cat or _is_protected_key(mid, {"category": row[1]}):
                        break
                    sources.append(row)
                if len(sources) != len(existing_merged) or (target and target[1] != raw_cat):
                    continue
                # Reject stale model proposals if a fact changed during inference.
                proposed = {f["id"]: f for f in category_facts}
                if any(row[2] != proposed[row[0]]["fact"] or (row[3] or "") != proposed[row[0]]["keywords"] for row in sources + ([target] if target else [])):
                    continue
                # Lossless merge guard: reject consolidations that drop hard factual details or over-compress.
                source_texts = [row[2] for row in sources] + ([target[2]] if target else [])
                is_lossless, loss_reason = _check_lossless_merge(source_texts, fact_text)
                if not is_lossless:
                    logger.warning(
                        "[CONSOLIDATE-GUARD] Rejected lossy merge for %s <- %s: %s",
                        target_id, existing_merged, loss_reason
                    )
                    continue
                placeholders = ",".join("?" for _ in existing_merged)
                links = conn.execute(f"SELECT source_id, target_id, relation FROM entity_links WHERE source_id IN ({placeholders}) OR target_id IN ({placeholders})", existing_merged * 2).fetchall()
                if not dry_run:
                    upsert_fact(target_id, cat_name, fact_text, kws, connection=conn)
                    for src, tgt, relation in links:
                        conn.execute("DELETE FROM entity_links WHERE source_id=? AND target_id=? AND relation=?", (src, tgt, relation))
                        new_src = target_id if src in existing_merged else src
                        new_tgt = target_id if tgt in existing_merged else tgt
                        if new_src != new_tgt:
                            conn.execute("INSERT OR IGNORE INTO entity_links VALUES (?, ?, ?)",
                                         (new_src, new_tgt, relation))
                    for mid in existing_merged:
                        if mid != target_id:
                            conn.execute("DELETE FROM memories WHERE id = ?", (mid,))
                    assert conn.execute("SELECT 1 FROM memories WHERE id = ?", (target_id,)).fetchone() is not None, f"Consolidated target fact '{target_id}' missing after merge"
                    preimage = json.dumps({"summary": diff_summary, "facts": sources, "target": target, "entity_links": links}, ensure_ascii=False)
                    conn.execute("""INSERT INTO consolidation_log
                        (action, category, target_id, merged_ids, diff_summary, rationale)
                        VALUES ('merge', ?, ?, ?, ?, ?)""",
                        (cat_name, target_id, json.dumps(existing_merged), preimage, rationale))

            consolidations.append({
                "category": cat_name,
                "target_id": target_id,
                "merged_ids": existing_merged,
                "fact": fact_text,
                "rationale": rationale,
                "diff_summary": diff_summary
            })
            logger.info(f"[CONSOLIDATE] {diff_summary} (Rationale: {rationale})")
    except Exception as e:
        raise SyncExtractionError(f"Consolidation failed: {e}") from e

    return consolidations


def _propose_consolidations_learnings(categories_to_check: dict) -> dict:
    """Ask the extraction LLM for merge & purge proposals over the grouped learnings."""
    canonical_cats = ", ".join(sorted(CANONICAL_LEARNING_CATEGORIES))
    merges = []
    purges = []

    batches = []
    for cat_name, items in sorted(categories_to_check.items()):
        if len(items) <= 25:
            batches.append({cat_name: items})
        else:
            chunk_size = 20
            for i in range(0, len(items), chunk_size):
                batches.append({cat_name: items[i:i+chunk_size]})

    for batch_categories in batches:
        items_json = json.dumps(batch_categories, ensure_ascii=False, indent=2)
        prompt = f"""You are the Experiential Learnings Consolidation & Pruning Engine for the user.
Review the following learnings grouped by category.
1. MERGE: Combine duplicate, heavily overlapping, or closely related heuristics into ONE canonical, authoritative learning without losing concrete rules or constraints.
2. PURGE: Mark ONLY obvious one-time bug fixes or obsolete single-PR notes for deletion. NEVER purge user workflow directives, tool/host routing rules, repository policies, communication styles, safety rules, or personal preferences.
3. PRESERVE: When in doubt, leave a learning untouched (do not list it in merges or purges).

Categories and Learnings:
{items_json}

ALLOWED CATEGORIES: {canonical_cats}

Respond ONLY with valid JSON:
{{
  "merges": [
    {{
      "target_id": "authoritative.key",
      "category": "architecture",
      "insight": "Clean authoritative heuristic...",
      "context": "Context...",
      "keywords": "keywords",
      "merged_ids": ["redundant.key.1", "redundant.key.2"],
      "rationale": "Reason for merge"
    }}
  ],
  "purges": [
    {{
      "id": "obsolete.key",
      "rationale": "One-time bugfix note with no future heuristic value"
    }}
  ]
}}
"""
        out = _infer_json(prompt, timeout=120, model=CONSOLIDATION_MODEL_NAME) if CONSOLIDATION_MODEL_NAME else _infer_json(prompt, timeout=120)
        json_match = re.fullmatch(r'\{.*\}', out.strip(), re.DOTALL)
        if not json_match:
            raise SyncExtractionError("Consolidation output must be a JSON object")
        try:
            batch_data = json.loads(json_match.group(0))
            if isinstance(batch_data, dict):
                if isinstance(batch_data.get("merges"), list):
                    merges.extend(batch_data["merges"])
                if isinstance(batch_data.get("purges"), list):
                    purges.extend(batch_data["purges"])
        except ValueError as e:
            raise SyncExtractionError(f"Consolidation failed: {e}") from e

    return {"merges": merges, "purges": purges}


def consolidate_learnings(dry_run: bool = False, proposals: dict = None, snapshot: dict = None,
                          allow_purges: bool = True) -> list:
    """Analyze all stored learnings per category with Gemini LLM or externally authored proposals,
    detect duplicate/overlapping heuristics, merge them cleanly into a single authoritative record,
    optionally purge obsolete/one-time bugfix learnings, rewiring entity_links and logging to consolidation_log.
    """
    if proposals is not None and snapshot is None:
        raise SyncExtractionError("Consolidation proposals require the snapshot they were written against")
    if snapshot is None:
        snapshot = export_consolidation_snapshot(entity_type="learnings")
    if not isinstance(snapshot, dict) or not all(k in snapshot for k in ("categories", "revisions", "generation")):
        raise SyncExtractionError("Consolidation snapshot must come from export_consolidation_snapshot")
    if snapshot.get("entity_type") not in (None, "learnings"):
        raise SyncExtractionError("Consolidation snapshot entity_type mismatch: expected 'learnings'")
    categories_to_check = snapshot["categories"]
    consolidation_revisions = snapshot["revisions"]
    consolidation_gen = snapshot["generation"]

    if not categories_to_check:
        logger.info("[CONSOLIDATE] No learnings categories to consolidate.")
        return []

    if proposals is None:
        proposals = _propose_consolidations_learnings(categories_to_check)

    consolidations = []
    data = proposals
    try:
        if not isinstance(data, dict):
            raise SyncExtractionError('Consolidation requires a dictionary with merges and/or purges')
        merges_list = data.get('merges', [])
        purges_list = data.get('purges', [])
        if not isinstance(merges_list, list) or not isinstance(purges_list, list):
            raise SyncExtractionError('Malformed consolidation proposal: merges and purges must be lists')

        # Validate merges schema
        for merge in merges_list:
            if not isinstance(merge, dict) or not isinstance(merge.get('merged_ids'), list) or any(not isinstance(mid, str) or not mid.strip() for mid in merge['merged_ids']):
                raise SyncExtractionError('Malformed consolidation merge proposal')
            for field in ('target_id', 'category', 'insight'):
                require_text(merge.get(field), field)

        # Validate purges schema
        for purge in purges_list:
            if not isinstance(purge, dict) or not isinstance(purge.get('id'), str) or not purge['id'].strip():
                raise SyncExtractionError('Malformed consolidation purge proposal')

        # Process merges
        for merge in merges_list:
            target_id = require_text(merge.get("target_id"), "target_id")
            raw_cat = require_text(merge.get("category", "general"), "category")
            cat_name = _normalize_category(raw_cat, CANONICAL_LEARNING_CATEGORIES)
            insight_text = require_text(merge.get("insight"), "insight")
            context_text = merge.get("context", "")
            kws = merge.get("keywords", "")
            rationale = merge.get("rationale", "")

            raw_merged = merge.get("merged_ids", [])
            merged_ids = []
            for m in raw_merged:
                mid = require_text(m, "merged_id")
                if mid != target_id and mid not in merged_ids:
                    merged_ids.append(mid)

            if not target_id or not merged_ids or not insight_text:
                continue

            category_items = categories_to_check.get(raw_cat, categories_to_check.get(cat_name, []))
            existing_merged = [m for m in merged_ids if any(f["id"] == m for f in category_items)]
            existing_merged = [m for m in existing_merged if m != target_id]
            if not existing_merged:
                continue

            diff_summary = f"Merged [{', '.join(existing_merged)}] into [{target_id}]"

            with db_session() as conn, conn:
                if not dry_run:
                    conn.execute("BEGIN IMMEDIATE")
                if schema.get_db_generation(conn) != consolidation_gen:
                    logger.warning('Rejected stale consolidation proposal for %s: database generation changed', target_id)
                    continue
                stale = False
                for entity_id in set(existing_merged + [target_id]):
                    row = conn.execute("SELECT revision FROM entity_revisions WHERE entity_type='learnings' AND entity_id=?", (entity_id,)).fetchone()
                    if (row[0] if row else None) != consolidation_revisions.get(entity_id):
                        stale = True
                if stale:
                    logger.warning('Rejected stale consolidation proposal for %s', target_id)
                    continue
                target = conn.execute("SELECT id, category, insight, context, keywords FROM learnings WHERE id = ?", (target_id,)).fetchone()
                allowed_ids = {f["id"] for f in category_items}
                if target and (target_id not in allowed_ids or _is_protected_key(target_id, {"category": target[1]})):
                    continue
                # Collision guard: new ID must not exist in other layers
                if not target and any(conn.execute(f"SELECT 1 FROM {table} WHERE id = ?", (target_id,)).fetchone() for table in ("memories", "episodes")):
                    continue
                sources = []
                for mid in existing_merged:
                    row = conn.execute("SELECT id, category, insight, context, keywords FROM learnings WHERE id = ?", (mid,)).fetchone()
                    if not row or row[1] != raw_cat or _is_protected_key(mid, {"category": row[1]}):
                        break
                    sources.append(row)
                if len(sources) != len(existing_merged) or (target and target[1] != raw_cat):
                    continue

                placeholders = ",".join("?" for _ in existing_merged)
                links = conn.execute(f"SELECT source_id, target_id, relation FROM entity_links WHERE source_id IN ({placeholders}) OR target_id IN ({placeholders})", existing_merged * 2).fetchall()
                if not dry_run:
                    upsert_learning(target_id, cat_name, insight_text, context_text, kws, connection=conn)
                    for src, tgt, relation in links:
                        conn.execute("DELETE FROM entity_links WHERE source_id=? AND target_id=? AND relation=?", (src, tgt, relation))
                        new_src = target_id if src in existing_merged else src
                        new_tgt = target_id if tgt in existing_merged else tgt
                        if new_src != new_tgt:
                            conn.execute("INSERT OR IGNORE INTO entity_links VALUES (?, ?, ?)", (new_src, new_tgt, relation))
                    for mid in existing_merged:
                        if mid != target_id:
                            conn.execute("DELETE FROM learnings WHERE id = ?", (mid,))
                    assert conn.execute("SELECT 1 FROM learnings WHERE id = ?", (target_id,)).fetchone() is not None
                    preimage = json.dumps({"summary": diff_summary, "learnings": sources, "target": target, "entity_links": links}, ensure_ascii=False)
                    conn.execute("""INSERT INTO consolidation_log
                        (action, category, target_id, merged_ids, diff_summary, rationale)
                        VALUES ('merge', ?, ?, ?, ?, ?)""",
                        (cat_name, target_id, json.dumps(existing_merged), preimage, rationale))

            consolidations.append({
                "action": "merge",
                "category": cat_name,
                "target_id": target_id,
                "merged_ids": existing_merged,
                "insight": insight_text,
                "rationale": rationale,
                "diff_summary": diff_summary
            })
            logger.info(f"[CONSOLIDATE] {diff_summary} (Rationale: {rationale})")

        # Process purges (disabled by default during automated optimize_db runs)
        if not allow_purges:
            if purges_list:
                logger.info("[CONSOLIDATE-GUARD] Skipped %d learning purge proposal(s) (allow_purges=False)", len(purges_list))
            purges_list = []

        for purge in purges_list:
            purge_id = require_text(purge.get("id"), "id")
            rationale = purge.get("rationale", "Obsolete or low-value single-case note")

            with db_session() as conn, conn:
                if not dry_run:
                    conn.execute("BEGIN IMMEDIATE")
                if schema.get_db_generation(conn) != consolidation_gen:
                    logger.warning('Rejected stale purge proposal for %s: database generation changed', purge_id)
                    continue
                row = conn.execute("SELECT revision FROM entity_revisions WHERE entity_type='learnings' AND entity_id=?", (purge_id,)).fetchone()
                if (row[0] if row else None) != consolidation_revisions.get(purge_id):
                    logger.warning('Rejected stale purge proposal for %s', purge_id)
                    continue
                existing_item = conn.execute("SELECT id, category, insight, context, keywords FROM learnings WHERE id = ?", (purge_id,)).fetchone()
                if not existing_item or _is_protected_key(purge_id, {"category": existing_item[1]}):
                    continue

                links = conn.execute("SELECT source_id, target_id, relation FROM entity_links WHERE source_id=? OR target_id=?", (purge_id, purge_id)).fetchall()
                diff_summary = f"Purged [{purge_id}]"

                if not dry_run:
                    conn.execute("DELETE FROM entity_links WHERE source_id=? OR target_id=?", (purge_id, purge_id))
                    conn.execute("DELETE FROM learnings WHERE id = ?", (purge_id,))
                    preimage = json.dumps({"summary": diff_summary, "learning": existing_item, "entity_links": links}, ensure_ascii=False)
                    conn.execute("""INSERT INTO consolidation_log
                        (action, category, target_id, merged_ids, diff_summary, rationale)
                        VALUES ('purge', ?, ?, '[]', ?, ?)""",
                        (existing_item[1], purge_id, preimage, rationale))

            consolidations.append({
                "action": "purge",
                "category": existing_item[1] if existing_item else "general",
                "target_id": purge_id,
                "rationale": rationale,
                "diff_summary": diff_summary
            })
            logger.info(f"[CONSOLIDATE] {diff_summary} (Rationale: {rationale})")

    except Exception as e:
        raise SyncExtractionError(f"Consolidation failed: {e}") from e

    return consolidations


def prune_orphan_links(dry_run: bool = False) -> int:
    """Remove entity links where source or target IDs don't exist in any main table."""
    with db_session() as conn:
        cursor = conn.cursor()

        # Collect all known entity IDs across all tables
        known_ids = set()
        for row in cursor.execute("SELECT id FROM memories"):
            known_ids.add(row[0])
        for row in cursor.execute("SELECT id FROM episodes"):
            known_ids.add(row[0])
        for row in cursor.execute("SELECT id FROM learnings"):
            known_ids.add(row[0])

        # Find orphan links
        cursor.execute("SELECT source_id, target_id, relation FROM entity_links")
        all_links = cursor.fetchall()
        orphans = []
        for src, tgt, rel in all_links:
            if src not in known_ids or tgt not in known_ids:
                orphans.append((src, tgt, rel))

        if orphans and not dry_run:
            for src, tgt, rel in orphans:
                cursor.execute(
                    "DELETE FROM entity_links WHERE source_id = ? AND target_id = ? AND relation = ?",
                    (src, tgt, rel)
                )
            conn.commit()

        return len(orphans)


def prune_stale_calendar_facts(dry_run: bool = False, reference_date=None, grace_days: int = 14) -> list:
    """Identify and prune past one-off calendar appointments and reservations from memories."""
    if reference_date is None:
        reference_date = datetime.date.today()
    elif isinstance(reference_date, str):
        reference_date = datetime.date.fromisoformat(reference_date)

    stale_ids = []
    calendar_patterns = [
        "id LIKE 'calendar.appointment.%'",
        "id LIKE 'calendar.reservation.%'",
        "id LIKE 'calendar.vote.%'",
    ]
    ephemeral_patterns = [
        "id LIKE '%flug_%'",
        "id LIKE '%hotel_%'",
        "id LIKE '%hammam_%'",
        "id LIKE '%rueckreise_%'",
        "id LIKE 'shopping.%order_%'",
    ]
    query = f"SELECT id, fact FROM memories WHERE {' OR '.join(calendar_patterns + ephemeral_patterns)}"
    cutoff_ephemeral = reference_date - datetime.timedelta(days=grace_days)

    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(query)
        for mid, fact in cursor.fetchall():
            m = re.search(r'202\d{5}', mid)
            if m:
                try:
                    dt = datetime.datetime.strptime(m.group(0), '%Y%m%d').date()
                    is_calendar = any(mid.startswith(p) for p in ("calendar.appointment.", "calendar.reservation.", "calendar.vote."))
                    cutoff = reference_date if is_calendar else cutoff_ephemeral
                    if dt < cutoff:
                        stale_ids.append(mid)
                except ValueError:
                    pass

        if stale_ids and not dry_run:
            for sid in stale_ids:
                cursor.execute("DELETE FROM memories WHERE id = ?", (sid,))
                cursor.execute("DELETE FROM entity_links WHERE source_id = ? OR target_id = ?", (sid, sid))
                if delete_vector:
                    try:
                        delete_vector(conn, 'memories', sid)
                    except Exception:
                        pass
            conn.commit()

    return stale_ids


def normalize_existing_categories() -> dict:
    """Apply only known mappings; preserve unknown legacy values for review."""
    counts = {"facts": 0, "learnings": 0, "episodes": 0, "links": 0}
    with db_session() as conn, conn:
        conn.execute('BEGIN IMMEDIATE')
        for table, column, allowed, key in (
            ('memories','category',CANONICAL_FACT_CATEGORIES,'facts'),
            ('learnings','category',CANONICAL_LEARNING_CATEGORIES,'learnings'),
            ('episodes','topic',CANONICAL_EPISODE_TOPICS,'episodes')):
            for entity_id, value in conn.execute(f'SELECT id,{column} FROM {table}').fetchall():
                try:
                    normalized = validate_category(value, allowed)
                except ValueError:
                    logger.warning('Preserving unknown taxonomy: %s/%s category=%r', table, entity_id, value)
                    continue
                if normalized != value:
                    conn.execute(f'UPDATE {table} SET {column}=? WHERE id=?', (normalized,entity_id))
                    counts[key] += 1
        for src, tgt, rel in conn.execute('SELECT source_id,target_id,relation FROM entity_links').fetchall():
            try:
                normalized = map_relation(src,tgt,rel)
            except ValueError:
                logger.warning('Preserving ambiguous legacy relation %r', rel)
                continue
            if normalized != (src,tgt,rel):
                conn.execute('DELETE FROM entity_links WHERE source_id=? AND target_id=? AND relation=?', (src,tgt,rel))
                conn.execute('INSERT OR IGNORE INTO entity_links VALUES (?,?,?)', normalized)
                counts['links'] += 1
    return counts


FTS_COLUMNS = {
    "memories": "id, category, fact, keywords",
    "episodes": "id, topic, title, narrative, entities, stance, keywords",
    "learnings": "id, category, insight, context, keywords",
    "entity_links": "source_id, target_id, relation",
}


def rebuild_fts(conn):
    """Resynchronize standalone FTS tables from authoritative base rows."""
    for table, columns in FTS_COLUMNS.items():
        conn.execute(f"DELETE FROM {table}_fts")
        conn.execute(f"INSERT INTO {table}_fts (rowid, {columns}) SELECT rowid, {columns} FROM {table}")
    try:
        conn.execute("DELETE FROM memories_trigram")
        conn.execute("INSERT INTO memories_trigram (rowid, id, category, fact) SELECT rowid, id, category, fact FROM memories")
    except Exception:
        pass
    _VOCABULARY_CACHE.clear()


@contextmanager
def _readonly_db(path):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as conn:
        yield conn


def optimize_db(apply_changes: bool = False, age_decay: bool = True, consolidate: bool = False,
                allow_learning_purges: bool = False):
    """Preview without writes, or back up and apply maintenance explicitly."""
    target_db = schema.DB_PATH
    if not os.path.exists(target_db) and apply_changes:
        with db_session(target_db):
            pass
    if not os.path.exists(target_db):
        stats = {table: 0 for table in FTS_COLUMNS}
        stats["aging"] = {"cooling": 0, "historic": 0}
    else:
        with _readonly_db(target_db) as conn:
            stats = {table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                     for table in FTS_COLUMNS}
            stats["aging"] = {
                "cooling": conn.execute("SELECT COUNT(*) FROM episodes WHERE status = 'active' AND updated_at < datetime('now', '-30 days')").fetchone()[0] if age_decay else 0,
                "historic": conn.execute("SELECT COUNT(*) FROM episodes WHERE status IN ('active', 'cooling') AND updated_at < datetime('now', '-90 days')").fetchone()[0] if age_decay else 0,
            }
    stats["applied"] = apply_changes
    stats["planned"] = ["normalize", "prune_stale_calendar_facts", "prune_orphan_links", "prune_queue", "rebuild_fts", "vacuum"]
    if age_decay:
        stats["planned"].append("age_episodes")
    if consolidate:
        stats["planned"].append("consolidate")
    if not apply_changes:
        logger.info("[PREVIEW] Planned optimization: %s", stats)
        return stats

    snapshot = create_snapshot(tag="optimization", db_path=target_db)
    logger.info("[BACKUP] Snapshot created: %s", snapshot["filename"])
    archive = archive_path(target_db)
    backups = sorted(archive.glob("memory_db_backup_*_optimization.bak"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in backups[20:]:
        old.unlink()
    if age_decay:
        age_episodes()
    if consolidate:
        stats["merges"] = consolidate_memories()
        try:
            stats["learning_merges"] = consolidate_learnings(allow_purges=allow_learning_purges)
        except Exception as e:
            logger.warning("[CONSOLIDATE] Failed to consolidate learnings: %s", e)
            stats["learning_merges"] = []
    stats["normalized"] = normalize_existing_categories()
    stats["stale_calendar_facts"] = len(prune_stale_calendar_facts(dry_run=False))
    stats["orphan_links"] = prune_orphan_links()
    from queue_manager import prune_processed_turns
    prune_processed_turns(days=7)
    with db_session() as conn, conn:
        rebuild_fts(conn)
    with closing(sqlite3.connect(target_db, timeout=5)) as conn:
        conn.execute("VACUUM")
    logger.info("[SUCCESS] Optimized! Stats: %s", stats)
    return stats

# Keep backward compatibility alias
compact_all = optimize_db


def list_snapshots(archive_dir: str = None) -> list:
    """List all available snapshots with file metadata and record counts."""
    import glob
    archive_dir = archive_dir or str(archive_path(schema.DB_PATH))
    if not os.path.exists(archive_dir):
        return []

    files = sorted(
        glob.glob(os.path.join(archive_dir, "memory_db_backup_*.bak")),
        key=os.path.getmtime,
        reverse=True
    )

    snapshots = []
    for f in files:
        fname = os.path.basename(f)
        sz = os.path.getsize(f)
        mtime = datetime.datetime.fromtimestamp(os.path.getmtime(f)).strftime("%Y-%m-%d %H:%M:%S")

        tag = "optimization"
        if "_manual" in fname:
            tag = "manual"
        elif "_pre_restore" in fname:
            tag = "pre-restore"

        stats = {"facts": 0, "episodes": 0, "learnings": 0, "links": 0}
        try:
            conn = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM memories")
            stats["facts"] = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM episodes")
            stats["episodes"] = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM learnings")
            stats["learnings"] = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM entity_links")
            stats["links"] = cur.fetchone()[0]
            conn.close()
        except Exception:
            pass

        snapshots.append({
            "filename": fname,
            "created_at": mtime,
            "size_kb": f"{sz / 1024:.1f} KB",
            "tag": tag,
            "stats": stats
        })
    return snapshots


def _backup_connections(source, destination, timeout=30):
    """Bound SQLite's internal busy retries, which outlive connect(timeout)."""
    deadline = time.monotonic() + timeout

    def progress(status, remaining, total):
        if time.monotonic() > deadline:
            raise TimeoutError("SQLite online backup timed out")

    source.backup(destination, pages=256, progress=progress, sleep=0.05)


def online_backup(source_path: str, destination_path: str):
    """Capture committed WAL frames, validate, and atomically publish a backup."""
    destination = Path(destination_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".memory-backup-", dir=destination.parent)
    os.close(fd)
    try:
        with _readonly_db(source_path) as src, closing(sqlite3.connect(temporary, timeout=5)) as dst:
            _backup_connections(src, dst)
            _verify_snapshot(dst)
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _verify_snapshot(conn):
    version = conn.execute('PRAGMA user_version').fetchone()[0]
    if version > schema.SCHEMA_VERSION:
        raise ValueError(f'Unsupported snapshot schema: {version}')
    result = conn.execute("PRAGMA integrity_check").fetchall()
    if result != [("ok",)]:
        raise ValueError(f"Snapshot integrity check failed: {result}")
    for table, columns in FTS_COLUMNS.items():
        conn.execute(f"SELECT {columns} FROM {table} LIMIT 0")
        conn.execute(f"SELECT {columns} FROM {table}_fts LIMIT 0")


def create_snapshot(tag: str = "manual", db_path: str = None) -> dict:
    """Create a consistent online snapshot, including committed WAL data."""
    target_db = db_path or schema.DB_PATH
    if not re.fullmatch(r"[a-zA-Z0-9_-]*", tag):
        raise ValueError("Invalid snapshot tag")
    archive_dir = str(archive_path(target_db))
    ts = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
    suffix = f"_{tag}" if tag else ""
    backup_file = os.path.join(archive_dir, f"memory_db_backup_{ts}{suffix}.bak")
    if not os.path.exists(target_db):
        with db_session(target_db):
            pass
    online_backup(target_db, backup_file)
    return {"status": "ok", "filename": os.path.basename(backup_file),
            "message": f"Snapshot created: {os.path.basename(backup_file)}"}


def restore_snapshot(filename: str, db_path: str = None) -> dict:
    target_db = db_path or schema.DB_PATH
    with schema.maintenance_lock(target_db, exclusive=True):
        return _restore_snapshot_locked(filename, target_db)


def _restore_snapshot_locked(filename: str, db_path: str = None) -> dict:
    """Restore through SQLite locking, preserving active connection coherence."""
    target_db = db_path or schema.DB_PATH
    archive_dir = archive_path(target_db)
    if not re.fullmatch(r"memory_db_backup_[a-zA-Z0-9_.-]+\.bak", filename):
        raise ValueError("Invalid snapshot filename format.")
    source_path = archive_dir / filename
    if source_path.is_symlink() or not source_path.is_file():
        raise FileNotFoundError(f"Snapshot '{filename}' not found in archive directory.")
    safety_backup = None
    with _readonly_db(source_path) as src:
        _verify_snapshot(src)
        if os.path.exists(target_db):
            try:
                safety_backup = create_snapshot("pre_restore", target_db)["filename"]
            except (sqlite3.DatabaseError, ValueError) as error:
                raise RuntimeError("Cannot safely back up the current database. Stop all database clients and perform offline recovery; no live files were replaced.") from error
        Path(target_db).parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(target_db, timeout=5)) as dst:
            _backup_connections(src, dst)
            with dst:
                schema.bump_db_generation(dst)
                if dst.execute('PRAGMA user_version').fetchone()[0] < schema.SCHEMA_VERSION:
                    schema._init_schema(dst)
                    schema._upgrade_schema(dst)
                rebuild_fts(dst)
            counts = {key: dst.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                      for key, table in (("facts", "memories"), ("episodes", "episodes"),
                                         ("learnings", "learnings"), ("links", "entity_links"))}
    schema._SCHEMA_INITIALIZED.discard(target_db)
    return {"status": "ok", "message": f"Successfully restored to snapshot {filename}.",
            "restored_snapshot": filename, "safety_backup": safety_backup,
            "db_size": f"{os.path.getsize(target_db) / 1024:.1f} KB", "counts": counts}


def main():
    parser = argparse.ArgumentParser(description="AGY Multi-Layer Cognitive Memory Engine")
    parser.add_argument("--version", "-v", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    pf = subparsers.add_parser("prefetch", help="Multi-layer FTS5 prefetch for a query with entity linking & status weighting")
    pf.add_argument("query", type=str, help="User query text")

    st = subparsers.add_parser("sync-turn", help="Extract & sync persistent info from a conversation turn")
    st.add_argument("--user", type=str, required=True)
    st.add_argument("--assistant", type=str, required=True)
    st.add_argument("--dry-run", action="store_true", help="Show proposed changes without writing to DB")

    ad = subparsers.add_parser("add", help="Manually add/update an atomic fact")
    ad.add_argument("--id", type=str, required=True)
    ad.add_argument("--category", type=str, default="general")
    ad.add_argument("--fact", type=str, required=True)
    ad.add_argument("--keywords", type=str, default="")

    ae = subparsers.add_parser("add-episode", help="Manually add/update a narrative episode")
    ae.add_argument("--id", type=str, required=True)
    ae.add_argument("--topic", type=str, required=True)
    ae.add_argument("--title", type=str, required=True)
    ae.add_argument("--narrative", type=str, required=True)
    ae.add_argument("--period", type=str, default="")
    ae.add_argument("--status", type=str, default="active", choices=["active", "cooling", "historic", "resolved"])
    ae.add_argument("--entities", type=str, default="")
    ae.add_argument("--stance", type=str, default="")
    ae.add_argument("--keywords", type=str, default="")

    al = subparsers.add_parser("add-learning", help="Manually add/update an experiential learning")
    al.add_argument("--id", type=str, required=True)
    al.add_argument("--category", type=str, default="general")
    al.add_argument("--insight", type=str, required=True)
    al.add_argument("--context", type=str, default="")
    al.add_argument("--keywords", type=str, default="")

    # Entity link CLI commands
    lk = subparsers.add_parser("link", help="Create a relationship link between two entities / memory IDs")
    lk.add_argument("--source", type=str, required=True, help="Source memory ID or entity")
    lk.add_argument("--target", type=str, required=True, help="Target memory ID or entity")
    lk.add_argument("--relation", type=str, required=True, help="Relationship type (e.g. 'hosts', 'member_of', 'depends_on', 'owns')")

    unlk = subparsers.add_parser("unlink", help="Remove relationship link between two entities")
    unlk.add_argument("--source", type=str, required=True)
    unlk.add_argument("--target", type=str, required=True)
    unlk.add_argument("--relation", type=str, default=None)

    # Episode aging CLI command
    ag = subparsers.add_parser("age-episodes", help="Run automatic state decay for episodes (active -> cooling -> historic)")
    ag.add_argument("--days-to-cooling", type=int, default=30)
    ag.add_argument("--days-to-historic", type=int, default=90)

    # Semantic consolidation CLI command
    cs = subparsers.add_parser("consolidate", help="Run LLM semantic deduplication & consolidation of atomic facts or learnings")
    cs.add_argument("--type", choices=["memories", "learnings"], default="memories", help="Entity type to consolidate (default: memories)")
    cs.add_argument("--apply", action="store_true", help="Apply consolidations to database")
    cs.add_argument("--dry-run", action="store_true", help="Show proposed consolidations without writing")
    cs.add_argument("--export-file", help="Write the grouped snapshot for an external reviewer to this path, then exit")
    cs.add_argument("--category", help="With --export-file: export only this category")
    cs.add_argument("--proposals-file", help="Apply merge proposals from this JSON file instead of calling the LLM (dry run unless --apply)")
    cs.add_argument("--snapshot-file", help="Snapshot the proposals were written against (required with --proposals-file)")

    op = subparsers.add_parser("optimize", help="Run episode aging, rebuild FTS indexes, VACUUM, report stats")
    op.add_argument("--apply", action="store_true", help="Apply optimization")
    op.add_argument("--no-age", action="store_true", help="Skip episode aging")
    op.add_argument("--consolidate", action="store_true", default=False, help="Explicitly enable semantic deduplication")
    op.add_argument("--no-consolidate", action="store_false", dest="consolidate", help="Skip semantic deduplication")
    op.add_argument("--allow-learning-purges", action="store_true", default=False, help="Allow automated purging of learnings during consolidation (disabled by default)")

    # Keep backward compatibility
    cp = subparsers.add_parser("compact", help="(Alias for 'optimize') Rebuild FTS indexes & VACUUM")
    cp.add_argument("--apply", action="store_true")
    cp.add_argument("--consolidate", action="store_true", default=False, help="Explicitly enable semantic deduplication")
    cp.add_argument("--no-consolidate", action="store_false", dest="consolidate", help="Skip semantic deduplication")
    cp.add_argument("--allow-learning-purges", action="store_true", default=False, help="Allow automated purging of learnings during consolidation (disabled by default)")

    # Snapshot management CLI commands
    sn = subparsers.add_parser("snapshots", help="List database backup snapshots")
    sn.add_argument("--create", action="store_true", help="Create a new manual snapshot")

    rs = subparsers.add_parser("restore", help="Restore database from a backup snapshot")
    rs.add_argument("filename", type=str, help="Snapshot filename to restore (e.g. memory_db_backup_2026-09-02_092632.bak)")

    subparsers.add_parser("list", help="List all stored facts, episodes, learnings, and entity links")

    ui_p = subparsers.add_parser("ui", help="Launch real-time debug web dashboard")
    ui_p.add_argument("--port", type=int, default=None, help="Port to listen on (default from .env)")
    ui_p.add_argument("--host", type=str, default=None, help="Host to bind to (default from .env)")
    ui_p.add_argument("--allowed-hosts", type=str, default=None, help="Comma-separated list of allowed Host header values")
    ui_p.add_argument("--allow-private-networks", action="store_true", default=None, help="Permit private and mesh network Host headers")

    mg = subparsers.add_parser("migrate", help="Run database migrations (e.g. v2.0 -> v2.1)")
    mg.add_argument("--dry-run", action="store_true", help="Simulate migration without modifying database")
    mg.add_argument("--db", type=str, default=None, help="Path to SQLite database")

    args = parser.parse_args()

    if args.command in ("prefetch", "list"):
        for handler in logger.handlers:
            handler.setStream(sys.stdout)

    if args.command == "prefetch":
        prefetch(args.query)
    elif args.command == "sync-turn":
        sync_turn(args.user, args.assistant, dry_run=args.dry_run)
    elif args.command == "add":
        upsert_fact(args.id, args.category, args.fact, args.keywords)
        print(f"Added fact {args.id}")
    elif args.command == "add-episode":
        upsert_episode(args.id, args.topic, args.title, args.narrative, args.period, args.status, args.entities, args.stance, args.keywords)
        print(f"Added episode {args.id}")
    elif args.command == "add-learning":
        upsert_learning(args.id, args.category, args.insight, args.context, args.keywords)
        print(f"Added learning {args.id}")
    elif args.command == "link":
        link_entities(args.source, args.target, args.relation)
        print(f"Linked: {args.source} --[{args.relation}]--> {args.target}")
    elif args.command == "unlink":
        unlink_entities(args.source, args.target, args.relation)
        print(f"Unlinked: {args.source} <-> {args.target}")
    elif args.command == "age-episodes":
        res = age_episodes(args.days_to_cooling, args.days_to_historic)
        print(f"Cooled: {len(res['cooled'])}, Historic: {len(res['historied'])}")
    elif args.command == "consolidate":
        entity_type = getattr(args, "type", "memories")
        if args.export_file:
            snapshot = export_consolidation_snapshot(category=args.category, entity_type=entity_type)
            Path(args.export_file).write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps({"exported": args.export_file,
                              "entity_type": entity_type,
                              "categories": {k: len(v) for k, v in snapshot["categories"].items()}}))
        elif args.proposals_file:
            if not args.snapshot_file:
                parser.error("--proposals-file requires --snapshot-file")
            proposals = json.loads(Path(args.proposals_file).read_text(encoding="utf-8"))
            snapshot = json.loads(Path(args.snapshot_file).read_text(encoding="utf-8"))
            apply_flag = args.apply and not args.dry_run
            if apply_flag:
                create_snapshot(tag="consolidate")
            if snapshot.get("entity_type") == "learnings" or entity_type == "learnings":
                results = consolidate_learnings(dry_run=not apply_flag, proposals=proposals, snapshot=snapshot)
            else:
                results = consolidate_memories(dry_run=not apply_flag, proposals=proposals, snapshot=snapshot)
            print(json.dumps({"applied": apply_flag, "entity_type": snapshot.get("entity_type", entity_type), "results": results}, ensure_ascii=False, indent=2))
        else:
            apply_flag = args.apply or (not args.dry_run)
            if entity_type == "learnings":
                consolidate_learnings(dry_run=not apply_flag)
            else:
                consolidate_memories(dry_run=not apply_flag)
    elif args.command in ("compact", "optimize"):
        optimize_db(
            apply_changes=getattr(args, 'apply', True),
            age_decay=not getattr(args, 'no_age', False),
            consolidate=getattr(args, 'consolidate', False),
            allow_learning_purges=getattr(args, 'allow_learning_purges', False)
        )
    elif args.command == "snapshots":
        if args.create:
            res = create_snapshot(tag="manual")
            print(f"[SUCCESS] {res['message']}")
        else:
            snaps = list_snapshots()
            print(f"Found {len(snaps)} snapshot(s) in ~/.gemini/archive:")
            for s in snaps:
                st = s["stats"]
                print(f"  • {s['filename']} ({s['size_kb']}, {s['created_at']}) [{s['tag']}] -> {st['facts']} facts, {st['episodes']} eps, {st['learnings']} lrn, {st['links']} links")
    elif args.command == "restore":
        res = restore_snapshot(args.filename)
        print(f"[SUCCESS] {res['message']}")
        print(f"Safety backup: {res['safety_backup']}")
        st = res["counts"]
        print(f"Database state: {st['facts']} facts, {st['episodes']} eps, {st['learnings']} lrn, {st['links']} links (size: {res['db_size']})")
    elif args.command == "list":
        list_all()
    elif args.command in ("ui", "dashboard"):
        from dashboard import run_dashboard
        from config import DASHBOARD_HOST, DASHBOARD_PORT
        port = args.port or DASHBOARD_PORT
        host = args.host or DASHBOARD_HOST
        allowed = [h.strip().lower() for h in args.allowed_hosts.split(",")] if getattr(args, "allowed_hosts", None) else None
        run_dashboard(host=host, port=port, allowed_hosts=allowed, allow_private=getattr(args, "allow_private_networks", None))
    elif args.command == "migrate":
        from scripts.migrate_v2_to_v2_1 import run_migration
        db_target = args.db or DB_PATH
        print(f"=== AGY Memory Engine: Migration v2.0 -> v2.1 ===")
        print(f"Target Database: {db_target}")
        print(f"Mode: {'DRY RUN (simulation only)' if args.dry_run else 'LIVE MIGRATION'}\n")
        report = run_migration(db_path=db_target, dry_run=args.dry_run, verbose=True)
        print("\n--- Migration Summary ---")
        print(f"• Facts categories normalized:      {report['facts_migrated']}")
        print(f"• Episodes topics/status normalized: {report['episodes_migrated']}")
        print(f"• Learnings categories normalized:   {report['learnings_migrated']}")
        print(f"• Entity links mapped to canonical:  {report['links_mapped']}")
        print(f"• Orphan entity links pruned:        {report['orphan_links_pruned']}")
        if not args.dry_run:
            print(f"\n[MIGRATION COMPLETE] Successfully migrated to v2.1.0.")
            if report["backup_file"]:
                print(f"Safety backup retained at: {report['backup_file']}")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
