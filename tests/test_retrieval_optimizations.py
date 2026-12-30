"""Tests for unified hybrid retrieval, L2 normalization, cosine migration, stopword/stemming tuning, and RRF."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _test_environment  # noqa: F401

import json
import os
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import agy_memory
import agy_memory_mcp
import config
import embedder
import retrieval
import schema
import vector_index


def _unit_vec(index: int = 0, scale: float = 1.0, dim: int = None) -> np.ndarray:
    d = dim or config.EMBEDDING_DIM
    vec = np.zeros(d, dtype=np.float32)
    vec[index] = float(scale)
    return vec


class TestNormalizationAndRRF(unittest.TestCase):
    def test_l2_normalize_unit_norm(self):
        raw = np.array([3.0, 4.0, 0.0], dtype=np.float32)
        normed = embedder._l2_normalize(raw)
        self.assertEqual(normed.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(normed)), 1.0, places=5)
        self.assertAlmostEqual(float(normed[0]), 0.6, places=5)
        self.assertAlmostEqual(float(normed[1]), 0.8, places=5)

    def test_l2_normalize_zero_vector_safe(self):
        raw = np.zeros(4, dtype=np.float32)
        normed = embedder._l2_normalize(raw)
        self.assertEqual(float(np.linalg.norm(normed)), 0.0)

    def test_embed_texts_normalizes_outputs(self):
        class FakeModel:
            def embed(self, texts):
                return [np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32) for _ in texts]

        with patch.object(embedder, "get_embedder", return_value=FakeModel()):
            out = embedder.embed_texts(["hello", "world"])
        self.assertEqual(len(out), 2)
        for v in out:
            self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=5)

    def test_embed_texts_rejects_nan_vectors(self):
        class BadModel:
            def embed(self, texts):
                return [np.array([np.nan, 0.0, 0.0, 0.0], dtype=np.float32) for _ in texts]

        with patch.object(embedder, "get_embedder", return_value=BadModel()):
            self.assertIsNone(embedder.embed_texts(["bad"]))

    def test_rrf_status_weights_reorder_episodes(self):
        fts = [
            {"id": "ep.resolved", "status": "resolved"},
            {"id": "ep.active", "status": "active"},
        ]
        vec = [
            {"id": "ep.resolved", "status": "resolved"},
            {"id": "ep.active", "status": "active"},
        ]
        fused = embedder.reciprocal_rank_fusion(
            fts, vec, limit=2, status_weights=retrieval.EPISODE_STATUS_WEIGHTS
        )
        self.assertEqual(fused[0]["id"], "ep.active")
        self.assertEqual(fused[1]["id"], "ep.resolved")


class TestTokenizationTuning(unittest.TestCase):
    def test_german_stopwords_filtered(self):
        vocab = {"server", "tailscale", "hund", "versicherung"}
        tokens = retrieval.extract_multilingual_tokens(
            "Welche Server laufen bei mir zuhause über Tailscale? Ich soll nochmal fragen.", vocab
        )
        for sw in ("bei", "über", "ich", "mir", "soll", "nochmal"):
            self.assertNotIn(sw, tokens)
        self.assertIn("server", tokens)
        self.assertIn("tailscale", tokens)

    def test_conservative_stemming_and_compound_skip(self):
        vocab = {"server", "tailscale", "hund", "versicherung"}
        tokens = retrieval.extract_multilingual_tokens("server tailscale Hundeversicherung", vocab)
        self.assertIn("server", tokens)
        self.assertNotIn("serv", tokens)
        self.assertIn("tailscale", tokens)
        self.assertNotIn("tail", tokens)
        self.assertNotIn("scale", tokens)
        self.assertIn("hund", tokens)
        self.assertIn("versicherung", tokens)


class TestCosineSchemaMigration(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, "migrate_test.db")

    def tearDown(self):
        schema._SCHEMA_INITIALIZED.discard(os.path.abspath(self.db_path))
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @unittest.skipUnless(schema.HAS_SQLITE_VEC, "sqlite-vec required")
    def test_upgrade_v212_to_v213_rebuilds_cosine_tables_and_requeues(self):
        import sqlite_vec

        conn = sqlite3.connect(self.db_path)
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)

        # Simulate a v212 database with old L2 vec tables and a stale state row
        schema._init_schema(conn)
        schema._upgrade_schema(conn)
        for vt in ("vec_memories", "vec_episodes", "vec_learnings"):
            conn.execute(f"DROP TABLE IF EXISTS {vt}")
            conn.execute(f"CREATE VIRTUAL TABLE {vt} USING vec0(id TEXT PRIMARY KEY, embedding float[{config.EMBEDDING_DIM}])")
        conn.execute(
            "INSERT INTO memories (id, category, fact, keywords) VALUES ('fact.old', 'infra', 'Old fact', 'old')"
        )
        conn.execute(
            "INSERT OR REPLACE INTO vector_index_config (id, model_name, dimension, repr_version, fingerprint) "
            "VALUES (1, ?, ?, 'v1', 'legacy_fp')",
            (config.EMBEDDING_MODEL_NAME, config.EMBEDDING_DIM),
        )
        conn.execute(
            "INSERT OR REPLACE INTO vector_index_state (entity_type, entity_id, indexed_revision, generation, model_fingerprint, text_hash) "
            "VALUES ('memories', 'fact.old', 1, 'gen', 'legacy_fp', 'hash')"
        )
        conn.execute("UPDATE vector_index_jobs SET status='claimed' WHERE entity_id='fact.old'")
        conn.execute("PRAGMA user_version=212")
        conn.commit()
        conn.close()

        # Re-open through db_session to trigger v212 -> v213 upgrade
        schema._SCHEMA_INITIALIZED.discard(os.path.abspath(self.db_path))
        with schema.db_session(self.db_path) as upgraded:
            version = upgraded.execute("PRAGMA user_version").fetchone()[0]
            self.assertEqual(version, 213)
            for vt in ("vec_memories", "vec_episodes", "vec_learnings"):
                sql = upgraded.execute("SELECT sql FROM sqlite_master WHERE name=?", (vt,)).fetchone()[0]
                self.assertIn("distance_metric=cosine", sql.lower())
            rv, fp = upgraded.execute(
                "SELECT repr_version, fingerprint FROM vector_index_config WHERE id=1"
            ).fetchone()
            self.assertEqual(rv, schema.VECTOR_REPR_VERSION)
            self.assertNotEqual(fp, "legacy_fp")
            self.assertEqual(upgraded.execute("SELECT COUNT(*) FROM vector_index_state").fetchone()[0], 0)
            job_status = upgraded.execute(
                "SELECT status, attempts FROM vector_index_jobs WHERE entity_id='fact.old'"
            ).fetchone()
            self.assertEqual(job_status, ("pending", 0))

    @unittest.skipUnless(schema.HAS_SQLITE_VEC, "sqlite-vec required")
    def test_v213_model_dimension_drift_rebuilds_and_requeues(self):
        with schema.db_session(self.db_path) as conn:
            conn.execute(
                "INSERT INTO memories (id, category, fact, keywords) VALUES ('fact.drift', 'infra', 'Drift fact', 'drift')"
            )
            for vt in ("vec_memories", "vec_episodes", "vec_learnings"):
                conn.execute(f"DROP TABLE IF EXISTS {vt}")
                conn.execute(f"CREATE VIRTUAL TABLE {vt} USING vec0(id TEXT PRIMARY KEY, embedding float[768] distance_metric=cosine)")
            conn.execute(
                "INSERT OR REPLACE INTO vector_index_config (id, model_name, dimension, repr_version, fingerprint) "
                "VALUES (1, 'jinaai/jina-embeddings-v2-base-de', 768, 'v2_cosine', 'old_jina_fp')"
            )
            conn.execute(
                "INSERT OR REPLACE INTO vector_index_state (entity_type, entity_id, indexed_revision, generation, model_fingerprint, text_hash) "
                "VALUES ('memories', 'fact.drift', 1, 'gen', 'old_jina_fp', 'hash')"
            )
            conn.execute("UPDATE vector_index_jobs SET status='claimed' WHERE entity_id='fact.drift'")
            conn.commit()

        schema._SCHEMA_INITIALIZED.discard(os.path.abspath(self.db_path))
        with schema.db_session(self.db_path) as reconciled:
            for vt in ("vec_memories", "vec_episodes", "vec_learnings"):
                sql = reconciled.execute("SELECT sql FROM sqlite_master WHERE name=?", (vt,)).fetchone()[0]
                self.assertIn(f"float[{config.EMBEDDING_DIM}]", sql)
                self.assertIn("distance_metric=cosine", sql.lower())
            model, dim, rv, fp = reconciled.execute(
                "SELECT model_name, dimension, repr_version, fingerprint FROM vector_index_config WHERE id=1"
            ).fetchone()
            self.assertEqual(model, config.EMBEDDING_MODEL_NAME)
            self.assertEqual(dim, config.EMBEDDING_DIM)
            self.assertEqual(rv, schema.VECTOR_REPR_VERSION)
            self.assertNotEqual(fp, "old_jina_fp")
            self.assertEqual(reconciled.execute("SELECT COUNT(*) FROM vector_index_state").fetchone()[0], 0)
            self.assertEqual(
                reconciled.execute(
                    "SELECT status, attempts FROM vector_index_jobs WHERE entity_id='fact.drift'"
                ).fetchone(),
                ("pending", 0),
            )


class TestUnifiedHybridRetrieval(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, "retrieval_test.db")
        self._old_db = os.environ.get("AGY_MEMORY_DB")
        self._old_schema_db = schema.DB_PATH
        self._old_mem_db = agy_memory.DB_PATH
        self._old_vi_db = vector_index.DB_PATH
        os.environ["AGY_MEMORY_DB"] = self.db_path
        schema.DB_PATH = self.db_path
        agy_memory.DB_PATH = self.db_path
        vector_index.DB_PATH = self.db_path
        schema._SCHEMA_INITIALIZED.discard(os.path.abspath(self.db_path))
        retrieval.clear_vocabulary_cache()

    def tearDown(self):
        if self._old_db is None:
            os.environ.pop("AGY_MEMORY_DB", None)
        else:
            os.environ["AGY_MEMORY_DB"] = self._old_db
        schema.DB_PATH = self._old_schema_db
        agy_memory.DB_PATH = self._old_mem_db
        vector_index.DB_PATH = self._old_vi_db
        schema._SCHEMA_INITIALIZED.discard(os.path.abspath(self.db_path))
        retrieval.clear_vocabulary_cache()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @unittest.skipUnless(schema.HAS_SQLITE_VEC, "sqlite-vec required")
    def test_cosine_cutoff_filters_offtopic_vectors(self):
        with schema.db_session(self.db_path) as conn:
            agy_memory.upsert_fact("fact.near", "infra", "Tailscale server running", "tailscale", connection=conn)
            agy_memory.upsert_fact("fact.far", "general", "Unrelated garden note", "garden", connection=conn)
            conn.commit()

        # Near = [1, 0, ...], Far = [0, 1, ...] (orthogonal => cosine distance 1.0)
        def fake_embed(text):
            if "Tailscale" in text:
                return _unit_vec(0)
            return _unit_vec(1)

        with patch("vector_index.embed_text", side_effect=fake_embed):
            vector_index.drain_vector_jobs(self.db_path)

        with schema.db_session(self.db_path) as conn:
            with patch("retrieval.embed_text", return_value=_unit_vec(0)):
                res = retrieval.hybrid_retrieve(
                    conn,
                    "completely paraphrased query",
                    limit_facts=5,
                    max_cosine_distance=0.5,
                    apply_jev_gate=False,
                )
        fact_ids = [r["id"] for r in res["facts"]]
        self.assertEqual(fact_ids, ["fact.near"])

    @unittest.skipUnless(schema.HAS_SQLITE_VEC, "sqlite-vec required")
    def test_rrf_overfetching_and_episode_status_weighting(self):
        with schema.db_session(self.db_path) as conn:
            for i in range(6):
                agy_memory.upsert_episode(
                    f"ep.resolved.{i}",
                    "infra",
                    f"Router issue {i}",
                    f"Router maintenance note {i}",
                    status="resolved",
                    keywords="router",
                    connection=conn,
                )
            agy_memory.upsert_episode(
                "ep.active.target",
                "infra",
                "Router outage",
                "Current router troubleshooting",
                status="active",
                keywords="router",
                connection=conn,
            )
            conn.commit()

        with patch("vector_index.embed_text", return_value=_unit_vec(0)):
            vector_index.drain_vector_jobs(self.db_path)

        with schema.db_session(self.db_path) as conn:
            with patch("retrieval.embed_text", return_value=_unit_vec(0)):
                res = retrieval.hybrid_retrieve(
                    conn,
                    "router",
                    limit_facts=0,
                    limit_episodes=2,
                    limit_learnings=0,
                    apply_jev_gate=False,
                )
        self.assertEqual(len(res["episodes"]), 2)
        self.assertEqual(res["episodes"][0]["id"], "ep.active.target")

    def test_search_memory_includes_typo_fallback_and_1hop_links(self):
        with schema.db_session(self.db_path) as conn:
            agy_memory.upsert_fact("infra.beelink", "infra", "Beelink mini server at 100.114.118.47", "beelink", connection=conn)
            agy_memory.upsert_fact("infra.immich", "infra", "Immich photo library runs on port 2283", "immich", connection=conn)
            agy_memory.link_entities("infra.beelink", "infra.immich", "hosts", connection=conn)
            conn.commit()

        # Typo "Beelnik" should match infra.beelink via difflib fallback and expand to infra.immich
        raw = agy_memory_mcp.search_memory("Beelnik", limit=5)
        data = json.loads(raw)
        fact_ids = [f["id"] for f in data["facts"]]
        self.assertIn("infra.beelink", fact_ids)
        self.assertTrue(
            any(e["source"] == "infra.immich" or e["target"] == "infra.immich" for e in data["entity_links"])
        )
        self.assertTrue(any("Immich" in lc for lc in data["linked_context"]))

    def test_prefetch_lexical_only_skips_embedder(self):
        with schema.db_session(self.db_path) as conn:
            agy_memory.upsert_fact("infra.nas", "infra", "Synology NAS backup storage", "nas backup", connection=conn)
            conn.commit()

        with patch("retrieval.embed_text", side_effect=AssertionError("embed_text must not be called")):
            res = agy_memory.prefetch("NAS backup", quiet=True, lexical_only=True)
        self.assertTrue(any(r[0] == "infra.nas" for r in res["facts"]))


if __name__ == "__main__":
    unittest.main()
