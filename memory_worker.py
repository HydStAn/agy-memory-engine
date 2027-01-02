#!/usr/bin/env python3
"""
Autonomous Calm Memory Worker for Antigravity (AGY).
Processes conversation batches from ~/.gemini/turn_queue.db only when:
1. The last message is at least 5 minutes old (inactivity debounce), OR
2. The oldest pending message has waited for 15 minutes (max timeout), OR
3. Explicitly forced via --force (e.g. /remember command).
"""

import os
import sys
import fcntl
import argparse
import datetime
import uuid
from pathlib import Path

# Add memory engine directory to path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from queue_manager import (
    get_pending_stats,
    get_pending_turns,
    mark_turn_status,
    prune_processed_turns,
    claim_batch,
    acknowledge_batch,
    release_batch,
    QUEUE_DB_PATH
)
from agy_memory import is_trivial_prompt, sync_turn
from config import (
    INACTIVITY_THRESHOLD_SECONDS,
    MAX_WAIT_THRESHOLD_SECONDS,
    WORKER_BATCH_SIZE,
    CLAIM_BATCH_SIZE
)

from agy_memory import SyncBusyError, SyncExtractionError

LOCK_FILE = Path(os.environ.get("AGY_WORKER_LOCK_PATH", str(Path(QUEUE_DB_PATH).with_suffix(".worker.lock"))))


def should_process_queue(force: bool = False, db_path: str | None = None) -> tuple[bool, str]:
    """Check if the calm-memory threshold conditions are satisfied."""
    if db_path is None:
        db_path = QUEUE_DB_PATH
    if force:
        return True, "Forced run"

    stats = get_pending_stats(db_path=db_path, retry_delay_seconds=60)
    count = stats["count"]
    if count == 0:
        return False, "Queue is empty"

    newest_age = stats["newest_age_seconds"]
    oldest_age = stats["oldest_age_seconds"]

    # Condition 1: Inactivity debounce (5 min of silence)
    if newest_age >= INACTIVITY_THRESHOLD_SECONDS:
        return True, f"Inactivity threshold met (idle for {newest_age}s, {count} turns)"

    # Condition 2: Max wait time (15 min timeout)
    if oldest_age >= MAX_WAIT_THRESHOLD_SECONDS:
        return True, f"Max wait threshold met (oldest turn {oldest_age}s, {count} turns)"

    return False, f"Chat actively in progress (last message {newest_age}s ago, waiting for 5m idle)"


_LAST_RUN_FAILED_COUNT = 0


def process_queue(batch_size: int = WORKER_BATCH_SIZE, notify: bool = False, db_path: str | None = None) -> int:
    """Process pending conversation batches partitioned strictly by (source, chat_id).

    Uses atomic batch claims with expiring recoverable leases and durable batch IDs.
    Returns the actual count of committed/acknowledged turns.
    """
    _ = notify
    if db_path is None:
        db_path = QUEUE_DB_PATH

    global _LAST_RUN_FAILED_COUNT
    _LAST_RUN_FAILED_COUNT = 0
    committed_count = 0
    remaining = batch_size
    max_iterations = max(batch_size, 50)
    iterations = 0
    attempted_batch_ids = set()

    while remaining > 0 and iterations < max_iterations:
        iterations += 1
        # Interleave fresh claims and retries to reserve capacity for fresh work (BR03)
        prefer_fresh = (iterations % 2 == 0)
        claim = claim_batch(
            batch_size=min(remaining, CLAIM_BATCH_SIZE),
            retry_delay_seconds=60,
            prefer_fresh=prefer_fresh,
            exclude_batch_ids=attempted_batch_ids,
            db_path=db_path
        )
        if not claim or not claim.turns:
            claim = claim_batch(
                batch_size=min(remaining, CLAIM_BATCH_SIZE),
                retry_delay_seconds=60,
                prefer_fresh=not prefer_fresh,
                exclude_batch_ids=attempted_batch_ids,
                db_path=db_path
            )
            if not claim or not claim.turns:
                break

        group_turns = claim.turns
        batch_id = claim.batch_id
        source = claim.source
        chat_id = claim.chat_id
        lease_token = claim.lease_token

        dialogue_blocks = []
        for turn in group_turns:
            u = turn["user_prompt"].strip()
            a = turn["assistant_response"].strip()
            if is_trivial_prompt(u):
                continue
            dialogue_blocks.append(f"User: {u}\nAssistant: {a}")

        if not dialogue_blocks:
            ack_ok = acknowledge_batch(
                batch_id=batch_id,
                lease_token=lease_token,
                status="skipped",
                summary="All turns trivial",
                db_path=db_path
            )
            if ack_ok:
                committed_count += len(group_turns)
                remaining -= len(group_turns)
            else:
                _LAST_RUN_FAILED_COUNT += len(group_turns)
            continue

        combined_dialogue = "\n\n---\n\n".join(dialogue_blocks)

        try:
            changes = sync_turn(
                user_prompt=combined_dialogue,
                assistant_response="Conversation batch complete.",
                dry_run=False,
                batch_id=batch_id
            )

            keys = ("facts", "episodes", "learnings", "entity_links")
            if not isinstance(changes, dict) or any(not isinstance(changes.get(key), list) for key in keys):
                raise SyncExtractionError("sync_turn did not confirm a successful extraction")

            summary_parts = []
            if changes.get("facts"): summary_parts.append(f"{len(changes['facts'])} facts")
            if changes.get("episodes"): summary_parts.append(f"{len(changes['episodes'])} episodes")
            if changes.get("learnings"): summary_parts.append(f"{len(changes['learnings'])} learnings")
            if changes.get("entity_links"): summary_parts.append(f"{len(changes['entity_links'])} links")

            summary = ", ".join(summary_parts) if summary_parts else "No persistent entities found"

            ack_ok = acknowledge_batch(
                batch_id=batch_id,
                lease_token=lease_token,
                status="processed",
                summary=summary,
                db_path=db_path
            )

            if ack_ok:
                committed_count += len(group_turns)
                remaining -= len(group_turns)
            else:
                sys.stderr.write(f"Batch {batch_id} acknowledge failed: lease expired or owned by another worker\n")
                _LAST_RUN_FAILED_COUNT += len(group_turns)
                continue

        except Exception as e:
            sys.stderr.write(f"Error during batch sync for ({source}, {chat_id}): {e}\n")
            _LAST_RUN_FAILED_COUNT += len(group_turns)
            attempted_batch_ids.add(batch_id)
            release_batch(batch_id=batch_id, lease_token=lease_token, error=str(e), db_path=db_path)

    prune_processed_turns(days=7, db_path=db_path)
    return committed_count


def main(db_path: str | None = None):
    parser = argparse.ArgumentParser(description="Autonomous Calm AGY Memory Queue Worker")
    parser.add_argument("--batch-size", type=int, default=WORKER_BATCH_SIZE, help="Total turns to process per run, across multiple claims")
    parser.add_argument("--force", action="store_true", help="Force processing regardless of 5m idle or 15m timer")
    parser.add_argument("--no-notify", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    effective_db_path = db_path if db_path is not None else QUEUE_DB_PATH

    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock_fd = open(LOCK_FILE, "w")
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_fd.close()
        sys.stderr.write("Memory worker is already running; no work acknowledged by this invocation.\n")
        sys.exit(2)

    try:
        # Drain vector jobs even if turn queue is idle or debouncing
        try:
            from vector_index import drain_vector_jobs
            drain_vector_jobs(batch_size=args.batch_size, max_batches=4)
        except Exception as e:
            sys.stderr.write(f"[WARN] Failed to drain vector jobs: {e}\n")

        can_run, reason = should_process_queue(force=args.force, db_path=effective_db_path)
        if not can_run:
            sys.exit(0)

        count = process_queue(batch_size=args.batch_size, db_path=effective_db_path)
        if count > 0:
            print(f"Memory Worker: Processed batch of {count} turn(s) ({reason}).")

        # Drain any newly committed vector jobs from this run
        try:
            from vector_index import drain_vector_jobs
            drain_vector_jobs(batch_size=args.batch_size, max_batches=4)
        except Exception:
            pass

        if _LAST_RUN_FAILED_COUNT > 0:
            sys.exit(1)
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            lock_fd.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
