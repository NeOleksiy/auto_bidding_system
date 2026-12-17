"""Transactional campaign rounds with persistent disjoint LinUCB state."""

import hashlib
import json
import math
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ARMS = np.array([0.5, 0.75, 1.0, 1.25, 1.5])
HORIZON_SECONDS = 30 * 86400


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


class CampaignError(Exception):
    def __init__(self, status, message):
        self.status, self.message = status, message
        super().__init__(message)


def initial_state():
    return {
        "counts": [0] * 5,
        "attempts": [0] * 5,
        "rewards": [0.0] * 5,
        "inverse": np.repeat(np.eye(6)[None, :, :], 5, axis=0).tolist(),
        "vectors": np.zeros((5, 6)).tolist(),
    }


def choose(state, context, alpha):
    if min(state["counts"]) == 0:
        return int(np.argmin(state["attempts"]))
    inverse, vectors = np.array(state["inverse"]), np.array(state["vectors"])
    ax = inverse @ context
    scores = np.sum(vectors * ax, axis=1) + alpha * np.sqrt(np.maximum(0.0, ax @ context))
    return int(np.argmax(scores))


def learn(state, arm, context, reward):
    inverse = np.array(state["inverse"][arm])
    x = np.array(context)
    ax = inverse @ x
    state["inverse"][arm] = (inverse - np.outer(ax, ax) / (1.0 + x @ ax)).tolist()
    state["vectors"][arm] = (np.array(state["vectors"][arm]) + reward * x).tolist()
    state["counts"][arm] += 1
    state["rewards"][arm] += reward


class CampaignStore:
    def __init__(self, path: Path, clock=time.time):
        self.path, self.clock = path, clock
        path.parent.mkdir(parents=True, exist_ok=True)
        # Keeping an idle connection open avoids closing/recreating WAL on every request.
        self.anchor = sqlite3.connect(path, timeout=5, check_same_thread=False)
        try:
            self.anchor.execute("PRAGMA journal_mode=WAL")
            self.anchor.executescript("""
                CREATE TABLE IF NOT EXISTS campaigns (
                    campaign INTEGER PRIMARY KEY, config TEXT NOT NULL,
                    model_version TEXT NOT NULL, state TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS budgets (
                    campaign INTEGER NOT NULL REFERENCES campaigns(campaign),
                    day INTEGER NOT NULL, budget INTEGER NOT NULL,
                    spent INTEGER NOT NULL DEFAULT 0, reserved INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY(campaign, day),
                    CHECK(spent>=0 AND reserved>=0 AND spent+reserved<=budget));
                CREATE TABLE IF NOT EXISTS rounds (
                    campaign INTEGER NOT NULL REFERENCES campaigns(campaign),
                    round_id TEXT NOT NULL, fingerprint TEXT NOT NULL,
                    created_at REAL NOT NULL, day INTEGER NOT NULL,
                    arm INTEGER, context TEXT, bid INTEGER NOT NULL,
                    decision TEXT NOT NULL, status TEXT NOT NULL,
                    outcome_payload TEXT, outcome_response TEXT,
                    reward_payload TEXT, reward_response TEXT,
                    PRIMARY KEY(campaign, round_id));
                CREATE TABLE IF NOT EXISTS conversions (
                    conversion_id TEXT PRIMARY KEY, campaign INTEGER NOT NULL,
                    round_id TEXT NOT NULL,
                    FOREIGN KEY(campaign,round_id) REFERENCES rounds(campaign,round_id));
            """)
        except Exception:
            self.anchor.close()
            raise

    def close(self):
        self.anchor.close()

    @contextmanager
    def transaction(self, write=True):
        connection = sqlite3.connect(self.path, isolation_level=None, timeout=0.1)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA synchronous=FULL")
            # Reserve budget and update LinUCB under the same cross-process write lock.
            connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def campaign(db, campaign):
        row = db.execute("SELECT * FROM campaigns WHERE campaign=?", (campaign,)).fetchone()
        if row is None:
            raise CampaignError(404, "Campaign not found")
        return row

    @staticmethod
    def round_row(db, campaign, round_id):
        row = db.execute(
            "SELECT * FROM rounds WHERE campaign=? AND round_id=?", (campaign, round_id)
        ).fetchone()
        if row is None:
            raise CampaignError(404, "Round not found")
        return row

    @staticmethod
    def budget(db, campaign, day, configured_budget):
        row = db.execute(
            "SELECT * FROM budgets WHERE campaign=? AND day=?", (campaign, day)
        ).fetchone()
        spent, reserved = (row["spent"], row["reserved"]) if row else (0, 0)
        return {
            "day": day,
            "budget_micros": configured_budget,
            "spent_micros": spent,
            "reserved_micros": reserved,
            "available_micros": configured_budget - spent - reserved,
        }

    def create(self, campaign, config, model_version):
        with self.transaction() as db:
            existing = db.execute(
                "SELECT * FROM campaigns WHERE campaign=?", (campaign,)
            ).fetchone()
            if existing:
                if (
                    existing["config"] != encode(config)
                    or existing["model_version"] != model_version
                ):
                    raise CampaignError(409, "Campaign already exists with different settings")
            else:
                db.execute(
                    "INSERT INTO campaigns VALUES (?,?,?,?)",
                    (campaign, encode(config), model_version, encode(initial_state())),
                )
        return self.status(campaign)

    def status(self, campaign):
        day = int(self.clock()) // 86400
        with self.transaction(write=False) as db:
            row = self.campaign(db, campaign)
            config, state = json.loads(row["config"]), json.loads(row["state"])
            pending = db.execute(
                "SELECT status,count(*) n FROM rounds WHERE campaign=? GROUP BY status", (campaign,)
            ).fetchall()
            return {
                "campaign": campaign,
                "config": config,
                "model_version": row["model_version"],
                "horizon_days": 30,
                "budget": self.budget(db, campaign, day, config["daily_budget_micros"]),
                "linucb": {
                    "counts": state["counts"],
                    "attempts": state["attempts"],
                    "rewards": state["rewards"],
                },
                "rounds": {r["status"]: r["n"] for r in pending},
            }

    def decide(self, campaign, round_id, features, pconv, model_version):
        fingerprint = hashlib.sha256(encode(features).encode()).hexdigest()
        now = self.clock()
        day = int(now) // 86400
        with self.transaction() as db:
            row = self.campaign(db, campaign)
            previous = db.execute(
                "SELECT * FROM rounds WHERE campaign=? AND round_id=?", (campaign, round_id)
            ).fetchone()
            if previous:
                if previous["fingerprint"] != fingerprint:
                    raise CampaignError(409, "Round ID was already used for a different context")
                return json.loads(previous["decision"])
            if row["model_version"] != model_version:
                raise CampaignError(409, "Model version changed; create a new campaign state")
            config, state = json.loads(row["config"]), json.loads(row["state"])
            db.execute(
                "INSERT OR IGNORE INTO budgets(campaign,day,budget) VALUES (?,?,?)",
                (campaign, day, config["daily_budget_micros"]),
            )
            balance = self.budget(db, campaign, day, config["daily_budget_micros"])
            available = balance["available_micros"]
            fraction = (now % 86400) / 86400.0
            relative_balance = available / config["daily_budget_micros"]
            context = np.array(
                [
                    1.0,
                    math.sin(fraction * 2 * math.pi),
                    math.cos(fraction * 2 * math.pi),
                    relative_balance,
                    fraction,
                    pconv,
                ]
            )
            arm, bid, reason = None, 0, "budget_exhausted"
            if available > 0:
                arm = choose(state, context, config["alpha"])
                pacing = min(2.0, max(0.25, relative_balance / max(1.0 - fraction, 0.01)))
                raw_bid = (
                    config["base_bid_micros"]
                    * float(ARMS[arm])
                    * pacing
                    * pconv
                    / config["reference_pconv"]
                )
                bid = (
                    max(1, math.floor(min(available, config["max_bid_micros"], raw_bid)))
                    if raw_bid > 0
                    else 0
                )
                reason = "selected" if bid > 0 else "zero_probability"
            if bid > 0:
                state["attempts"][arm] += 1
                db.execute(
                    "UPDATE budgets SET reserved=reserved+? WHERE campaign=? AND day=?",
                    (bid, campaign, day),
                )
                db.execute(
                    "UPDATE campaigns SET state=? WHERE campaign=?", (encode(state), campaign)
                )
            status = "bid" if bid > 0 else "no_bid"
            response = {
                "round_id": round_id,
                "campaign": campaign,
                "status": status,
                "reason": reason,
                "pconv": pconv,
                "model_version": model_version,
                "horizon_days": 30,
                "arm": arm if bid else None,
                "multiplier": float(ARMS[arm]) if bid else None,
                "bid_micros": bid,
                "budget_at_decision": self.budget(db, campaign, day, config["daily_budget_micros"]),
            }
            db.execute(
                """INSERT INTO rounds(campaign,round_id,fingerprint,created_at,day,arm,context,bid,decision,status)
                        VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    campaign,
                    round_id,
                    fingerprint,
                    now,
                    day,
                    arm,
                    encode(context.tolist()),
                    bid,
                    encode(response),
                    status,
                ),
            )
            return response

    def settle(self, campaign, round_id, outcome):
        with self.transaction() as db:
            row = self.round_row(db, campaign, round_id)
            if row["outcome_payload"] is not None:
                if row["outcome_payload"] != encode(outcome):
                    raise CampaignError(409, "Auction result conflicts with the stored result")
                return json.loads(row["outcome_response"])
            if row["status"] != "bid":
                raise CampaignError(409, "Round has no bid to settle")
            if outcome["cost_micros"] > row["bid"]:
                raise CampaignError(409, "Auction cost exceeds the reserved bid")
            campaign_row = self.campaign(db, campaign)
            config, state = json.loads(campaign_row["config"]), json.loads(campaign_row["state"])
            db.execute(
                "UPDATE budgets SET reserved=reserved-?,spent=spent+? WHERE campaign=? AND day=?",
                (row["bid"], outcome["cost_micros"], campaign, row["day"]),
            )
            status = "awaiting_reward" if outcome["won"] else "lost"
            if not outcome["won"]:
                learn(state, row["arm"], json.loads(row["context"]), 0.0)
                db.execute(
                    "UPDATE campaigns SET state=? WHERE campaign=?", (encode(state), campaign)
                )
            response = {
                "round_id": round_id,
                "status": status,
                "won": outcome["won"],
                "cost_micros": outcome["cost_micros"],
                "reward": None if outcome["won"] else 0,
                "observations": sum(state["counts"]),
                "budget_after_outcome": self.budget(
                    db, campaign, row["day"], config["daily_budget_micros"]
                ),
            }
            db.execute(
                "UPDATE rounds SET status=?,outcome_payload=?,outcome_response=? WHERE campaign=? AND round_id=?",
                (status, encode(outcome), encode(response), campaign, round_id),
            )
            return response

    def reward(self, campaign, round_id, feedback):
        with self.transaction() as db:
            row = self.round_row(db, campaign, round_id)
            if row["reward_payload"] is not None:
                if row["reward_payload"] != encode(feedback):
                    raise CampaignError(409, "Reward conflicts with the stored feedback")
                return json.loads(row["reward_response"])
            if row["status"] != "awaiting_reward":
                raise CampaignError(409, "Reward requires a settled winning round")
            # Pending wins are not negative labels, even if no conversion has arrived yet.
            if self.clock() < row["created_at"] + HORIZON_SECONDS:
                raise CampaignError(409, "Conversion window is not complete")
            if feedback["converted"]:
                if (
                    not row["created_at"]
                    <= feedback["conversion_at"]
                    <= row["created_at"] + HORIZON_SECONDS
                ):
                    raise CampaignError(409, "Conversion is outside the observation window")
                if db.execute(
                    "SELECT 1 FROM conversions WHERE conversion_id=?", (feedback["conversion_id"],)
                ).fetchone():
                    raise CampaignError(409, "Conversion was already credited")
                db.execute(
                    "INSERT INTO conversions VALUES (?,?,?)",
                    (feedback["conversion_id"], campaign, round_id),
                )
            campaign_row = self.campaign(db, campaign)
            state = json.loads(campaign_row["state"])
            value = int(feedback["converted"])
            learn(state, row["arm"], json.loads(row["context"]), value)
            db.execute("UPDATE campaigns SET state=? WHERE campaign=?", (encode(state), campaign))
            response = {
                "round_id": round_id,
                "status": "complete",
                "reward": value,
                "observations": sum(state["counts"]),
            }
            db.execute(
                "UPDATE rounds SET status='complete',reward_payload=?,reward_response=? WHERE campaign=? AND round_id=?",
                (encode(feedback), encode(response), campaign, round_id),
            )
            return response
