"""Campaign lifecycle, delayed rewards and concurrent budget reservations."""

import sqlite3
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from autobidding.api import create_app
from autobidding.campaigns import (
    HORIZON_SECONDS,
    CampaignError,
    CampaignStore,
    choose,
    initial_state,
    learn,
)
from autobidding.contracts import CampaignConfig
from autobidding.predictor import CATEGORIES


class CampaignTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.now = 43200.0
        artifact = {
            "format_version": 1,
            "features": CATEGORIES,
            "horizon_days": 30,
            "intercept": 0.0,
            "clock": np.zeros(2),
        }
        for i in range(len(CATEGORIES)):
            artifact[f"category_{i}"] = np.array([1])
            artifact[f"weight_{i}"] = np.zeros(1)
        self.model = self.root / "logistic.npz"
        np.savez(self.model, **artifact)
        self.path = self.root / "campaigns.sqlite3"
        self.client = TestClient(create_app(self.model, self.path, lambda: self.now))
        self.client.__enter__()
        self.config = CampaignConfig(
            daily_budget_micros=1000, base_bid_micros=100, max_bid_micros=500, reference_pconv=0.5
        ).model_dump()
        self.features = {name: 1 for name in CATEGORIES} | {"timestamp": 0}
        self.base = "/v1/campaigns/1"
        self.assertEqual(self.client.put(self.base, json=self.config).status_code, 200)

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.directory.cleanup()

    def decide(self, rid):
        response = self.client.post(
            self.base + "/round", json={"round_id": rid, "context": self.features}
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def outcome(self, rid, won=True, cost=10):
        return self.client.post(
            f"{self.base}/rounds/{rid}/outcome", json={"won": won, "cost_micros": cost}
        )

    def reward(self, rid, converted=True, event="event-1", at=43201.0):
        payload = {"converted": converted}
        if converted:
            payload.update(conversion_id=event, conversion_at=at)
        return self.client.post(f"{self.base}/rounds/{rid}/reward", json=payload)

    def status(self):
        return self.client.get(self.base).json()

    def test_round_outcome_and_reward_are_idempotent(self):
        decision = self.decide("one")
        self.assertEqual(decision["pconv"], 0.5)
        self.assertEqual(decision["bid_micros"], 100)
        self.assertEqual(self.decide("one"), decision)
        self.assertEqual(sum(self.status()["linucb"]["attempts"]), 1)
        self.assertEqual(self.outcome("one", cost=101).status_code, 409)
        self.assertEqual(self.status()["budget"]["reserved_micros"], 100)
        settled = self.outcome("one")
        self.assertEqual(settled.status_code, 200)
        self.assertEqual(self.outcome("one").json(), settled.json())
        self.assertEqual(self.outcome("one", cost=11).status_code, 409)
        self.assertEqual(self.reward("one").status_code, 409)
        self.assertEqual(self.status()["linucb"]["counts"], [0] * 5)
        self.now += HORIZON_SECONDS
        result = self.reward("one")
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(self.reward("one").json(), result.json())
        self.assertEqual(self.reward("one", False).status_code, 409)
        self.assertEqual(sum(self.status()["linucb"]["counts"]), 1)
        self.assertEqual(sum(self.status()["linucb"]["rewards"]), 1)

    def test_unique_conversion_and_observation_window(self):
        for rid in ["one", "two", "three"]:
            self.decide(rid)
            self.assertEqual(self.outcome(rid).status_code, 200)
        self.now += HORIZON_SECONDS
        self.assertEqual(self.reward("one", at=43200.0 + HORIZON_SECONDS + 1).status_code, 409)
        self.assertEqual(self.reward("one", at=43199.0).status_code, 409)
        self.assertEqual(self.reward("one").status_code, 200)
        self.assertEqual(self.reward("two").status_code, 409)
        self.assertEqual(self.reward("two", False).status_code, 200)
        self.assertEqual(self.reward("three", False).status_code, 200)
        self.assertEqual(sum(self.status()["linucb"]["counts"]), 3)
        self.assertEqual(sum(self.status()["linucb"]["rewards"]), 1)

    def test_lost_auction_updates_once_and_releases_budget(self):
        self.decide("loss")
        result = self.outcome("loss", False, 0)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["reward"], 0)
        self.assertEqual(self.outcome("loss", False, 0).json(), result.json())
        self.assertEqual(self.status()["budget"]["available_micros"], 1000)
        self.assertEqual(sum(self.status()["linucb"]["counts"]), 1)
        self.assertEqual(self.reward("loss", False).status_code, 409)

    def test_validations_and_context_conflict(self):
        self.decide("one")
        changed = dict(self.features, cat1=2)
        response = self.client.post(
            self.base + "/round", json={"round_id": "one", "context": changed}
        )
        self.assertEqual(response.status_code, 409)
        changed["campaign"] = 2
        self.assertEqual(
            self.client.post(
                self.base + "/round", json={"round_id": "two", "context": changed}
            ).status_code,
            422,
        )
        self.assertEqual(
            self.client.put(self.base, json=dict(self.config, max_bid_micros=2000)).status_code, 422
        )
        self.assertEqual(self.outcome("one", False, 10).status_code, 422)
        self.assertEqual(self.client.get("/v1/campaigns/2").status_code, 404)
        self.assertEqual(self.outcome("missing").status_code, 404)
        self.assertEqual(
            self.client.put(self.base, json=dict(self.config, alpha=0.2)).status_code, 409
        )

    def test_parallel_reservations_persistence_and_model_version(self):
        stores = [CampaignStore(self.path, lambda: self.now) for _ in range(2)]

        def reserve(i):
            # A busy writer is retryable; the same ID must still reserve only once.
            for _ in range(10):
                try:
                    return stores[i % 2].decide(1, str(i), self.features, 0.5, self.status_version)
                except sqlite3.OperationalError as error:
                    if "locked" not in str(error):
                        raise
                    time.sleep(0.01)
            self.fail("Reservation did not complete after bounded retries")

        self.status_version = self.status()["model_version"]
        try:
            with ThreadPoolExecutor(max_workers=8) as pool:
                decisions = list(pool.map(reserve, range(40)))
            reserved = self.status()["budget"]["reserved_micros"]
            self.assertEqual(reserved, sum(d["bid_micros"] for d in decisions))
            self.assertLessEqual(reserved, 1000)
            self.assertTrue(any(d["status"] == "no_bid" for d in decisions))
            self.assertEqual(stores[1].status(1), self.status())
            with self.assertRaises(CampaignError):
                stores[0].decide(1, "new", self.features, 0.5, "changed-version")
        finally:
            for store in stores:
                store.close()
        with TestClient(create_app(self.model, self.path, lambda: self.now)) as restarted:
            self.assertEqual(restarted.get(self.base).json(), self.status())
            self.assertEqual(
                restarted.post(
                    self.base + "/round", json={"round_id": "0", "context": self.features}
                ).json(),
                decisions[0],
            )

    def test_linucb_update_matches_ridge_and_selects_rewarded_arm(self):
        state = initial_state()
        x = np.array([1.0, 0.0, 1.0, 1.0, 0.5, 0.5])
        for arm in range(5):
            learn(state, arm, x, float(arm == 3))
        expected = np.linalg.inv(np.eye(6) + np.outer(x, x))
        np.testing.assert_allclose(state["inverse"][3], expected, atol=1e-12)
        np.testing.assert_allclose(state["vectors"][3], x)
        self.assertEqual(choose(state, x, 0.1), 3)

    def test_storage_unavailable_returns_503(self):
        with TestClient(create_app(self.model, self.root, lambda: self.now)) as broken:
            self.assertEqual(broken.get("/health").status_code, 200)
            self.assertEqual(broken.get("/ready").status_code, 503)
            self.assertEqual(broken.put(self.base, json=self.config).status_code, 503)

    def test_sqlite_lock_returns_retryable_503_without_mutation(self):

        with sqlite3.connect(self.path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            response = self.client.post(
                self.base + "/round", json={"round_id": "blocked", "context": self.features}
            )
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.headers["Retry-After"], "1")
        self.assertEqual(self.status()["budget"]["reserved_micros"], 0)
        self.decide("blocked")
        self.assertEqual(sum(self.status()["linucb"]["attempts"]), 1)

    def test_late_outcome_charges_original_utc_day(self):
        decision = self.decide("one")
        self.now += 86400
        result = self.outcome("one")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(
            result.json()["budget_after_outcome"]["day"], decision["budget_at_decision"]["day"]
        )
        self.assertEqual(result.json()["budget_after_outcome"]["spent_micros"], 10)
        self.assertEqual(self.status()["budget"]["spent_micros"], 0)
        self.assertEqual(self.status()["budget"]["available_micros"], 1000)


if __name__ == "__main__":
    unittest.main()
