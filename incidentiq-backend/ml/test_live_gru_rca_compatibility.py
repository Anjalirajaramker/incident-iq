import unittest

from app.metrics import queries as prometheus_queries
from ml import evaluate_gru_rca as evaluator
from ml.live_gru_rca import (
    FEATURE_COMPATIBILITY_SCHEMA_VERSION,
    FEATURE_SUFFIXES,
    ModelArtifactsUnavailable,
    _feature_source,
    _validate_feature_compatibility,
)


class FeatureCompatibilityTests(unittest.TestCase):
    def setUp(self):
        service = evaluator.SERVICES[0]
        features = sorted(
            f"{service}_{suffix}" for suffix in FEATURE_SUFFIXES
        )
        definitions = {}
        for feature in features:
            query_key = _feature_source(feature, service)
            semantics = {
                "quantity": feature.rsplit("_", 1)[-1],
                "unit": "declared-unit",
                "aggregation": "declared-aggregation",
                "population": service,
            }
            definitions[feature] = {
                "status": "verified",
                "training": {
                    "column": feature,
                    **semantics,
                },
                "live": {
                    "source_query_key": query_key,
                    "promql": prometheus_queries[query_key],
                    **semantics,
                },
            }
        self.service = service
        self.features = features
        self.metadata = {
            "feature_compatibility": {
                "schema_version": FEATURE_COMPATIBILITY_SCHEMA_VERSION,
                "status": "verified",
                "service_population": evaluator.SERVICES,
                "sample_interval_seconds": 1,
                "features": definitions,
            }
        }

    def test_accepts_complete_matching_contract(self):
        _validate_feature_compatibility(
            self.metadata,
            self.service,
            self.features,
            1,
        )

    def test_rejects_unverified_contract(self):
        self.metadata["feature_compatibility"]["status"] = "unverified"
        with self.assertRaises(ModelArtifactsUnavailable):
            _validate_feature_compatibility(
                self.metadata,
                self.service,
                self.features,
                1,
            )

    def test_rejects_semantic_or_cadence_mismatch(self):
        feature = self.features[0]
        self.metadata["feature_compatibility"]["features"][feature][
            "live"
        ]["unit"] = "different-unit"
        with self.assertRaises(ModelArtifactsUnavailable):
            _validate_feature_compatibility(
                self.metadata,
                self.service,
                self.features,
                1,
            )

        self.metadata["feature_compatibility"]["features"][feature][
            "live"
        ]["unit"] = self.metadata["feature_compatibility"]["features"][
            feature
        ]["training"]["unit"]
        self.metadata["feature_compatibility"][
            "sample_interval_seconds"
        ] = 2
        with self.assertRaises(ModelArtifactsUnavailable):
            _validate_feature_compatibility(
                self.metadata,
                self.service,
                self.features,
                2,
            )


if __name__ == "__main__":
    unittest.main()
