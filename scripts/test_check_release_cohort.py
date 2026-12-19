import json
import unittest

from check_release_cohort import EXPECTED, check


class CohortTests(unittest.TestCase):
    def setUp(self):
        self.cohort = dict.fromkeys(sorted(EXPECTED), "1.2.3")
        self.metadata = {
            "workspace_members": list(self.cohort),
            "packages": [
                {"id": name, "name": name, "version": version, "publish": None}
                for name, version in self.cohort.items()
            ],
        }

    @staticmethod
    def workflow(cohort):
        return f"      cohort-json: '{json.dumps(cohort)}'\n"

    def test_matches_metadata(self):
        check(self.workflow(self.cohort), self.metadata)

    def test_rejects_missing_and_extra_members(self):
        self.cohort.pop("athena-core")
        self.cohort["athena-future"] = "2.0.0"
        with self.assertRaisesRegex(ValueError, "missing .*athena-core.*extra .*athena-future"):
            check(self.workflow(self.cohort), self.metadata)

    def test_rejects_stale_version(self):
        self.cohort["athena-core"] = "1.2.2"
        with self.assertRaisesRegex(ValueError, "athena-core@1.2.2"):
            check(self.workflow(self.cohort), self.metadata)

    def test_rejects_duplicate_and_malformed_literals(self):
        for payload, diagnostic in [
            ('{"athena-core":"1","athena-core":"2"}', "duplicate"),
            ('{"athena-core":}', "Expecting value"),
            ('[]', "expected one literal"),
        ]:
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, diagnostic):
                check(f"cohort-json: '{payload}'", self.metadata)
