from __future__ import annotations

import unittest

import spy_vix_detection


class SpyVixScaffoldTests(unittest.TestCase):
    def test_package_imports(self) -> None:
        self.assertEqual(spy_vix_detection.__version__, "0.1.0")


if __name__ == "__main__":
    unittest.main()
