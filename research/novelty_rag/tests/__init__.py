"""Tests for ``novelty_rag``. No network, no API calls, no reads of the answer key.

One asymmetry is deliberate and load-bearing: **the tests may import ``experiments.*``; the
package may not.** That is what lets ``test_vendor_drift.py`` compare the vendored adjudication
contract against its upstream source without the package itself taking the dependency. The test
reaches across the boundary precisely so the shipped code does not have to.
"""
