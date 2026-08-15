"""Expose extension tests to the repository's standard unittest discovery command."""

from experiments.porous_bridge.tests.test_controls import *
from experiments.porous_bridge.tests.test_decoder_leakage import *
from experiments.porous_bridge.tests.test_oracle import *
from experiments.porous_bridge.tests.test_provenance import *
from experiments.porous_bridge.tests.test_source_split import *
from experiments.porous_bridge.tests.test_statistics import *
