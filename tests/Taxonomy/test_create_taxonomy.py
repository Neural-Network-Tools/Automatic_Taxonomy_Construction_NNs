"""Tests for taxonomy creation (``src/taxonomy/create_taxonomy.py``).

The taxonomy builder splits the ``ANNConfiguration`` individuals of an ontology into a
hierarchy using the declarative ``Criteria`` / ``SearchOperator`` / ``ValueOperator``
query language. Because no individuals ship with the base schema
(``data/owl/annett-o-schema.owl``), the tests build a small fixture on top of it so the
expected number of splits is deterministic:

======================  ==========================  ==================
ANNConfiguration        Layers                      TrainingOptimizer
======================  ==========================  ==================
``fixture_a``           conv_a, relu_a, fc_a        opt_sgd
``fixture_b``           pool_b, conv_b              opt_adam
``fixture_c``           embed_c                     opt_adamw
======================  ==========================  ==================

A ``has`` criterion on an existing property therefore splits the set three ways, while a
criterion on a property the ontology does not define (``hasOptimizer``) leaves every
configuration in a single group.

Each test loads the schema into its own owlready2 ``World`` and points the SPARQL
helpers at that world, so schema/individual changes never leak between tests (or into
the shared ``default_world`` used by other suites). Everything runs offline: no LLM, no
Neo4j, and no graph-encoder stack, since the ``graph`` clustering backend is never
requested.
"""

import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from owlready2 import World

from src.taxonomy.create_taxonomy import TaxonomyCreator
from src.taxonomy.criteria import Criteria, SearchOperator, ValueOperator

from utils.constants import Constants as C
from utils.owl_utils import get_class_instances

BASE_SCHEMA = C.ONTOLOGY.BASE_ONTOLOGY_PATH

# (ANNConfiguration name, layer names, training-optimizer names)
FIXTURE = [
    ("fixture_a", ["conv_a", "relu_a", "fc_a"], ["opt_sgd"]),
    ("fixture_b", ["pool_b", "conv_b"], ["opt_adam"]),
    ("fixture_c", ["embed_c"], ["opt_adamw"]),
]

FIXTURE_NAMES = [name for name, _, _ in FIXTURE]

# Annett-o defines no hasOptimizer property, so this criterion cannot split anything.
MISSING_PROPERTY = "hasOptimizer"


def _link(individual, property_name, values):
    """Assert one or more values on an object property.

    owlready2 only accepts a bare assignment for *functional* properties, so
    list-valued properties are appended to instead.
    """
    if not isinstance(values, list):
        values = [values]
    current = getattr(individual, property_name)
    if isinstance(current, list):
        for value in values:
            current.append(value)
    else:
        assert current is None, f"{property_name} is already set to {current!r}"
        setattr(individual, property_name, values[0])


class TestCreateTaxonomy(unittest.TestCase):

    def test_breathing_test(self):
        self.assertEqual(1,1)

    def setUp(self):
        """Load the base schema into a private world and add the fixture individuals."""
        self.tmpdir = tempfile.TemporaryDirectory()
        schema_copy = os.path.join(self.tmpdir.name, "fixture.owl")
        shutil.copy(os.path.abspath(BASE_SCHEMA), schema_copy)

        self.world = World()
        self.onto = self.world.get_ontology(schema_copy).load()

        Network = self.onto.Network
        Layer = self.onto.Layer
        TrainingOptimizer = self.onto.TrainingOptimizer
        TrainingStrategy = self.onto.TrainingStrategy
        TrainingSession = self.onto.TrainingSession
        TrainingSingle = self.onto.TrainingSingle

        for name, layers, optimizers in FIXTURE:
            ann_config = self.onto.ANNConfiguration(name)
            network = Network(f"{name}_network")
            _link(ann_config, "hasNetwork", network)
            _link(network, "hasLayer", [Layer(layer) for layer in layers])

            # hasTrainingOptimizer is defined on NetworkSpecific, so the optimizer hangs
            # off ANNConfiguration -> TrainingStrategy -> TrainingSession -> TrainingSingle.
            strategy = TrainingStrategy(f"{name}_strategy")
            _link(ann_config, "hasTrainingStrategy", strategy)
            session = TrainingSession(f"{name}_session")
            _link(strategy, "hasPrimaryTrainingSession", session)
            training_single = TrainingSingle(f"{name}_single")
            _link(session, "hasPrimaryTrainingStep", training_single)
            _link(training_single, "trainsNetwork", network)
            _link(
                training_single,
                "hasTrainingOptimizer",
                [TrainingOptimizer(optimizer) for optimizer in optimizers],
            )

    def tearDown(self):
        self.tmpdir.cleanup()

    def _create(self, property_name, **create_kwargs):
        """Build a single-level ``has <property_name>`` taxonomy; return (splits, output)."""
        value = ValueOperator(Name=property_name, Op="has")
        op1 = SearchOperator(Name="Levels", Value=[value], HashOn="value")
        criteria = Criteria(Name="Levels Criteria", Searchs=[op1])
        criteria.add(op1)

        tc = TaxonomyCreator(self.onto, [criteria])
        with patch("src.taxonomy.querybuilder.default_world", self.world):
            topnode, facetedTaxonomy, output = tc.create_taxonomy(**create_kwargs)

        self.assertEqual(sorted(topnode.annConfigs), sorted(FIXTURE_NAMES))
        level_key = list(facetedTaxonomy.keys())[0]
        return facetedTaxonomy[level_key]["splits"], output

    def test_create_taxonomy_optimizer_not_existing(self):
        """A property the ontology does not define must not split the configurations."""
        splits, output = self._create(MISSING_PROPERTY)
        self.assertEqual(
            [sorted(anns) for anns in splits.values()], [sorted(FIXTURE_NAMES)]
        )

    def test_create_taxonomy_optimizer_existing(self):
        """hasTrainingOptimizer is reachable through the training chain: one split each."""
        splits, output = self._create("hasTrainingOptimizer")
        self.assertEqual(len(splits), len(FIXTURE))
        self.assertEqual(
            sorted(sorted(anns) for anns in splits.values()),
            [[name] for name in FIXTURE_NAMES],
        )

    def test_create_taxonomy_layer_existing(self):
        """hasLayer splits every architecture by its own set of layer individuals."""
        splits, output = self._create("hasLayer", faceted=True)
        keys = list(splits.keys())
        print(keys)
        self.assertEqual(len(keys), 3) # one split per fixture configuration
        self.assertEqual(
            sorted(sorted(anns) for anns in splits.values()),
            [[name] for name in FIXTURE_NAMES],
        )

    def test_faceted_split_keys_hold_the_layer_values(self):
        """The split keys carry the layer individuals found for each configuration."""
        splits, _ = self._create("hasLayer", faceted=True)
        found = {
            frozenset(value.strip().rsplit("/", 1)[-1] for value in key.split(","))
            for key in splits
        }
        for _, layers, _ in FIXTURE:
            self.assertIn(frozenset(layers), found)

    def test_taxonomy_tree_is_returned_as_json(self):
        """The default (non-faceted) run still serialises the hierarchy."""
        _, output = self._create("hasLayer")
        self.assertIn("Top of Taxonomy", output)
        self.assertIn("fixture_a", output)

    def test_fixture_contains_the_configurations_under_test(self):
        """Guard: the fixture really holds the three configurations being split."""
        instances = get_class_instances(self.onto.ANNConfiguration)
        self.assertEqual(sorted(inst.name for inst in instances), FIXTURE_NAMES)


if __name__ == "__main__":
    unittest.main()
