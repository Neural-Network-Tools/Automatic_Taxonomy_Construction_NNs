"""Tests for the no-LLM (code-only) ontology generation path.

The ``use_llm_generation`` flag added to :class:`OntologyProcessor` and
:func:`instantiate_annetto` controls whether the generation-LLM extraction
passes (architecture, objective functions, datasets, hyperparameters) run:

- ``None`` (default): auto-detect. Enabled iff ``*pdf*.json`` paper docs exist
  in the ANN directory, disabled for code-only inputs.
- ``True``: always use the generation LLM (paper-driven extraction).
- ``False``: code/graph-only mode. The parsed code graph (``*code_*.json``
  torch graph files) builds the networks/layers directly; the laya
  decision-model path is kept.

These tests run fully offline: the LLM engine (``init_engine``), the
generation LLM (``_query_llm``) and the laya decision model
(``_query_decision_model``) are patched, so no Ollama/faiss/GPU is needed.
"""

import hashlib
import json
import logging
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from owlready2 import World, get_ontology

from src.ontology_population.initialize_annetto import initialize_annetto
from src.ontology_population.populate_annetto import (
    OntologyProcessor,
    instantiate_annetto,
)
from utils.owl_utils import get_class_instances
from utils.pydantic_models import (
    Architecture,
    DatasetDetails,
    MultiDatasetResponse,
    NetworkDetails,
    NetworkResponse,
    ObjectiveFunctionResponse,
    Subnetwork,
    TaskCharacterizationResponse,
    TaskCharacterizationDetails,
    TermDefinition,
    TrainingSingleDetails,
    TrainingSingleResponse,
)

MODULE = "src.ontology_population.populate_annetto"
BASE_SCHEMA = "data/owl/annett-o-schema.owl"

# md5("fake")[:8] -- prefix used by _format_instance_name for these fixtures.
HASH = hashlib.md5(b"fake").hexdigest()[:8]
PARENT = f"{HASH}_fake-network"
NETWORK = f"{HASH}_fake-network"

LAYER_NAMES = [
    "conv1",
    "relu1",
    "pool1",
    "norm1",
    "fc1",
    "fc2",
]


def fake_torch_graph() -> dict:
    """Parsed-code graph (the format produced by the pytorch extractor)."""
    return {
        "total_num_params": 1234,
        "graph": {
            "node": [
                {
                    "name": "conv1",
                    "op_type": "Conv2d",
                    "input": [],
                    "output": ["relu1"],
                    "num_params": 23296,
                },
                {
                    "name": "relu1",
                    "op_type": "ReLU",
                    "input": ["conv1"],
                    "output": ["pool1"],
                    "num_params": 0,
                },
                {
                    "name": "pool1",
                    "op_type": "MaxPool2d",
                    "input": ["relu1"],
                    "output": ["norm1"],
                    "num_params": 0,
                },
                {
                    "name": "norm1",
                    "op_type": "BatchNorm2d",
                    "input": ["pool1"],
                    "output": ["fc1"],
                    "num_params": 0,
                },
                {
                    "name": "fc1",
                    "op_type": "Linear",
                    "input": ["norm1"],
                    "output": ["fc2"],
                    "num_params": 1000,
                },
                {
                    "name": "fc2",
                    "op_type": "Linear",
                    "input": ["fc1"],
                    "output": [],
                    "num_params": 10,
                },
            ]
        },
    }


def make_ontology():
    """Fresh in-memory copy of the base Annett-o schema (no individuals).

    Each test gets its own owlready2 ``World`` so class/instance changes made
    by the processor never leak between tests.
    """
    world = World()
    onto = world.get_ontology(BASE_SCHEMA).load()
    initialize_annetto(onto, None)
    return onto


def write_docs(ann_path: str, code_docs: bool = True, pdf_docs: bool = False) -> None:
    """Write minimal ANN doc JSON files into ``ann_path``."""
    doc = [{"metadata": {"title": "Fake Paper"}, "content": "chunk one about convs."}]
    if code_docs:
        with open(os.path.join(ann_path, "fake_code_0.json"), "w") as f:
            json.dump(doc, f)
    if pdf_docs:
        with open(os.path.join(ann_path, "fake_pdf.json"), "w") as f:
            json.dump(doc, f)


def _instances(onto, cls):
    return get_class_instances(cls) or []


class NoLlmTestBase(unittest.TestCase):
    """Shared fixture: fresh ontology, temp ann dir, patched LLM/decision model."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.ann_path = self.tmpdir.name
        write_docs(self.ann_path, code_docs=True, pdf_docs=False)
        with open(os.path.join(self.ann_path, "fake_code_torch_0.json"), "w") as f:
            json.dump(fake_torch_graph(), f)
        self.onto = make_ontology()
        self.output_path = os.path.join(self.tmpdir.name, "out.owl")

    def tearDown(self):
        self.tmpdir.cleanup()

    def _run_processor(self, use_llm_generation):
        """Run OntologyProcessor.run with LLM + laya mocked out.

        Returns (processor, mock_llm, mock_decision, mock_init_engine).
        """
        processor = OntologyProcessor(
            ann_path=self.ann_path,
            ann_config_name="fake",
            ontology=self.onto,
            ontology_output_filepath=self.output_path,
            pt_network_names=["network"],
            use_llm_generation=use_llm_generation,
        )
        decision = MagicMock(
            return_value={"answers": {"answer": {"choice": "Supervised Classification"}}}
        )
        llm = MagicMock(return_value=None)
        with (
            patch(f"{MODULE}.init_engine"),
            patch(f"{MODULE}.Router", MagicMock()),
            patch.object(type(processor), "_query_llm", new=llm),
            patch.object(type(processor), "_query_decision_model", new=decision),
        ):
            processor.run(self.ann_path)
        return processor, llm, decision


class TestAutoDetection(NoLlmTestBase):
    """use_llm_generation=None auto-detects from the presence of paper docs."""

    def test_code_only_dir_disables_llm(self):
        self._run_processor(None)
        # no *pdf*.json present -> code-only mode
        self.assertFalse(
            any(getattr(i, "hasCost", None) for i in _instances(self.onto, self.onto.CostFunction))
        )

    def test_pdf_docs_enable_llm(self):
        write_docs(self.ann_path, code_docs=True, pdf_docs=True)
        processor, llm, decision = self._run_processor(None)
        self.assertTrue(processor.use_llm_generation)
        self.assertGreaterEqual(llm.call_count, 1)

    def test_explicit_false_overrides_pdf_docs(self):
        write_docs(self.ann_path, code_docs=True, pdf_docs=True)
        processor, llm, decision = self._run_processor(False)
        self.assertFalse(processor.use_llm_generation)
        llm.assert_not_called()

    def test_missing_docs_raise_file_not_found(self):
        empty = tempfile.TemporaryDirectory()
        try:
            processor = OntologyProcessor(
                ann_path=empty.name,
                ann_config_name="fake",
                ontology=make_ontology(),
                ontology_output_filepath=self.output_path,
                pt_network_names=["network"],
                use_llm_generation=False,
            )
            with patch(f"{MODULE}.init_engine"):
                with self.assertRaises(FileNotFoundError):
                    processor.run(empty.name)
        finally:
            empty.cleanup()

    def test_use_llm_generation_forwarded_by_instantiate_annetto(self):
        """Regression: instantiate_annetto must pass the flag to OntologyProcessor."""
        ctor = MagicMock(return_value=MagicMock())
        with patch(f"{MODULE}.OntologyProcessor", ctor):
            instantiate_annetto(
                "fake",
                self.ann_path,
                self.onto,
                self.output_path,
                pt_network_names=["network"],
                use_llm_generation=False,
            )
        kwargs = ctor.call_args.kwargs
        self.assertIn("use_llm_generation", kwargs)
        self.assertIs(kwargs["use_llm_generation"], False)


class TestCodeOnlyModeSkipsLlm(NoLlmTestBase):
    """In code-only mode every generation-LLM pass is skipped, laya is kept."""

    def setUp(self):
        super().setUp()
        self.processor, self.llm, self.decision = self._run_processor(False)

    def test_llm_never_queried(self):
        self.llm.assert_not_called()

    def test_decision_model_still_used_for_task(self):
        self.assertGreaterEqual(self.decision.call_count, 1)

    def test_network_structure_built_from_code(self):
        networks = {i.name for i in _instances(self.onto, self.onto.Network)}
        self.assertIn(PARENT, networks)
        self.assertIn(NETWORK, networks)

        parent = getattr(self.onto, PARENT)
        # Instance names are hash-prefixed by _format_instance_name. relu1/fc1/fc2
        # are activation-function individuals (the fixture's ReLU/Linear types are
        # matched as activations), so they hang off their parent layer rather than
        # appearing in the network's hasLayer set.
        pref = HASH
        layers = {l.name for l in parent.hasLayer}
        self.assertEqual(
            layers, {f"{pref}_conv1", f"{pref}_norm1", f"{pref}_pool1"}
        )
        # activation functions hang off their parent layer, not the network chain
        conv = getattr(self.onto, f"{pref}_conv1")
        relu = getattr(self.onto, f"{pref}_relu1")
        pool = getattr(self.onto, f"{pref}_pool1")
        self.assertIn("hasActivationFunction", [p.name for p in conv.get_properties()])
        self.assertEqual({l.name for l in conv.hasActivationFunction}, {f"{pref}_relu1"})
        self.assertEqual({l.name for l in conv.nextLayer}, {f"{pref}_pool1"})
        self.assertIn(f"{pref}_conv1", {l.name for l in pool.previousLayer})
        # relu1 is a ReLU individual reached via the activation link
        self.assertEqual({i.name for i in self.onto.ReLU.instances()}, {f"{pref}_relu1"})

    def test_no_llm_only_extraction(self):
        # objective functions / cost / loss only come from the generation LLM
        self.assertEqual(_instances(self.onto, self.onto.CostFunction), [])
        self.assertEqual(_instances(self.onto, self.onto.MinObjectiveFunction), [])
        # datasets likewise (they are reached through _process_training_single,
        # which returns before _process_dataset in code-only mode)
        self.assertEqual(_instances(self.onto, self.onto.Dataset), [])
        self.assertEqual(_instances(self.onto, self.onto.DatasetPipe), [])

    def test_training_chain_still_created(self):
        self.assertEqual(len(_instances(self.onto, self.onto.TrainingStrategy)), 1)
        self.assertEqual(len(_instances(self.onto, self.onto.TrainingSession)), 1)
        self.assertEqual(len(_instances(self.onto, self.onto.TrainingSingle)), 1)
        # hyperparameters are LLM-derived, so they stay unset
        # (owlready2 returns [] - not None - for an unset data property)
        step = _instances(self.onto, self.onto.TrainingSingle)[0]
        self.assertFalse(getattr(step, "batch_size", []))
        self.assertFalse(getattr(step, "number_of_epochs", []))

    def test_ontology_saved(self):
        self.assertTrue(os.path.exists(self.output_path))


class TestLlmModeRegression(NoLlmTestBase):
    """With LLM enabled the full paper-driven path still runs (all mocked)."""

    def _responses(self):
        # query_llm is invoked as query_llm(name, prompt, schema,
        # max_chunks=..., token_budget=...), so the fake must tolerate the kwargs.
        def _fake_query_llm(self, prompt, pydantic_type_schema, **kwargs):
            if pydantic_type_schema is NetworkResponse:
                return NetworkResponse(
                    answer=NetworkDetails(
                        architecture=Architecture(
                            architecture_name="FakeNet",
                            subnetworks=[
                                Subnetwork(name="convolutional network", is_independent=True)
                            ],
                        )
                    )
                )
            if pydantic_type_schema is ObjectiveFunctionResponse:
                return ObjectiveFunctionResponse(
                    loss=TermDefinition(name="CrossEntropy", definition="cross entropy loss"),
                    regularizer=TermDefinition(name="L2Regularization", definition="l2 penalty"),
                    objective="minimize",
                )
            if pydantic_type_schema is TaskCharacterizationResponse:
                return TaskCharacterizationResponse(
                    answer=TaskCharacterizationDetails(task_type="Supervised Classification")
                )
            if pydantic_type_schema is TrainingSingleResponse:
                return TrainingSingleResponse(
                    answer=TrainingSingleDetails(batch_size=32, number_of_epochs=10)
                )
            if pydantic_type_schema is MultiDatasetResponse:
                return MultiDatasetResponse(
                    answer=[
                        DatasetDetails(
                            data_description="Fake dataset of fake images.",
                            dataset_name="FakeNet-123",
                            data_type="Image",
                            number_of_classes=10,
                        )
                    ]
                )
            return None

        return _fake_query_llm

    def test_llm_path_populates_objectives_and_datasets(self):
        processor = OntologyProcessor(
            ann_path=self.ann_path,
            ann_config_name="fake",
            ontology=self.onto,
            ontology_output_filepath=self.output_path,
            pt_network_names=["network"],
            use_llm_generation=True,
        )
        decision = MagicMock(
            return_value={"answers": {"answer": {"choice": "Supervised Classification"}}}
        )
        with (
            patch(f"{MODULE}.init_engine"),
            patch(f"{MODULE}.query_llm", side_effect=self._responses()),
            patch(f"{MODULE}.query_decision_model", decision),
        ):
            processor.run(self.ann_path)

        self.assertTrue(processor.use_llm_generation)
        # LLM-driven objective functions (instance names are hash-prefixed)
        costs = _instances(self.onto, self.onto.CostFunction)
        self.assertEqual(len(costs), 1)
        losses = {l.name for l in costs[0].hasLoss}
        self.assertEqual(losses, {f"{HASH}_crossentropy"})
        objectives = _instances(self.onto, self.onto.MinObjectiveFunction)
        self.assertEqual(len(objectives), 1)
        # LLM-driven datasets
        datasets = {d.name for d in _instances(self.onto, self.onto.Dataset)}
        self.assertIn(f"{HASH}_fakenet-123", datasets)
        # LLM-driven hyperparameters
        step = _instances(self.onto, self.onto.TrainingSingle)[0]
        self.assertEqual(int(step.batch_size[0]), 32)
        self.assertEqual(int(step.number_of_epochs[0]), 10)
        # task characterization is answered by the decision model
        task_types = _instances(self.onto, self.onto.TaskCharacterization)
        self.assertEqual({t.name for t in task_types}, {f"{HASH}_supervised-classification"})


class TestInputValidation(unittest.TestCase):
    """Constructor/validation guards around the flag plumbing."""

    def _onto(self):
        return make_ontology()

    def test_instantiate_annetto_requires_directory(self):
        with self.assertRaises(NotADirectoryError):
            instantiate_annetto("fake", "does/not/exist", self._onto(), "out.owl")

    def test_instantiate_annetto_requires_owl_output(self):
        with tempfile.TemporaryDirectory() as d:
            write_docs(d)
            with self.assertRaises(ValueError):
                instantiate_annetto("fake", d, self._onto(), "out.txt")

    def test_processor_rejects_bad_flag_combinations(self):
        with tempfile.TemporaryDirectory() as d:
            write_docs(d)
            onto = self._onto()
            with self.assertRaises(TypeError):
                OntologyProcessor(d, 5, onto, "out.owl")  # name not str
            with self.assertRaises(TypeError):
                OntologyProcessor(d, "fake", "not-an-ontology", "out.owl")
            with self.assertRaises(TypeError):
                OntologyProcessor("nope", "fake", onto, "out.owl")
            with self.assertRaises(TypeError):
                OntologyProcessor(d, "fake", onto, "out.txt")

    def test_instantiate_annetto_warns_on_missing_pt_networks(self):
        with tempfile.TemporaryDirectory() as d:
            write_docs(d)
            onto = self._onto()
            with patch(f"{MODULE}.OntologyProcessor") as ctor:
                with self.assertWarns(UserWarning):
                    instantiate_annetto("fake", d, onto, "out.owl")
            # default flag is None (auto-detect) and is forwarded
            self.assertIsNone(ctor.call_args.kwargs["use_llm_generation"])


if __name__ == "__main__":
    unittest.main()
