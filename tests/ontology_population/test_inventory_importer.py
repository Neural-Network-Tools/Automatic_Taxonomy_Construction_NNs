"""Tests for importing a "Neural Network Inventory" JSON file into annett-o.

The importer (``src/ontology_population/inventory_models.py`` + the inventory
branch of ``OntologyProcessor``) validates the inventory against the JSON Schema
mirror, adapts ``db_data.network`` / ``db_data.graphs`` into the legacy parsed-code
node format, and populates ANNConfiguration / Network / Layer individuals plus
capture metadata as data properties.

All tests run fully offline: no *code_*.json docs, no generation LLM, and the laya
decision model is disabled.
"""

import hashlib
import json
import os
import tempfile
import unittest

from owlready2 import World

from src.ontology_population.initialize_annetto import initialize_annetto
from src.ontology_population.inventory_models import (
    InventoryEntry,
    entry_parameter_count,
    graph_to_parsed_code,
    layer_hint_for,
    load_inventory,
    looks_like_inventory,
    module_param_summary,
    normalize_type,
    readable_target,
    to_parsed_code,
    validate_against_json_schema,
    validate_inventory,
)
from src.ontology_population.populate_annetto import (
    MATCH_EXACT,
    MATCH_NONE,
    MATCH_SUBSTRING,
    OntologyProcessor,
    _entry_match_rank,
    _select_inventory_entries,
    populate_ontology_from_inventory,
)
from utils.owl_utils import ann_config_matches, ann_instance_hash, get_class_instances

BASE_SCHEMA = "data/owl/annett-o-schema.owl"


def _prefix(ann_config_name: str) -> str:
    """Instance-name prefix used by OntologyProcessor._format_instance_name."""
    return hashlib.md5(ann_config_name.encode()).hexdigest()[:8]


# populate_ontology_from_inventory() defaults to ann_name="" (import everything)
HASH = _prefix("")
# ANNConfiguration individual and the single Network for capture_key "fx_trace"
ANN = f"{HASH}_tinynet"
NETWORK = f"{HASH}_tinynet-fx_trace"


def _parameter(name, shape, dtype="torch.float32", pid=None, requires_grad=True):
    return {
        "dtype": dtype,
        "id": pid or f"param_{name}",
        "name": name,
        "requires_grad": requires_grad,
        "shape": shape,
    }


def _module(name, mtype, parameters, attributes=None):
    return {
        "name": name,
        "type": mtype,
        "parameters": parameters,
        "attributes": attributes or {},
    }


def _graph_node(name, ntype, target, input_nodes, users, tensor_shape=None, **extra):
    node = {
        "args": {},
        "buffer_refs": extra.pop("buffer_refs", []),
        "input": [],
        "input_kind": "tensor",
        "input_nodes": input_nodes,
        "kwargs": {},
        "module_stack": {},
        "name": name,
        "op": target,
        "original_target": extra.pop("original_target", None),
        "parameter_refs": extra.pop("parameter_refs", []),
        "parameters": {},
        "target": target,
        "tensor_metadata": None
        if tensor_shape is None
        else {
            "device": "cpu",
            "dtype": "torch.float32",
            "layout": "strided",
            "requires_grad": True,
            "shape": tensor_shape,
            "stride": [1] * len(tensor_shape),
        },
        "type": ntype,
        "users": users,
    }
    node.update(extra)
    return node


def _graph(capture_key="fx_trace"):
    """Small conv net export graph: conv -> relu -> pool -> flatten -> fc (with a view op)."""
    nodes = [
        _graph_node("x", "placeholder", "x", [], ["view"], tensor_shape=[1, 3, 32, 32]),
        _graph_node("view", "call_method", "view", ["x"], ["conv1"]),  # plumbing only
        _graph_node(
            "conv1", "call_module", "features.0", ["view"], ["relu1"],
            tensor_shape=[1, 16, 32, 32],
        ),
        _graph_node(
            "relu1", "call_module", "relu", ["conv1"], ["pool1"],
            tensor_shape=[1, 16, 32, 32],
        ),
        _graph_node(
            "pool1", "call_module", "pool", ["relu1"], ["flatten1"],
            tensor_shape=[1, 16, 16, 16],
        ),
        _graph_node("flatten1", "call_function", "aten.flatten.using_ints", ["pool1"], ["fc1"]),
        _graph_node(
            "fc1", "call_module", "classifier.4", ["flatten1"], ["out"],
            tensor_shape=[1, 10],
        ),
        _graph_node("out", "output", "output", ["fc1"], []),
    ]
    return {
        "model": "TinyNet",
        "library": "pytorch",
        "graph_type": "exported_program",
        "torch_version": "2.5.1",
        "capture_key": capture_key,
        "nodes": nodes,
        "graph_signature": {
            "inputs": [
                {
                    "argument": "x",
                    "kind": "positional",
                    "name": "x",
                    "target": "x",
                }
            ],
            "outputs": [
                {
                    "argument": "out",
                    "kind": "positional",
                    "name": "output",
                    "target": None,
                }
            ],
        },
        "execution": {
            "architecture_only": False,
            "backend": {"name": "eager"},
            "device": "cpu",
            "graph_options": {},
            "kwargs": {"input": {"x": [1, 3, 32, 32]}},
            "training": False,
            "weights_materialized": True,
        },
        "range_constraints": {},
    }


def _capture_source():
    return {
        "architecture_only": False,
        "checkpoint_bytes": 1048576,
        "checkpoint_files": ["tiny_net.pt"],
        "identity": "huggingface/tiny-net",
        "meta_backend": {},
        "meta_model_metadata": True,
        "metadata": {"title": "Tiny Net: A Minimal Convolutional Network"},
        "revision": "abc123",
        "source": "huggingface",
        "task": "image-classification",
        "tensor_scope": "all",
    }


def inventory_dict() -> dict:
    """One complete inventory entry (conv 16 filters 3x3 + bias, fc 4096x10 + bias)."""
    conv_weights = _parameter("weight", [16, 3, 3, 3], pid="p_conv_w")
    conv_bias = _parameter("bias", [16], pid="p_conv_b")
    fc_weights = _parameter("weight", [10, 4096], pid="p_fc_w")
    fc_bias = _parameter("bias", [10], pid="p_fc_b")

    entry = {
        "model_type": "convolutional",
        "name": "TinyNet",
        "parameter_in_order_files": [
            {
                "layer_name": "features.0",
                "layer_type": "Conv2d",
                "parameter_name": "weight",
                "type": "trained",
            }
        ],
        "trained_parameter_in_order_files": [],
        "number_of_parameters": 432 + 40970,
        "db_data": {
            "name": "TinyNet",
            "library": "pytorch",
            "network": [
                _module("features.0", "Conv2d", [conv_weights, conv_bias],
                        {"kernel_size": [3, 3], "in_channels": 3, "out_channels": 16}),
                _module("relu", "ReLU", []),
                _module("pool", "MaxPool2d", []),
                _module("classifier.4", "Linear", [fc_weights, fc_bias],
                        {"in_features": 4096, "out_features": 10}),
            ],
            "graph": _graph(),
            "graphs": {"fx_trace": _graph()},
            "descriptors": [],
            "capture_completed": {"fx_trace": True},
            "capture_errors": {},
            "capture_source": _capture_source(),
            "buffers": [
                {"dtype": "torch.float32", "name": "running_mean", "shape": [16]},
            ],
            "parameter_count_known": True,
        },
    }
    return {"tinynet": entry}


def make_ontology():
    """Fresh in-memory copy of the base Annett-o schema with inventory properties."""
    world = World()
    onto = world.get_ontology(BASE_SCHEMA).load()
    initialize_annetto(onto, None)
    return onto


def _names(cls):
    return {instance.name for instance in (get_class_instances(cls) or [])}


def _value(instance, property_name):
    """Read a data property value, unwrapping owlready2's list representation."""
    raw = getattr(instance, property_name, None)
    if isinstance(raw, list):
        return raw[0] if len(raw) == 1 else raw
    return raw


class TestInventoryValidation(unittest.TestCase):
    """Loading & validation of the inventory JSON against the schema mirror."""

    def test_fixture_validates_against_pydantic_and_json_schema(self):
        data = inventory_dict()
        self.assertTrue(looks_like_inventory(data))
        inventory = validate_inventory(data)
        self.assertIsInstance(inventory["tinynet"], InventoryEntry)
        self.assertEqual(inventory["tinynet"].model_type, "convolutional")
        # the shipped JSON Schema must accept the fixture too
        validate_against_json_schema(data)

    def test_load_inventory_from_file_and_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "networks_inventory.json")
            with open(path, "w") as handle:
                json.dump(inventory_dict(), handle)
            for loaded in (
                load_inventory(path),
                load_inventory(tmp),
            ):
                self.assertEqual(list(loaded), ["tinynet"])
                self.assertEqual(loaded["tinynet"].db_data.library, "pytorch")

    def test_rejects_non_inventory_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "docs.json")
            with open(path, "w") as handle:
                json.dump([{"page_content": "hi", "metadata": {}}], handle)
            with self.assertRaises(ValueError):
                load_inventory(path)

    def test_extra_keys_rejected(self):
        data = inventory_dict()
        data["tinynet"]["db_data"]["unexpected"] = 1
        with self.assertRaises(Exception):
            validate_inventory(data)


class TestInventoryAdapter(unittest.TestCase):
    """Inventory -> legacy parsed-code node adaptation."""

    def setUp(self):
        self.entry = validate_inventory(inventory_dict())["tinynet"]
        self.parsed = to_parsed_code(self.entry)[0]

    def test_name_helpers(self):
        self.assertEqual(readable_target("aten.convolution"), "Convolution")
        self.assertEqual(normalize_type("conv2d"), "Conv2d")

    def test_layer_hints_avoid_activation_false_positive(self):
        # 'Linear' is in check_actfunc(); the hint must keep it a real layer
        self.assertEqual(layer_hint_for("Linear"), "FullyConnectedLayer")
        self.assertEqual(layer_hint_for("Conv2d"), "ConvolutionLayer")
        self.assertEqual(layer_hint_for("MaxPool2d"), "PoolingLayer")
        self.assertIsNone(layer_hint_for("ReLU"))

    def test_layer_nodes_produced_and_plumbing_bridged(self):
        # pruning is opt-in: only prune_plumbing=True drops the 'view' plumbing
        # node and bridges the layer chain over it
        pruned = to_parsed_code(self.entry, prune_plumbing=True)[0]["graph"]["node"]
        names = [node["name"] for node in pruned]
        # 'view' is plumbing (bridged); flatten is a real annett-o FlattenLayer
        self.assertEqual(names, ["conv1", "relu1", "pool1", "flatten1", "fc1"])
        by_name = {node["name"]: node for node in pruned}
        self.assertEqual(by_name["conv1"]["input"], [])
        self.assertEqual(by_name["conv1"]["output"], ["relu1"])
        self.assertEqual(by_name["flatten1"]["input"], ["pool1"])
        self.assertEqual(by_name["flatten1"]["layer_hint"], "FlattenLayer")
        self.assertEqual(by_name["fc1"]["input"], ["flatten1"])  # bridged over 'view'

    def test_default_keeps_plumbing_ops_like_fx_and_onnx(self):
        # default (no pruning) keeps the 'view' op as a node, matching the graphs
        # emitted by utils/pytorch_extractor.py and utils/onnx_extractor.py
        names = [node["name"] for node in self.parsed["graph"]["node"]]
        self.assertIn("view", names)
        by_name = {node["name"]: node for node in self.parsed["graph"]["node"]}
        self.assertEqual(by_name["conv1"]["input"], ["view"])
        self.assertEqual(by_name["view"]["op_type"], "View")

    def test_op_namespace_and_overload_stripped(self):
        self.assertEqual(readable_target("aten.flatten.using_ints"), "Flatten")
        self.assertEqual(readable_target("torch.nn.functional.relu"), "Relu")
        self.assertEqual(readable_target("features.0"), "Features.0")

    def test_parameter_counts(self):
        by_name = {node["name"]: node for node in self.parsed["graph"]["node"]}
        self.assertEqual(by_name["conv1"]["num_params"], 16 * 3 * 3 * 3 + 16)
        self.assertEqual(by_name["fc1"]["num_params"], 10 * 4096 + 10)
        self.assertEqual(
            self.parsed["total_num_params"], by_name["conv1"]["num_params"]
            + by_name["fc1"]["num_params"]
        )
        self.assertEqual(entry_parameter_count(self.entry), 432 + 40970)

    def test_layer_hints_and_capture_metadata_present(self):
        by_name = {node["name"]: node for node in self.parsed["graph"]["node"]}
        self.assertEqual(by_name["conv1"]["layer_hint"], "ConvolutionLayer")
        self.assertEqual(by_name["fc1"]["layer_hint"], "FullyConnectedLayer")
        self.assertIsNone(by_name["relu1"]["layer_hint"])
        self.assertEqual(by_name["conv1"]["target"], "features.0")
        self.assertEqual(by_name["conv1"]["dtypes"], ["torch.float32"])
        self.assertEqual(by_name["conv1"]["parameter_names"], ["weight", "bias"])

    def test_graph_signature_and_execution_pass_through(self):
        self.assertEqual(self.parsed["graph_signature"]["inputs"][0]["name"], "x")
        self.assertEqual(self.parsed["execution"]["device"], "cpu")
        self.assertEqual(self.parsed["torch_version"], "2.5.1")

    def test_duplicate_capture_key_not_imported_twice(self):
        # graph and graphs share a capture_key -> a single parsed document
        self.assertEqual(len(to_parsed_code(self.entry)), 1)

    def test_module_chain_fallback_without_graph(self):
        data = inventory_dict()
        data["tinynet"]["db_data"]["graph"] = None
        data["tinynet"]["db_data"]["graphs"] = {}
        entry = validate_inventory(data)["tinynet"]
        parsed = to_parsed_code(entry)[0]
        self.assertEqual(
            [node["name"] for node in parsed["graph"]["node"]],
            ["features.0", "relu", "pool", "classifier.4"],
        )
        self.assertEqual(parsed["graph"]["node"][1]["input"], ["features.0"])

    def test_module_summary(self):
        summary = module_param_summary(self.entry.db_data)
        self.assertEqual(summary["features.0"]["count"], 16 * 3 * 3 * 3 + 16)
        self.assertTrue(summary["classifier.4"]["trainable"])

    def test_graph_adapter_is_pure(self):
        result = graph_to_parsed_code(self.entry.db_data.graph, self.entry.db_data)
        self.assertIn("node", result["graph"])


class TestInventoryOntologyPopulation(unittest.TestCase):
    """End-to-end: inventory JSON -> annett-o individuals (offline)."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.ontology = make_ontology()
        self.output = os.path.join(self.tmpdir.name, "inventory.owl")

    def tearDown(self):
        self.tmpdir.cleanup()

    def _populate(self):
        with tempfile.TemporaryDirectory() as data_dir:
            path = os.path.join(data_dir, "networks_inventory.json")
            with open(path, "w") as handle:
                json.dump(inventory_dict(), handle)
            populate_ontology_from_inventory(
                inventory=path,
                ontology=self.ontology,
                ontology_output_filepath=self.output,
                use_decision_model=False,
            )

    def test_ann_configuration_and_network_created(self):
        self._populate()
        instance = f"{HASH}_tinynet"
        network = f"{HASH}_tinynet-fx-trace"
        self.assertIn(instance, _names(self.ontology.ANNConfiguration))
        self.assertIn(NETWORK, _names(self.ontology.Network))
        ann = getattr(self.ontology, instance)
        self.assertEqual({n.name for n in ann.hasNetwork}, {NETWORK})

    def test_layers_use_existing_subclasses(self):
        self._populate()
        # NOTE: in the base annett-o schema ConvolutionLayer/FullyConnectedLayer
        # are themselves subclasses of ActivationLayer, so instance sets there
        # overlap by design. The meaningful check is that Linear became a
        # FullyConnectedLayer (weights-bearing) and NOT an ActivationFunction.
        self.assertEqual(
            _names(self.ontology.ConvolutionLayer), {f"{HASH}_conv1"}
        )
        self.assertEqual(
            _names(self.ontology.FullyConnectedLayer), {f"{HASH}_fc1"}
        )
        self.assertEqual(_names(self.ontology.PoolingLayer), {f"{HASH}_pool1"})
        relu_subclass = getattr(self.ontology, "ReLU", None)
        self.assertIsNotNone(relu_subclass)
        self.assertEqual(_names(relu_subclass), {f"{HASH}_relu1"})
        # only the ReLU is an ActivationFunction individual
        self.assertEqual(
            _names(self.ontology.ActivationFunction),
            {f"{HASH}_relu1"},
        )

    def test_layer_chain_and_activation_linkage(self):
        self._populate()
        conv = getattr(self.ontology, f"{HASH}_conv1")
        pool = getattr(self.ontology, f"{HASH}_pool1")
        flatten = getattr(self.ontology, f"{HASH}_flatten1")
        fc = getattr(self.ontology, f"{HASH}_fc1")
        self.assertEqual({l.name for l in conv.hasActivationFunction}, {f"{HASH}_relu1"})
        self.assertEqual({l.name for l in conv.nextLayer}, {f"{HASH}_pool1"})
        self.assertEqual({l.name for l in pool.previousLayer}, {f"{HASH}_conv1"})
        self.assertEqual({l.name for l in pool.nextLayer}, {f"{HASH}_flatten1"})
        self.assertEqual({l.name for l in flatten.previousLayer}, {f"{HASH}_pool1"})
        self.assertEqual({l.name for l in fc.previousLayer}, {f"{HASH}_flatten1"})
        self.assertEqual(
            _names(self.ontology.FlattenLayer), {f"{HASH}_flatten1"}
        )

    def test_input_and_output_layers_linked(self):
        self._populate()
        network = getattr(self.ontology, NETWORK)
        self.assertEqual({l.name for l in network.hasInputLayer}, {f"{HASH}_x"})
        self.assertEqual(
            {l.name for l in network.hasOutputLayer}, {f"{HASH}_output"}
        )

    def test_capture_metadata_data_properties(self):
        self._populate()
        network = getattr(self.ontology, NETWORK)
        self.assertEqual(_value(network, "modelLibrary"), "pytorch")
        self.assertEqual(_value(network, "modelType"), "convolutional")
        self.assertEqual(_value(network, "torchVersion"), "2.5.1")
        self.assertEqual(_value(network, "captureKey"), "fx_trace")
        self.assertEqual(_value(network, "graphType"), "exported_program")
        self.assertEqual(_value(network, "captureDevice"), "cpu")
        self.assertEqual(_value(network, "numModules"), 4)
        self.assertEqual(_value(network, "numBuffers"), 1)
        self.assertEqual(_value(network, "checkpointBytes"), 1048576)
        self.assertTrue(_value(network, "weightsMaterialized"))
        self.assertFalse(_value(network, "architectureOnly"))
        self.assertEqual(_value(network, "total_network_params"), 432 + 40970)

    def test_layer_parameter_data_properties(self):
        self._populate()
        conv = getattr(self.ontology, f"{HASH}_conv1")
        self.assertEqual(_value(conv, "layerParamCount"), 16 * 3 * 3 * 3 + 16)
        self.assertEqual(_value(conv, "layerParameterNames"), "weight,bias")
        self.assertEqual(_value(conv, "layerDtype"), "torch.float32")
        self.assertEqual(_value(conv, "layerTarget"), "features.0")
        self.assertEqual(_value(conv, "layerFxType"), "call_module")
        # input shape found through the bridged 'view' node -> the graph input x
        self.assertEqual(json.loads(_value(conv, "layerInputShape")), [1, 3, 32, 32])
        self.assertEqual(json.loads(_value(conv, "layerOutputShape")), [1, 16, 32, 32])

    def test_paper_title_attached_from_capture_metadata(self):
        self._populate()
        ann = getattr(self.ontology, ANN)
        self.assertEqual(
            _value(ann, "hasTitle"), "Tiny Net: A Minimal Convolutional Network"
        )

    def test_ontology_saved_to_disk(self):
        self._populate()
        self.assertTrue(os.path.exists(self.output))
        self.assertGreater(os.path.getsize(self.output), 0)

    def test_entry_filter_by_name(self):
        """ann_name restricts the import to the matching inventory entry."""
        data = inventory_dict()
        data["othernet"] = dict(data["tinynet"], name="OtherNet")
        with tempfile.TemporaryDirectory() as data_dir:
            path = os.path.join(data_dir, "networks_inventory.json")
            with open(path, "w") as handle:
                json.dump(data, handle)
            populate_ontology_from_inventory(
                inventory=path,
                ontology=self.ontology,
                ontology_output_filepath=self.output,
                ann_name="tinynet",
                use_decision_model=False,
            )
        # ann_name="tinynet" -> md5("tinynet") hash prefix, not HASH
        tinynet_hash = _prefix("tinynet")
        self.assertIn(f"{tinynet_hash}_tinynet-fx_trace", _names(self.ontology.Network))
        self.assertNotIn(
            f"{tinynet_hash}_othernet-fx_trace", _names(self.ontology.Network)
        )


class TestInventoryAutoDetection(unittest.TestCase):
    """OntologyProcessor discovers an inventory JSON inside ann_path."""

    def test_inventory_in_ann_path_preempts_code_docs(self):
        with tempfile.TemporaryDirectory() as ann_path:
            with open(os.path.join(ann_path, "networks_inventory.json"), "w") as handle:
                json.dump(inventory_dict(), handle)
            onto = make_ontology()
            output = os.path.join(ann_path, "out.owl")
            processor = OntologyProcessor(
                ann_path=ann_path,
                ann_config_name="",
                ontology=onto,
                ontology_output_filepath=output,
                use_llm_generation=False,
                use_decision_model=False,
            )
            processor.run(ann_path)  # no *code_*.json needed
            self.assertIn(NETWORK, _names(onto.Network))
            self.assertTrue(processor.inventory)


class TestInventoryEntryMatching(unittest.TestCase):
    """The UI name is matched loosely, so a partial architecture name still imports."""

    KEY = "huggingface_CIDAS_clipseg-rd64-refined_c5c0d0ecd92e18fe"

    def setUp(self):
        data = inventory_dict()
        data[self.KEY] = dict(data["tinynet"], name="CIDAS/clipseg-rd64-refined")
        self.inventory = validate_inventory(data)

    def test_empty_name_imports_every_entry(self):
        keys = [key for key, _ in _select_inventory_entries(self.inventory, "")]
        self.assertEqual(sorted(keys), sorted(["tinynet", self.KEY]))

    def test_exact_key_still_selects_only_that_entry(self):
        selected = _select_inventory_entries(self.inventory, "tinynet")
        self.assertEqual([key for key, _ in selected], ["tinynet"])

    def test_substring_of_capture_id_key_matches(self):
        # what the front end sends for a clipseg upload
        selected = _select_inventory_entries(self.inventory, "clipseg")
        self.assertEqual([key for key, _ in selected], [self.KEY])

    def test_ranking_of_exact_substring_and_none(self):
        self.assertEqual(_entry_match_rank("tinynet", "tinynet", "TinyNet"), MATCH_EXACT)
        self.assertEqual(
            _entry_match_rank("tiny", "unused-key", "TinyNet"), MATCH_SUBSTRING
        )
        self.assertEqual(
            _entry_match_rank("totally-different", "tinynet", "TinyNet"), MATCH_NONE
        )

    def test_unrelated_name_imports_all_instead_of_nothing(self):
        keys = [key for key, _ in _select_inventory_entries(self.inventory, "zzzzzz")]
        self.assertEqual(sorted(keys), sorted(["tinynet", self.KEY]))

    def test_partial_name_populates_layers_through_entrypoint(self):
        """Regression: 'clipseg' must not silently produce an empty ontology."""
        data = inventory_dict()
        data[self.KEY] = dict(data["tinynet"], name="CIDAS/clipseg-rd64-refined")
        onto = make_ontology()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "networks_inventory.json")
            with open(path, "w") as handle:
                json.dump(data, handle)
            populate_ontology_from_inventory(
                inventory=path,
                ontology=onto,
                ontology_output_filepath=os.path.join(tmp, "out.owl"),
                ann_name="clipseg",
                use_decision_model=False,
            )
        ann_names = _names(onto.ANNConfiguration)
        self.assertEqual(len(ann_names), 1, ann_names)
        self.assertTrue(next(iter(ann_names)).startswith(_prefix("clipseg")))
        self.assertTrue(_names(onto.Layer), "substring match produced no layers")


class TestInventoryDeletion(unittest.TestCase):
    """Folder-name based cleanup has to find hash-prefixed inventory individuals."""

    def test_hash_prefix_matches_the_population_prefix(self):
        self.assertEqual(ann_instance_hash("TinyNet"), _prefix("tinynet"))

    def test_instance_names_are_matched_by_prefix(self):
        instance = f"{_prefix('clipseg')}_huggingface-cidas-clipseg-rd64-refined"
        self.assertTrue(ann_config_matches(instance, "clipseg"))
        # legacy {hash}_{name} shape and exact individual names keep working
        self.assertTrue(ann_config_matches(f"{_prefix('alexnet')}_alexnet", "alexnet"))
        self.assertTrue(ann_config_matches("alexnet", "alexnet"))
        self.assertFalse(ann_config_matches(instance, "lenet"))

    def test_delete_removes_inventory_network_and_layers(self):
        ann_name = "tinynet"
        onto = make_ontology()
        with tempfile.TemporaryDirectory() as tmp:
            populate_ontology_from_inventory(
                inventory=inventory_dict(),
                ontology=onto,
                ontology_output_filepath=os.path.join(tmp, "out.owl"),
                ann_name=ann_name,
                use_decision_model=False,
            )
            prefix = _prefix(ann_name)
            self.assertIn(f"{prefix}_tinynet", _names(onto.ANNConfiguration))
            self.assertTrue(_names(onto.Layer))

            from utils.owl_utils import delete_ann_configuration

            # the front end only knows the folder name, which is the hash prefix source
            delete_ann_configuration(onto, ann_name)
            self.assertEqual(_names(onto.ANNConfiguration), set())
            self.assertEqual(_names(onto.Network), set())
            self.assertEqual(_names(onto.Layer), set())


class TestExportCaptureLayout(unittest.TestCase):
    """Real torch.export captures (HuggingFace style) invert the fx fields:
    the node *kind* lives in ``op`` and the aten target in ``type``, weights are
    lifted into ``placeholder`` nodes, and the graph signature lists every
    parameter/buffer as an input. Captures can also carry '/' in the entry key
    and a 64-char hash in ``capture_key``.
    """

    # a torch.export capture_key: 'graph:' + 64 hex chars
    CAPTURE_KEY = "graph:" + "8db0de00d507ab906ff4f41ba15f84642fabbbaf8bdd6ce77b975abb2d5e3119"

    @staticmethod
    def _node(name, kind, aten, input_nodes, users, shape=None, dtype="torch.float32", **extra):
        """One graph node in the torch.export field layout."""
        node = {
            "args": {},
            "buffer_refs": extra.pop("buffer_refs", []),
            "input": [],
            "input_nodes": input_nodes,
            "kwargs": {},
            "module_stack": {},
            "name": name,
            "op": kind,  # the fx kind lives in 'op' ...
            "parameter_refs": extra.pop("parameter_refs", []),
            "parameters": {},
            "target": extra.pop("target", f"aten.{aten}"),
            "tensor_metadata": None
            if shape is None
            else {
                "device": "meta",
                "dtype": dtype,
                "layout": "torch.strided",
                "requires_grad": False,
                "shape": shape,
                "stride": [1] * len(shape),
            },
            "type": aten,  # ... and the aten target in 'type'
            "users": users,
        }
        if extra.get("original_target") is not None:
            node["original_target"] = extra.pop("original_target")
        else:
            extra.pop("original_target", None)
        input_kind = extra.pop("input_kind", None)
        if input_kind is not None:
            node["input_kind"] = input_kind
        node.update(extra)
        return node

    @classmethod
    def _entry(cls) -> dict:
        """A miniature DistilBERT: embedding -> (int mask bookkeeping) -> q_lin -> gelu."""
        q_weight = _parameter("weight", [768, 768], pid="p_q_weight")
        q_bias = _parameter("bias", [768], pid="p_q_bias")
        emb_weight = _parameter("weight", [30522, 768], pid="p_e_weight")

        nodes = [
            cls._node("input_ids", "placeholder", "input_ids", [], ["embedding"],
                      shape=[1, 16], dtype="torch.int64", input_kind="USER_INPUT",
                      target="input_ids"),
            # lifted weights: placeholders, never layers, never InputLayers
            cls._node("p_emb_weight", "placeholder", "p_emb_weight", [], ["embedding"],
                      shape=[30522, 768], input_kind="PARAMETER",
                      parameter_refs=["embeddings.word_embeddings.weight"], target="p_emb_weight"),
            cls._node("p_q_weight", "placeholder", "p_q_weight", [], ["q_lin"],
                      shape=[768, 768], input_kind="PARAMETER",
                      parameter_refs=["layer.attention.q_lin.weight"], target="p_q_weight"),
            cls._node("p_q_bias", "placeholder", "p_q_bias", [], ["q_lin"],
                      shape=[768], input_kind="PARAMETER",
                      parameter_refs=["layer.attention.q_lin.bias"], target="p_q_bias"),
            cls._node("embedding", "call_function", "embedding.default",
                      ["input_ids", "p_emb_weight"], ["q_lin"], shape=[1, 16, 768]),
            # index/mask bookkeeping: int64 operands -> bridged, not a layer
            cls._node("add_mask", "call_function", "add.Tensor", ["input_ids"], ["q_lin"],
                      shape=[1, 16], dtype="torch.int64"),
            cls._node("q_lin", "call_function", "linear.default",
                      ["embedding", "p_q_weight", "p_q_bias"], ["gelu"], shape=[1, 16, 768]),
            cls._node("gelu", "call_function", "gelu.default", ["q_lin"], ["out"],
                      shape=[1, 16, 768]),
            cls._node("out", "output", "output", ["gelu"], []),
        ]
        graph = {
            "model": "MiniBert",
            "library": "torch",
            "graph_type": "torch_export",
            "torch_version": "2.11.0",
            "capture_key": cls.CAPTURE_KEY,
            "nodes": nodes,
            "graph_signature": {
                "inputs": [
                    {"argument": "TensorArgument(name='p_emb_weight')", "kind": "PARAMETER",
                     "name": "p_emb_weight", "target": "embeddings.word_embeddings.weight"},
                    {"argument": "TensorArgument(name='input_ids')", "kind": "USER_INPUT",
                     "name": "input_ids", "target": None},
                ],
                "outputs": [
                    {"argument": "TensorArgument(name='gelu')", "kind": "USER_OUTPUT",
                     "name": "gelu", "target": None},
                ],
            },
            "execution": {
                "architecture_only": True,
                "backend": {},
                "device": "meta",
                "graph_options": {},
                "kwargs": {},
                "training": False,
                "weights_materialized": False,
            },
            "range_constraints": {},
        }
        return {
            "model_type": "unknown",
            "name": "MiniBert",
            "parameter_in_order_files": [],
            "trained_parameter_in_order_files": [],
            "number_of_parameters": 768 * 768 + 768 + 30522 * 768,
            "db_data": {
                "name": "MiniBert",
                "library": "torch",
                "network": [
                    _module("", "MiniBert", []),
                    _module("embeddings.word_embeddings", "Embedding", [emb_weight]),
                    _module("layer.attention.q_lin", "Linear", [q_weight, q_bias]),
                    _module("ffn.activation", "GELUActivation", []),
                ],
                "graph": graph,
                "graphs": {"torch_export": graph},
                "descriptors": [],
                "capture_completed": {"torch_export": True},
                "capture_errors": {},
                "capture_source": dict(
                    _capture_source(), architecture_only=True, task="text-classification"
                ),
                "buffers": [],
                "parameter_count_known": True,
            },
        }

    def setUp(self):
        # a HuggingFace repo-style key contains '/'
        self.inventory = validate_inventory({"org/mini-bert": self._entry()})
        self.entry = self.inventory["org/mini-bert"]
        self.parsed = to_parsed_code(self.entry)[0]
        # the export-layout tests below assert the opt-in pruning behaviour
        self.pruned = to_parsed_code(self.entry, prune_plumbing=True)[0]

    def test_entry_key_and_capture_key_validate(self):
        self.assertEqual(
            self.entry.db_data.graph.capture_key, self.CAPTURE_KEY
        )
        self.assertEqual(len(to_parsed_code(self.entry)), 1)  # graphs[] deduped

    def test_aten_ops_become_layers_via_lifted_parameters(self):
        by_name = {node["name"]: node for node in self.parsed["graph"]["node"]}
        # 'aten.linear.default' has no module target, but its parameter
        # placeholders identify the owning 'q_lin' module
        self.assertEqual(by_name["q_lin"]["op_type"], "Linear")
        self.assertEqual(by_name["q_lin"]["layer_hint"], "FullyConnectedLayer")
        self.assertEqual(by_name["q_lin"]["module_name"], "layer.attention.q_lin")
        self.assertEqual(by_name["q_lin"]["num_params"], 768 * 768 + 768)
        self.assertEqual(
            by_name["q_lin"]["parameter_paths"],
            ["layer.attention.q_lin.weight", "layer.attention.q_lin.bias"],
        )
        self.assertEqual(by_name["embedding"]["layer_hint"], "EmbeddingLayer")
        self.assertEqual(by_name["gelu"]["op_type"], "Gelu")
        self.assertIsNone(by_name["gelu"]["layer_hint"])  # activation, not a hint
        self.assertEqual(
            self.parsed["total_num_params"], 768 * 768 + 768 + 30522 * 768
        )

    def test_integer_bookkeeping_ops_are_bridged_not_kept(self):
        # only when pruning is opted into: the int64 'add_mask' op is dropped and
        # the chain stays connected across it
        names = [node["name"] for node in self.pruned["graph"]["node"]]
        self.assertNotIn("add_mask", names)  # int64 operands
        by_name = {node["name"]: node for node in self.pruned["graph"]["node"]}
        # the chain stays connected across the dropped node
        self.assertEqual(by_name["q_lin"]["input"], ["embedding"])

    def test_default_keeps_integer_bookkeeping_ops(self):
        # default (no pruning) keeps the int64 mask-add as a node, like the fx /
        # ONNX extractors keep every graph op
        names = [node["name"] for node in self.parsed["graph"]["node"]]
        self.assertIn("add_mask", names)
        by_name = {node["name"]: node for node in self.parsed["graph"]["node"]}
        self.assertEqual(by_name["q_lin"]["input"], ["embedding", "add_mask"])

    def test_signature_inputs_exclude_lifted_parameters(self):
        inputs = self.pruned["graph_signature"]["inputs"]
        self.assertEqual([arg["name"] for arg in inputs], ["input_ids"])
        self.assertEqual(inputs[0]["shape"], [1, 16])
        # under pruning, only the genuine float consumer is linked; the dropped
        # int64 mask-add is a computation, not plumbing, so it is not bridged
        self.assertEqual(inputs[0]["feeds"], ["embedding"])

    def test_capture_key_suffix_is_name_safe(self):
        suffix = self.parsed["capture_key_short"]
        self.assertEqual(len(suffix), 16)
        self.assertTrue(suffix.isalnum())

    def test_layer_input_shape_ignores_weight_shapes(self):
        by_name = {node["name"]: node for node in self.parsed["graph"]["node"]}
        self.assertEqual(by_name["q_lin"]["input_shape"], [1, 16, 768])
        self.assertEqual(by_name["q_lin"]["output_shape"], [1, 16, 768])

    def test_ontology_names_are_iri_safe_and_io_connected(self):
        onto = make_ontology()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "minibert_inventory.json")
            with open(path, "w") as handle:
                json.dump({"org/mini-bert": self._entry()}, handle)
            populate_ontology_from_inventory(
                inventory=path,
                ontology=onto,
                ontology_output_filepath=os.path.join(tmp, "out.owl"),
                ann_name="",
                use_decision_model=False,
                prune_plumbing=True,
            )
        network_names = _names(onto.Network)
        self.assertEqual(len(network_names), 1)
        name = next(iter(network_names))
        # '/' from the key and ':'/hash from the capture_key must not survive
        self.assertTrue(all(ch.isalnum() or ch in "-_." for ch in name), name)
        self.assertIn("8db0de00d507ab90", name)

        networks = get_class_instances(onto.Network)
        network = networks[0]
        self.assertEqual({i.name for i in network.hasInputLayer}, {f"{HASH}_input_ids"})
        # activations hang off their feeding layer instead of being hasLayer members
        self.assertEqual(
            {layer.name for layer in network.hasLayer},
            {f"{HASH}_embedding", f"{HASH}_q_lin"},
        )
        by_name = {i.name: i for i in onto.individuals()}
        q_lin = by_name[f"{HASH}_q_lin"]
        embedding = by_name[f"{HASH}_embedding"]
        self.assertEqual({p.name for p in q_lin.previousLayer}, {embedding.name})
        # the graph signature output names an existing activation: it gains
        # OutputLayer instead of a duplicate individual being created
        output_layers = {i.name for i in network.hasOutputLayer}
        self.assertEqual(output_layers, {f"{HASH}_gelu"})
        self.assertNotIn(f"{HASH}_gelu", {layer.name for layer in network.hasLayer})
        gelu = by_name[f"{HASH}_gelu"]
        self.assertTrue(isinstance(gelu, onto.OutputLayer))
        self.assertEqual({a.name for a in q_lin.hasActivationFunction}, {gelu.name})
        # the input layer feeds only the genuine first consumer, via a single
        # edge (nextLayer/previousLayer are inverse - never write both ways)
        input_layer = by_name[f"{HASH}_input_ids"]
        self.assertEqual({n.name for n in input_layer.nextLayer}, {embedding.name})
        self.assertEqual(len(input_layer.nextLayer), 1)
        self.assertEqual(_value(network, "modelLibrary"), "torch")
        self.assertEqual(_value(network, "captureDevice"), "meta")
        self.assertTrue(_value(network, "architectureOnly"))
        self.assertFalse(_value(network, "weightsMaterialized"))
        self.assertEqual(_value(network, "total_network_params"), 768 * 768 + 768 + 30522 * 768)


if __name__ == "__main__":
    unittest.main()
