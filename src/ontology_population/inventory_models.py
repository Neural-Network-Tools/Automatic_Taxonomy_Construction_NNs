"""Pydantic mirror of the "Neural Network Inventory" JSON Schema + ontology adapter.

The adapter converts an inventory entry into the legacy parsed-code node format
already understood by :class:`OntologyProcessor` (see ``utils/pytorch_extractor.py``)::

    {"total_num_params": int, "graph": {"node": [{"name", "op_type", "input",
                                                 "output", "num_params", ...}]}}

Layer topology comes from ``db_data.graph`` / ``db_data.graphs`` (torch.export /
fx nodes); layer types and parameters come from ``db_data.network`` (modules).
Capture, execution and buffer metadata are summarised for Network-/Layer-level
data properties instead of being modelled as new ontology classes.

This module is pure python/pydantic - it never imports owlready2.
"""

from __future__ import annotations

import glob
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field

from utils.known_layer_types import check_actfunc, check_norm, check_pooling
from utils.logger_util import get_logger

logger = get_logger("inventory_models")

SCHEMA_PATH = os.path.join(os.path.dirname(__file__), "nn_inventory_schema.json")

# fx / export node kinds that can become annett-o layers
LAYER_OPS = ("call_module", "call_function", "call_method")

# readable layer type -> existing annett-o Layer subclass. Without this the
# fuzzy matcher mislabels e.g. "Linear" as an activation function, because
# "Linear" is itself an entry of check_actfunc().
ONTOLOGY_TYPE_MAP: Dict[str, str] = {
    "Linear": "FullyConnectedLayer",
    "Bilinear": "FullyConnectedLayer",
    "Identity": "FullyConnectedLayer",
    "Conv1d": "ConvolutionLayer",
    "Conv2d": "ConvolutionLayer",
    "Conv3d": "ConvolutionLayer",
    "ConvTranspose1d": "DeconvolutionLayer",
    "ConvTranspose2d": "DeconvolutionLayer",
    "ConvTranspose3d": "DeconvolutionLayer",
    "Conv": "ConvolutionLayer",
    "Convolution": "ConvolutionLayer",
    "MaxPool": "PoolingLayer",
    "AvgPool": "PoolingLayer",
    "AdaptiveAvgPool": "PoolingLayer",
    "AdaptiveMaxPool": "PoolingLayer",
    "Pool": "PoolingLayer",
    "BatchNorm": "BatchNormLayer",
    "BatchNormalization": "BatchNormLayer",
    "LayerNorm": "BatchNormLayer",
    "GroupNorm": "BatchNormLayer",
    "InstanceNorm": "BatchNormLayer",
    "Dropout": "DropoutLayer",
    "Flatten": "FlattenLayer",
    "Upsample": "UpscaleLayer",
    "Interpolate": "UpscaleLayer",
    "Cat": "ConcatLayer",
    "Concat": "ConcatLayer",
    "Add": "SumLayer",
    "Mul": "MultiplyLayer",
    "Clone": "CloneLayer",
    "Split": "SplitLayer",
    "Embedding": "EmbeddingLayer",
    "Matmul": "MatrixMultiplyLayer",
    "MatMul": "MatrixMultiplyLayer",
    "Gather": "GatherLayer",
    "LSTM": "LSTMLayer",
    "GRU": "GRULayer",
}

# aten/fx ops that carry no annett-o layer semantics. They are dropped as
# individuals, but their edges are bridged so the layer chain stays connected.
# This covers shape/mask bookkeeping in exported transformer graphs: the
# attention-mask preparation sub-graph of a torch.export capture is large and
# would otherwise flood the ontology with meaningless layers.
SKIPPED_OPS = {
    "view",
    "reshape",
    "permute",
    "transpose",
    "contiguous",
    "t",
    "squeeze",
    "unsqueeze",
    "detach",
    "alias",
    "getitem",
    "getattr",
    "output",
    "symint",
    "symfloat",
    "symbool",
    "tensor",
    "arange",
    "full",
    "full_like",
    "empty",
    "empty_like",
    "ones",
    "new_ones",
    "zeros",
    "zeros_like",
    "size",
    "len",
    "to",
    "type_as",
    "expand",
    "expand_as",
    "repeat",
    "slice",
    "narrow",
    "select",
    "index",
    "index_put",
    "where",
    "masked_fill",
    "clamp",
    "ge",
    "le",
    "gt",
    "lt",
    "eq",
    "ne",
    "and",
    "or",
    "bitwise_and",
    "bitwise_or",
    "cumsum",
    "sub",
    "neg",
    "pow",
    "reciprocal",
    "rsqrt",
    "sqrt",
    "div",
    "flip",
    "pad",
    "constant_pad_nd",
    "_assert_tensor_metadata",
    "_foreach_add",
    "noop",
}

# Ops that carry no tensor dataflow at all (graph validation / symbolic helpers).
# They are dropped in *both* modes: keeping them would only produce meaningless
# layer individuals with no inputs and no outputs. Every other entry of
# SKIPPED_OPS is dropped solely when plumbing pruning is enabled - see
# classify_node(prune_plumbing=...).
ALWAYS_SKIPPED_OPS = {
    "_assert_tensor_metadata",
    "noop",
    "symint",
    "symfloat",
    "symbool",
    # tuple-unpacking / attribute helpers: no tensor dataflow of their own
    "getitem",
    "getattr",
}

# fx node kinds. Real torch.export captures store the kind in a graph node's
# ``op`` field and the aten target in ``type`` (op='call_function',
# type='linear.default'), while older fx dumps put the kind in ``type``.
# node_kind() accepts either order.
FX_KINDS = (
    "placeholder",
    "get_attr",
    "call_module",
    "call_function",
    "call_method",
    "output",
)

ACTIVATION_HINTS = {name.lower() for name in check_actfunc()}
KNOWN_LAYER_TYPES: Dict[str, List[str]] = {
    "activation": check_actfunc(),
    "pooling": check_pooling(),
    "norm": check_norm(),
}

# op namespaces stripped from an fx/aten target before deriving a layer type
OP_NAMESPACE_PREFIXES = (
    "torch.nn.functional.",
    "torch.nn.",
    "torchvision.ops.",
    "torch.core.",
    "torch.",
    "aten.",
    "operator.",
    "builtins.",
    "F.",
)


class _StrictModel(BaseModel):
    """Base model honouring ``additionalProperties: false`` from the JSON Schema."""

    model_config = ConfigDict(extra="forbid")


class ParameterReference(_StrictModel):
    layer_name: str
    layer_type: str
    parameter_name: str
    type: str


class Parameter(_StrictModel):
    dtype: str
    id: str
    name: str
    requires_grad: bool
    shape: List[int] = Field(default_factory=list)

    @property
    def numel(self) -> int:
        total = 1
        for dim in self.shape:
            total *= int(dim)
        return total


class Module(_StrictModel):
    name: str
    type: str
    parameters: List[Parameter] = Field(default_factory=list)
    attributes: Dict[str, Any] = Field(default_factory=dict)

    @property
    def param_count(self) -> int:
        return sum(parameter.numel for parameter in self.parameters)


class Buffer(_StrictModel):
    dtype: str
    name: str
    shape: List[int] = Field(default_factory=list)


class TensorMetadata(_StrictModel):
    device: str
    dtype: str
    layout: str
    requires_grad: bool
    shape: List[int] = Field(default_factory=list)
    stride: List[int] = Field(default_factory=list)


# torch.export stores one metadata record per node; nodes with several outputs
# (e.g. the 'wrap_with_set_grad_enabled' functional wrapper) store a *list* of
# them instead.
TensorMetadataField = Union[TensorMetadata, List[TensorMetadata]]


class GraphNode(_StrictModel):
    name: str
    type: str  # fx node kind: placeholder | get_attr | call_module | call_function | ...
    op: str
    target: str
    parameters: Dict[str, Any] = Field(default_factory=dict)
    module_stack: Dict[str, Any] = Field(default_factory=dict)
    input: List[Any] = Field(default_factory=list)
    input_nodes: List[str] = Field(default_factory=list)
    users: List[str] = Field(default_factory=list)
    args: Dict[str, Any] = Field(default_factory=dict)
    kwargs: Dict[str, Any] = Field(default_factory=dict)
    tensor_metadata: Optional[TensorMetadataField] = None
    # optional keys
    parameter_refs: List[str] = Field(default_factory=list)
    buffer_refs: List[str] = Field(default_factory=list)
    input_kind: Optional[str] = None
    original_target: Optional[str] = None


class SignatureArgument(_StrictModel):
    argument: str
    kind: str
    name: str
    target: Optional[str] = None


class GraphSignature(_StrictModel):
    inputs: List[SignatureArgument] = Field(default_factory=list)
    outputs: List[SignatureArgument] = Field(default_factory=list)


class Execution(_StrictModel):
    """torch.export execution record.

    Capture backends vary: a meta/architecture export omits
    ``architecture_only`` / ``weights_materialized`` and the ``backend`` /
    ``graph_options`` dicts, and adds its own provenance keys (``export_adapter``
    and friends), so those are optional and extra keys are tolerated.
    """

    model_config = ConfigDict(extra="allow")

    architecture_only: Optional[bool] = None
    backend: Dict[str, Any] = Field(default_factory=dict)
    device: str
    graph_options: Dict[str, Any] = Field(default_factory=dict)
    kwargs: Dict[str, Any] = Field(default_factory=dict)
    training: bool
    weights_materialized: Optional[bool] = None


class Graph(_StrictModel):
    model: str
    library: str
    graph_type: str
    torch_version: str
    capture_key: str
    nodes: List[GraphNode] = Field(default_factory=list)
    graph_signature: Optional[GraphSignature] = None
    execution: Optional[Execution] = None
    range_constraints: Dict[str, Any] = Field(default_factory=dict)


class CaptureSource(_StrictModel):
    """Provenance of a capture.

    HF-model-source captures omit ``architecture_only`` / ``meta_backend`` /
    ``meta_model_metadata`` and may add keys such as ``loaded_model_metadata``,
    so those are optional and extra keys are tolerated.
    """

    model_config = ConfigDict(extra="allow")

    architecture_only: Optional[bool] = None
    checkpoint_bytes: int
    checkpoint_files: List[str] = Field(default_factory=list)
    identity: str
    meta_backend: Dict[str, Any] = Field(default_factory=dict)
    meta_model_metadata: Optional[bool] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    revision: str
    source: str
    task: str
    tensor_scope: str


class DatabaseData(_StrictModel):
    name: str
    library: str
    network: List[Module] = Field(default_factory=list)
    graph: Optional[Graph] = None
    graphs: Dict[str, Graph] = Field(default_factory=dict)
    descriptors: List[Any] = Field(default_factory=list)
    # capture targets map to a bool or a stats object ({'tensor_count': N}),
    # depending on the capture backend
    capture_completed: Dict[str, Any] = Field(default_factory=dict)
    capture_errors: Dict[str, Any] = Field(default_factory=dict)
    capture_source: Optional[CaptureSource] = None
    buffers: List[Buffer] = Field(default_factory=list)
    parameter_count_known: bool = False


class InventoryEntry(_StrictModel):
    model_type: str
    name: str
    parameter_in_order_files: List[ParameterReference] = Field(default_factory=list)
    trained_parameter_in_order_files: List[Any] = Field(default_factory=list)
    number_of_parameters: int = Field(default=0, ge=0)
    db_data: DatabaseData


Inventory = Dict[str, InventoryEntry]


""" 1) Loading & validation """


def looks_like_inventory(data: Any) -> bool:
    """Cheap structural probe: an inventory maps keys onto objects holding db_data."""
    return isinstance(data, dict) and any(
        isinstance(value, dict) and "db_data" in value for value in data.values()
    )


def validate_inventory(data: Dict[str, Any]) -> Inventory:
    """Validate a raw inventory dict against the pydantic mirror of the schema."""
    return {key: InventoryEntry.model_validate(value) for key, value in data.items()}


def validate_against_json_schema(
    data: Dict[str, Any], schema_path: str = SCHEMA_PATH
) -> None:
    """Optional draft-2020-12 check (skipped when jsonschema is not installed)."""
    try:
        import jsonschema
    except ImportError:
        logger.warning("jsonschema unavailable; skipping JSON Schema validation.")
        return
    with open(schema_path, "r", encoding="utf-8") as handle:
        schema = json.load(handle)
    jsonschema.validate(instance=data, schema=schema)


def load_inventory(
    path: str,
    schema_path: str = SCHEMA_PATH,
    json_schema_check: bool = True,
) -> Inventory:
    """Load an inventory from a JSON file, or locate it inside a directory."""
    if os.path.isdir(path):
        for candidate in _inventory_candidates(path):
            try:
                data = _read_json(candidate)
            except (json.JSONDecodeError, OSError) as exc:
                logger.debug(f"Skipping {candidate}: {exc}")
                continue
            if looks_like_inventory(data):
                return _finalize(data, candidate, schema_path, json_schema_check)
        raise FileNotFoundError(f"No Neural Network Inventory JSON found in {path}")

    data = _read_json(path)
    if not looks_like_inventory(data):
        raise ValueError(f"'{path}' is not a Neural Network Inventory file")
    return _finalize(data, path, schema_path, json_schema_check)


def _inventory_candidates(directory: str) -> List[str]:
    preferred = sorted(glob.glob(os.path.join(directory, "*inventory*.json")))
    others = sorted(
        f for f in glob.glob(os.path.join(directory, "*.json")) if f not in preferred
    )
    return preferred + others


def _read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _finalize(
    data: Dict[str, Any], path: str, schema_path: str, json_schema_check: bool
) -> Inventory:
    if json_schema_check:
        validate_against_json_schema(data, schema_path)
    inventory = validate_inventory(data)
    if not inventory:
        raise ValueError(f"Empty inventory: {path}")
    logger.info(f"Loaded inventory '{path}' with {len(inventory)} entries.")
    return inventory


""" 2) Name / type normalisation """


def strip_op_namespace(target: str) -> str:
    """Remove a leading op namespace: ``'torch.nn.functional.relu'`` -> ``'relu'``."""
    cleaned = (target or "").split(":")[0].strip()
    lowered = cleaned.lower()
    for prefix in OP_NAMESPACE_PREFIXES:
        if lowered.startswith(prefix.lower()):
            return cleaned[len(prefix) :]
    return cleaned


def op_base_name(target: str) -> str:
    """Base op name of an aten/fx target, dropping overload suffixes.

    ``'aten.linear.default'`` -> ``'linear'``, ``'add.Tensor'`` -> ``'add'``,
    ``'flatten.using_ints'`` -> ``'flatten'``.
    """
    cleaned = strip_op_namespace(target)
    return cleaned.split(".")[0].strip()


def readable_target(target: str) -> str:
    """Human-readable type name from an op target or a module path.

    ``'aten.linear.default'`` -> ``'Linear'``, ``'features.0'`` -> ``'Features.0'``.
    Dotted module paths keep their dots; aten op/overload names do not.
    """
    cleaned = strip_op_namespace(target)
    if not cleaned:
        return ""
    if not _looks_like_module_path(cleaned):
        cleaned = cleaned.split(".")[0]
    cleaned = re.sub(r"[_\-/ ]+", " ", cleaned).strip()
    return "".join(word[:1].upper() + word[1:] for word in cleaned.split())


def _looks_like_module_path(target: str) -> bool:
    """True for dotted module paths ('layer.0.attention.q_lin'), False for aten
    overload names ('linear.default', 'add.Tensor', 'softmax.int')."""
    parts = [part for part in target.split(".") if part]
    if len(parts) < 2:
        return False
    if any(re.fullmatch(r"\d+", part) for part in parts):  # indexed submodule
        return True
    if len(parts) > 2:
        return True
    lowered = {part.lower() for part in parts}
    op_words = SKIPPED_OPS | set(ACTIVATION_HINTS) | {
        key.lower() for key in ONTOLOGY_TYPE_MAP
    }
    # a 2-part name whose first part is a recognised op is an aten overload
    return parts[0].lower() not in op_words


def normalize_type(type_name: str) -> str:
    """``'conv2d'`` -> ``'Conv2d'`` (closest spelling used by the known-layer lists)."""
    raw = (type_name or "").strip()
    return (raw[:1].upper() + raw[1:]) if raw else raw


def short_capture_key(capture_key: str, max_length: int = 16) -> str:
    """Readable, name-safe suffix for a capture key.

    torch.export capture keys look like ``'graph:8db0de00d507ab...'`` - the hash
    is far too long for an instance name and the ':' is not name-friendly, so
    the meaningful trailing part is kept and truncated.
    """
    text = (capture_key or "").strip()
    if ":" in text:
        text = text.rsplit(":", 1)[-1]
    cleaned = re.sub(r"[^0-9a-zA-Z_.-]+", "", text)
    return cleaned[:max_length].lower()


def classify_known_type(type_name: str) -> Optional[str]:
    """Return 'activation'/'pooling'/'norm' for a known layer type, else None."""
    lowered = (type_name or "").lower()
    if not lowered:
        return None
    for category, names in KNOWN_LAYER_TYPES.items():
        if any(lowered == name.lower() for name in names):
            return category
    for category, names in KNOWN_LAYER_TYPES.items():
        if any(lowered in name.lower() or name.lower() in lowered for name in names):
            return category
    return None


def layer_hint_for(type_name: str) -> Optional[str]:
    """Existing annett-o Layer subclass for a type; None for activations/plumbing.

    The explicit type map is consulted *before* the activation list, because
    ``check_actfunc()`` contains ``'Linear'`` (a Linear activation) which would
    otherwise swallow every ``nn.Linear`` fully-connected layer.
    """
    normalized = normalize_type(type_name)
    if not normalized:
        return None
    if normalized in ONTOLOGY_TYPE_MAP:
        return ONTOLOGY_TYPE_MAP[normalized]
    if normalized.lower() in ACTIVATION_HINTS:
        return None
    category = classify_known_type(normalized)
    if category == "pooling":
        return "PoolingLayer"
    if category == "norm":
        return "BatchNormLayer"
    return None


""" 3) Adapters: inventory entry -> legacy parsed-code node format """


def module_index(db: DatabaseData) -> Dict[str, Module]:
    index: Dict[str, Module] = {}
    for module in db.network:
        index[module.name] = module
        index.setdefault(module.name.split(".")[-1], module)
    return index


def parameter_index(db: DatabaseData) -> Dict[str, Parameter]:
    index: Dict[str, Parameter] = {}
    for module in db.network:
        for parameter in module.parameters:
            index[parameter.id] = parameter
            index[f"{module.name}.{parameter.name}"] = parameter
            index.setdefault(parameter.name, parameter)
    return index


def node_kind(node: GraphNode) -> str:
    """fx node kind, tolerant of captures storing it in ``op`` or in ``type``."""
    for value in (node.op, node.type, node.target):
        lowered = (value or "").strip().lower()
        if lowered in FX_KINDS:
            return lowered
    return (node.op or "").strip().lower()


def node_op_name(node: GraphNode) -> str:
    """The aten/fx operation name of a node (never the bare fx kind)."""
    kind = node_kind(node)
    for value in (node.type, node.op, node.target, node.original_target):
        text = (value or "").strip()
        if text and text.lower() != kind:
            return text
    return ""


def resolve_module(
    node: GraphNode,
    modules: Dict[str, Module],
    refs: Optional[List[str]] = None,
) -> Optional[Module]:
    """Find the ``db_data.network`` module a graph node corresponds to.

    Prefers an explicit module target (``call_module``), then infers the owning
    module from parameter references ('...q_lin.weight' -> '...q_lin'), which is
    how torch.export labels aten ops such as ``aten.linear.default``.
    """
    if node_kind(node) == "call_module":
        # an explicit module target always wins, even for parameter-free
        # modules such as activation wrappers ('relu' -> Module(type='ReLU'))
        for candidate in (node.original_target, node.target):
            text = (candidate or "").strip()
            if not text:
                continue
            module = modules.get(text) or modules.get(text.split(".")[-1])
            if module is not None:
                return module

    for ref in refs if refs is not None else node.parameter_refs:
        if "." not in ref:
            continue
        owner = ref.rsplit(".", 1)[0]
        module = modules.get(owner) or modules.get(owner.split(".")[-1])
        if module is not None:
            return module
    return None


def collect_parameter_refs(
    node: GraphNode,
    node_by_name: Dict[str, GraphNode],
) -> Tuple[List[str], List[str]]:
    """Parameter and buffer paths consumed by a node.

    torch.export lifts every weight/bias into its own ``placeholder`` node
    (``input_kind='PARAMETER'``), so a call site such as ``aten.linear.default``
    carries no ``parameter_refs`` itself - the references are found on its
    placeholder parents.
    """
    parameter_refs = list(node.parameter_refs)
    buffer_refs = list(node.buffer_refs)
    for parent_name in node.input_nodes or []:
        parent = node_by_name.get(parent_name)
        if parent is None or node_kind(parent) not in ("placeholder", "get_attr"):
            continue
        kind = (parent.input_kind or "").upper()
        for ref in parent.parameter_refs:
            if kind == "BUFFER":
                if ref not in buffer_refs:
                    buffer_refs.append(ref)
            elif ref not in parameter_refs:
                parameter_refs.append(ref)
        for ref in parent.buffer_refs:
            if ref not in buffer_refs:
                buffer_refs.append(ref)
    return parameter_refs, buffer_refs


def _node_dtypes(
    node: GraphNode, node_by_name: Dict[str, GraphNode]
) -> List[str]:
    """Dtypes of the tensors flowing into a node (fallback: its output dtype)."""
    dtypes: List[str] = []
    for parent_name in node.input_nodes or []:
        parent = node_by_name.get(parent_name)
        dtype = _tensor_dtype(parent) if parent is not None else None
        if dtype:
            dtypes.append(dtype)
    if not dtypes:
        own = _tensor_dtype(node)
        if own:
            dtypes.append(own)
    return sorted(set(dtypes))


def _is_tensor_flow(dtypes: List[str]) -> bool:
    """True when the operands are float tensors (not index/mask bookkeeping)."""
    if not dtypes:
        return False
    return any(dtype.startswith("torch.float") or dtype.startswith("float") for dtype in dtypes)


def classify_node(
    node: GraphNode,
    modules: Dict[str, Module],
    node_by_name: Dict[str, GraphNode],
    allow_untyped: bool = False,
    prune_plumbing: bool = False,
) -> Optional[str]:
    """annett-o layer type for a graph node, or None when it is not a layer.

    By default (``prune_plumbing=False``) the inventory path keeps essentially
    every graph op as a layer, matching what the fx / ONNX extractors emit
    (``utils/pytorch_extractor.py`` and ``utils/onnx_extractor.py``): each
    ``call_module`` / ``call_function`` / ``call_method`` node with a derivable
    type name becomes a layer, whatever its op or operand dtype. Only
    ``ALWAYS_SKIPPED_OPS`` and the structural fx kinds (``placeholder``,
    ``get_attr``, ``output``) are excluded, because those are lifted weights,
    buffers and graph I/O rather than layers - they are represented as layer
    data properties and as InputLayer/OutputLayer individuals instead.

    ``prune_plumbing=True`` opts into the aggressive mode: shape/index/mask
    bookkeeping (``SKIPPED_OPS``, non-float operands) is dropped and the layer
    chain bridged over it, so only the meaningful layers survive.

    :param allow_untyped: fall back to the known layer vocabulary when the
        capture carries no dtype information at all
    :param prune_plumbing: opt in to dropping ``SKIPPED_OPS`` and non-float
        bookkeeping ops (default False -> keep them, like onnx / pytorch)
    """
    if node_kind(node) not in LAYER_OPS:
        return None

    op_name = node_op_name(node)
    base = op_base_name(op_name).lower()
    if not base or base in ALWAYS_SKIPPED_OPS:
        return None
    if prune_plumbing and base in SKIPPED_OPS:
        return None

    parameter_refs, _buffers = collect_parameter_refs(node, node_by_name)
    module = resolve_module(node, modules, parameter_refs)
    type_name = normalize_type(module.type) if module else normalize_type(readable_target(op_name))
    if not type_name:
        return None
    if prune_plumbing and type_name.lower() in SKIPPED_OPS:
        return None

    if module is not None:
        return type_name
    if not prune_plumbing:
        # pruning off: operand dtype is no longer a filter, so int/bool
        # bookkeeping ops survive as they do in the fx / ONNX parsed-code graphs
        return type_name
    dtypes = _node_dtypes(node, node_by_name)
    # aten ops without weights are only kept when they actually compute on
    # float tensors; index/mask bookkeeping (int/bool operands) is bridged.
    if _is_tensor_flow(dtypes):
        return type_name
    if not dtypes and allow_untyped:
        if layer_hint_for(type_name) or classify_known_type(type_name):
            return type_name
    return None


def _node_layer_type(
    node: GraphNode, modules: Dict[str, Module], prune_plumbing: bool = False
) -> Optional[str]:
    """Layer type for a graph node (simple form, no graph context available)."""
    return classify_node(
        node, modules, {node.name: node}, prune_plumbing=prune_plumbing
    )


def _adjacency(graph: Graph) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """Predecessor / successor maps from the union of input_nodes and users."""
    pred: Dict[str, List[str]] = {}
    succ: Dict[str, List[str]] = {}
    for node in graph.nodes:
        pred.setdefault(node.name, [])
        succ.setdefault(node.name, [])
    for node in graph.nodes:
        for parent in node.input_nodes or []:
            if parent not in pred[node.name]:
                pred[node.name].append(parent)
            if node.name not in succ.setdefault(parent, []):
                succ[parent].append(node.name)
        for user in node.users or []:
            if user not in succ[node.name]:
                succ[node.name].append(user)
            if node.name not in pred.setdefault(user, []):
                pred[user].append(node.name)
    return pred, succ


def _nearest(
    name: str,
    direction: Dict[str, List[str]],
    kept: Dict[str, str],
    seen: Optional[set] = None,
) -> List[str]:
    """Walk across skipped plumbing nodes to reach the nearest kept layers."""
    seen = set() if seen is None else seen
    if name in seen:
        return []
    seen.add(name)
    found: List[str] = []
    for neighbour in direction.get(name, []):
        if neighbour in kept:
            if neighbour not in found:
                found.append(neighbour)
        elif neighbour not in seen:
            found.extend(_nearest(neighbour, direction, kept, seen))
    return found


def _metadata_records(node: Optional[GraphNode]) -> List[TensorMetadata]:
    """Tensor metadata of a node as a list (multi-output nodes carry several)."""
    if node is None or node.tensor_metadata is None:
        return []
    if isinstance(node.tensor_metadata, list):
        return list(node.tensor_metadata)
    return [node.tensor_metadata]


def _tensor_shape(node: Optional[GraphNode]) -> Optional[List[int]]:
    for metadata in _metadata_records(node):
        if metadata.shape:
            return list(metadata.shape)
    return None


def _tensor_dtype(node: Optional[GraphNode]) -> Optional[str]:
    for metadata in _metadata_records(node):
        if metadata.dtype:
            return metadata.dtype
    return None


def _upstream_shape(
    name: str,
    pred: Dict[str, List[str]],
    shape_by_name: Dict[str, Optional[List[int]]],
    skip: Optional[set] = None,
) -> Optional[List[int]]:
    """Walk raw predecessors (including bridged plumbing nodes) for a tensor shape.

    ``skip`` holds weight/buffer placeholder names, whose shapes describe the
    layer's parameters rather than the activation flowing into it.
    """
    skip = skip or set()
    seen: set = set()
    stack = [parent for parent in pred.get(name, []) if parent not in skip]
    while stack:
        parent = stack.pop(0)
        if parent in seen:
            continue
        seen.add(parent)
        shape = shape_by_name.get(parent)
        if shape:
            return shape
        stack.extend(p for p in pred.get(parent, []) if p not in skip)
    return None


def graph_to_parsed_code(
    graph: Graph, db: DatabaseData, prune_plumbing: bool = False
) -> Dict[str, Any]:
    """Build one legacy parsed-code dict from a single captured graph.

    :param graph: the captured graph to adapt
    :param db: the ``db_data`` block the graph belongs to (module/parameter info)
    :param prune_plumbing: opt in to dropping ``SKIPPED_OPS`` / non-float
        bookkeeping nodes and bridging their edges. Default False keeps every
        graph op as a node, like the *code_*.json graphs from fx / ONNX.
    """
    modules = module_index(db)
    parameters = parameter_index(db)
    node_by_name = {node.name: node for node in graph.nodes}
    pred, succ = _adjacency(graph)

    classifications: Dict[str, Optional[str]] = {
        node.name: classify_node(
            node, modules, node_by_name, allow_untyped=not any(
                node.tensor_metadata for node in graph.nodes
            ), prune_plumbing=prune_plumbing
        )
        for node in graph.nodes
    }
    layer_nodes = [node for node in graph.nodes if classifications.get(node.name)]
    kept = {node.name: node.name for node in layer_nodes}
    shape_by_name = {node.name: _tensor_shape(node) for node in graph.nodes}
    weight_placeholder_names = {
        node.name
        for node in graph.nodes
        if node_kind(node) in ("placeholder", "get_attr")
        and (node.input_kind or "").upper() in ("PARAMETER", "BUFFER")
    }
    # dropped nodes that are pure shape/plumbing ops (bridged when wiring the
    # graph signature to the layer chain)
    plumbing = {
        node.name
        for node in graph.nodes
        if node.name not in kept
        and node_kind(node) in LAYER_OPS
        and op_base_name(node_op_name(node)).lower() in SKIPPED_OPS
    }

    nodes: List[Dict[str, Any]] = []
    total_params = 0
    for node in layer_nodes:
        type_name = classifications[node.name]
        op_name = node_op_name(node)
        target = node.original_target or node.target
        parameter_refs, buffer_refs = collect_parameter_refs(node, node_by_name)
        module = resolve_module(node, modules, parameter_refs)

        if module is not None:
            num_params = module.param_count
            param_names = [p.name for p in module.parameters]
            dtypes = sorted({p.dtype for p in module.parameters})
        else:
            refs = [parameters[ref] for ref in parameter_refs if ref in parameters]
            num_params = sum(ref.numel for ref in refs)
            param_names = [ref.name for ref in refs] or list(parameter_refs)
            dtypes = sorted({ref.dtype for ref in refs}) or _node_dtypes(node, node_by_name)
        total_params += num_params

        outputs = _nearest(node.name, succ, kept)
        inputs = _nearest(node.name, pred, kept)
        nodes.append(
            {
                "name": node.name,
                "op_type": type_name,
                "layer_hint": layer_hint_for(type_name or ""),
                "input": inputs,
                "output": outputs,
                "num_params": num_params,
                "fx_type": node.type,
                "node_op": node.op,
                "target": target,
                "module_name": module.name if module else None,
                # tensor flowing out of this layer; input shape is found by
                # walking raw predecessors (bridged plumbing nodes included)
                "output_shape": _tensor_shape(node),
                "input_shape": _upstream_shape(
                    node.name, pred, shape_by_name, weight_placeholder_names
                ),
                "output_shapes": [shape for shape in map(shape_by_name.get, outputs) if shape],
                "dtypes": dtypes,
                "parameter_names": param_names,
                "parameter_paths": parameter_refs,
                "buffer_refs": buffer_refs,
                "attributes": dict(module.attributes) if module else {},
            }
        )

    signature = graph.graph_signature
    # torch.export lists every lifted weight/buffer placeholder as a graph
    # signature input; only genuine user inputs belong in the ontology.
    input_kind_by_name: Dict[str, str] = {
        node.name: (node.input_kind or "").upper()
        for node in graph.nodes
        if node_kind(node) in ("placeholder", "get_attr")
    }

    def _is_user_input(arg) -> bool:
        kind = (arg.kind or "").upper()
        if kind in ("PARAMETER", "BUFFER"):
            return False
        for key in (arg.name, arg.target):
            if input_kind_by_name.get(key or "") in ("PARAMETER", "BUFFER"):
                return False
        return True

    def _signature_entry(arg) -> Dict[str, Any]:
        entry = {
            "argument": arg.argument,
            "kind": arg.kind,
            "name": arg.name,
            "target": arg.target,
        }
        for key in (arg.name, arg.target, arg.argument):
            if key and shape_by_name.get(key):
                entry["shape"] = shape_by_name[key]
                break
        return entry

    def _touching(name: Optional[str], direction: Dict[str, List[str]]) -> List[str]:
        """Layers directly consuming a signature input (or feeding an output).

        Traversal bridges only pure plumbing nodes (``SKIPPED_OPS`` reshapes) so
        that e.g. ``x -> view -> conv1`` still connects. Dropped computations
        (int/bool mask bookkeeping) and lifted weight placeholders are *not*
        bridged, which keeps the InputLayer edges to genuine consumers.
        """
        if not name:
            return []
        if name in kept:
            return [name]
        seen: set = {name}
        stack = list(direction.get(name, []))
        found: List[str] = []
        while stack:
            neighbour = stack.pop(0)
            if neighbour in seen:
                continue
            seen.add(neighbour)
            if neighbour in kept:
                if neighbour not in found:
                    found.append(neighbour)
            elif neighbour in plumbing:
                stack.extend(direction.get(neighbour, []))
        return found

    inputs = [_signature_entry(arg) for arg in (signature.inputs if signature else []) if _is_user_input(arg)]
    outputs = [_signature_entry(arg) for arg in (signature.outputs if signature else [])]
    for entry in inputs:
        entry["feeds"] = _touching(entry.get("name"), succ)
    for entry in outputs:
        entry["fed_by"] = _touching(entry.get("name"), pred)

    return {
        "total_num_params": total_params,
        "graph": {"node": nodes},
        "graph_signature": {"inputs": inputs, "outputs": outputs},
        "capture_key": graph.capture_key,
        "capture_key_short": short_capture_key(graph.capture_key),
        "graph_type": graph.graph_type,
        "torch_version": graph.torch_version,
        "library": graph.library,
        "model": graph.model,
        "execution": graph.execution.model_dump() if graph.execution else None,
    }


def modules_to_parsed_code(db: DatabaseData) -> Dict[str, Any]:
    """Fallback for entries without a captured graph: chain db_data.network modules."""
    nodes: List[Dict[str, Any]] = []
    total_params = 0
    for module in db.network:
        num_params = module.param_count
        total_params += num_params
        nodes.append(
            {
                "name": module.name,
                "op_type": normalize_type(module.type),
                "layer_hint": layer_hint_for(module.type),
                "input": [nodes[-1]["name"]] if nodes else [],
                "output": [],
                "num_params": num_params,
                "fx_type": "call_module",
                "target": module.name,
                "input_shape": None,
                "output_shapes": [],
                "dtypes": sorted({p.dtype for p in module.parameters}),
                "parameter_names": [p.name for p in module.parameters],
                "buffer_refs": [],
                "attributes": dict(module.attributes),
            }
        )
        if len(nodes) > 1:
            nodes[-2]["output"] = [module.name]
    return {"total_num_params": total_params, "graph": {"node": nodes}}


def entry_graphs(entry: InventoryEntry) -> List[Graph]:
    """All distinct captured graphs of an entry (primary graph + graphs mapping)."""
    graphs: List[Graph] = []
    seen: set = set()
    if entry.db_data.graph is not None:
        graphs.append(entry.db_data.graph)
        seen.add(entry.db_data.graph.capture_key)
    for key, graph in entry.db_data.graphs.items():
        if graph.capture_key in seen:
            continue
        graphs.append(graph)
        seen.add(graph.capture_key)
        seen.add(key)
    return graphs


def to_parsed_code(
    entry: InventoryEntry, prune_plumbing: bool = False
) -> List[Dict[str, Any]]:
    """One parsed-code dict per captured graph; module-chain fallback when none.

    :param entry: the inventory entry to adapt
    :param prune_plumbing: see :func:`graph_to_parsed_code`. Default False keeps
        the shape/mask plumbing ops, matching the fx and ONNX extractors; pass
        True to drop and bridge over them.
    """
    graphs = entry_graphs(entry)
    if not graphs:
        return [modules_to_parsed_code(entry.db_data)]
    return [
        graph_to_parsed_code(graph, entry.db_data, prune_plumbing=prune_plumbing)
        for graph in graphs
    ]


""" 4) Summaries used to populate ontology data properties """


def entry_parameter_count(entry: InventoryEntry) -> int:
    if entry.number_of_parameters:
        return int(entry.number_of_parameters)
    return sum(module.param_count for module in entry.db_data.network)


def module_param_summary(db: DatabaseData) -> Dict[str, Dict[str, Any]]:
    """Per-module parameter rollup keyed by module name (and its last path part)."""
    summary: Dict[str, Dict[str, Any]] = {}
    for module in db.network:
        record = {
            "count": module.param_count,
            "dtypes": sorted({p.dtype for p in module.parameters}),
            "shapes": [list(p.shape) for p in module.parameters],
            "trainable": any(p.requires_grad for p in module.parameters),
            "names": [p.name for p in module.parameters],
        }
        summary[module.name] = record
        summary.setdefault(module.name.split(".")[-1], record)
    return summary


def buffer_summary(db: DatabaseData) -> List[Dict[str, Any]]:
    return [
        {"name": buffer.name, "dtype": buffer.dtype, "shape": list(buffer.shape)}
        for buffer in db.buffers
    ]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Validate a Neural Network Inventory file and print the adapted layer nodes."
    )
    parser.add_argument("path", help="Inventory JSON file (or directory containing one)")
    parser.add_argument(
        "--no-schema", action="store_true", help="skip JSON Schema validation"
    )
    parser.add_argument(
        "--prune-plumbing",
        action="store_true",
        help=(
            "ignore shape/index/mask ops (SKIPPED_OPS) and bridge the layer chain "
            "over them. Off by default, so every graph op is kept as a layer the "
            "way the PyTorch fx and ONNX extraction paths do."
        ),
    )
    args = parser.parse_args()

    loaded = load_inventory(args.path, json_schema_check=not args.no_schema)
    for entry_key, entry in loaded.items():
        parsed_docs = to_parsed_code(entry, prune_plumbing=args.prune_plumbing)
        print(
            f"\n{entry_key}: {entry.model_type} | params="
            f"{entry_parameter_count(entry)} | graphs={len(parsed_docs)}"
        )
        for parsed in parsed_docs:
            for node in parsed["graph"]["node"]:
                print(
                    f"  {node['name']:>24} {node['op_type']:<22} "
                    f"hint={node['layer_hint']} params={node['num_params']} "
                    f"in={node['input']} out={node['output']}"
                )
