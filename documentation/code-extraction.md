# Code & Model Extraction (`src/code_extraction`, `utils/*_extractor*`)

This stage turns executable/serialized model artifacts into (a) RAG-able text documents
and (b) compute-graph JSON.

## `CodeExtractor.process_code_file(dir)` — the dispatcher

Recursively globs `**/*.py`, `**/*.onnx`, `**/*.pb` under the ANN directory and:

| Artifact | Handler | Output file |
| --- | --- | --- |
| `.onnx` | `utils/onnx_extractor.ONNXProgram().compute_graph_extraction(file)` | `<stem>_onnx_<i>.json` |
| `.pb` | `utils/pb_extractor.PBExtractor.extract_compute_graph(file)` | `<stem>_pb_<i>.json` |
| `.py` | `_CodeProcessor` (AST) + `utils/pytorch_extractor.extract_graph` | `<stem>_code_<i>.json` and `<stem>_<Model>_torch_<i>.json` |

Returns `processor.pytorch_module_names`, or `-1` when no code files exist or any
exception occurs (exceptions are caught, printed, logged with traceback, and swallowed
as `-1`).

### Import-time side effect

`code_extractor.py` imports a very large set of heavyweight libraries at module import
(`torch`, `torchvision`, `timm`, `keras`, `sklearn`, `matplotlib`, `scipy`, `optree`,
`ipdb`, `faiss` indirectly, …). Because `src/main.py` imports it, the whole pipeline
carries those dependencies and their startup cost.

## `_CodeProcessor` behavior

- Stores the file's lines, a `sections` list (RAG docs), `pytorch_model_graphs`,
  `pytorch_module_names`, and `module_namespace`.
- **`extract_namespace(filepath)`** reads the file and `exec()`s the *entire module*
  into a fresh dict. Any module-level code therefore runs during extraction
  (imports, prints, training loops, `if __name__` guards excluded, dataset loads).
  Namespace resolution supports `nn.Module` and `torch.nn.Module` bases.
- **`visit_Module`** emits two docs: `Global Variables` (module-level `ast.Assign`
  lines) and `Global Other` (all other module-level statements).
- **`visit_ClassDef`**
  - PyTorch branch: if a base is `nn.Module`/`torch.nn.Module`, it looks the class up in
    the already-`exec`'d namespace, instantiates it with `instantiate_with_dummy_args()`;
    if that fails and the name matches a `torchvision.models` entry, it tries
    `tmodels.get_model(name, weights='DEFAULT')` (network download). On success the model
    name is recorded and `extract_graph(model)` produces the compute graph.
  - TF/Keras branch: if a base is `keras.Model`/`tf.keras.Model`/`tf.Model`, it re-`exec`s
    just the class source and instantiates it with **no arguments**, then calls
    `extract_tf_graph(node)` (AST-based, not the instance).
  - Always emits a class doc whose content is `Functions: <method names>` with
    `metadata.section_header = class name`.
- **`visit_FunctionDef`** emits the full function source (comments retained).
- **HuggingFace `pipeline` detection**: `visit_ImportFrom` records `from transformers
  import pipeline [as X]`; `visit_Assign` records `p = pipeline(...)` variables and then
  `model = p.model` assignments. Back in `process_code_file`, each such target is looked
  up in the namespace; if it is an `nn.Module`, its class name is added to
  `pytorch_module_names` and `extract_graph(obj)` runs. This is how models imported from
  the Hub (e.g. `openai-community_gpt2`) get graphs.
- Fallback `model_name` = file basename without extension when no model class was found.

## `utils/instantiate_dummy_args.py`

`instantiate_with_dummy_args(cls)` inspects `__init__` and supplies values only for
parameters **without defaults**, using heuristics: annotated `int`→128 (`size`→784),
`float`→0.1, `bool`→True, `str`→"dummy", and name-substring rules
(`size`→784, `hidden`→128, `num`→1, `channels`→3, `dim`→64), default fallback 1.
Failures print `[!] Could not instantiate …` and return `None`.

## `utils/pytorch_extractor.extract_graph(model)`

- If the model has `dummy_inputs`, moves it to CPU and uses
  `torch.export.export(model, args=(), kwargs=model.dummy_inputs, strict=False)`;
  otherwise uses `torch.fx.symbolic_trace`.
- Builds an edge map by scanning each node's `args` for objects with `.name`, i.e.
  **edges are inferred only from positional arguments** — kwargs-only data flow is lost.
- Per node: `name`, `op` (fx kind), `op_type` (module class name, or the function
  `__name__` for `call_function`, prefixed `Function: <target>` as an intermediate value),
  `input` (stringified args), `output` (consumers), `attributes` (state_dict shapes),
  `num_params` (sum of `requires_grad` params for `call_module`).
- `total_num_params` accumulates only `call_module` parameters.
- `get_attr`/`placeholder`/`output` nodes are emitted with `op_type: None`, which means
  the ontology populator skips them (it requires `op_type`).

## `utils/tensorflow_extractor.extract_tf_graph(class_node)`

Pure AST: collects `self.x = tf.keras.layers.<T>()` from `__init__`, then the order of
`self.x(...)` calls inside `call`, and emits a strictly **linear chain**
(`input = previous call`, `output = next call`). No parameter counts, no branches, no
`num_params` (always `None`).

## `utils/pb_extractor.PBExtractor`

Parses a TF `GraphDef`, builds a consumer map, and filters a `uselss_layers` list
(`DecodeJpeg`, `Cast`, `ExpandDims`, `ResizeBilinear`, `Sub`, `Mul`, `CheckNumerics`,
`Identity`). Produces the same `{"total_num_params", "graph": {"node": [...]}}` shape.

## `utils/onnx_extractor`

- `layer_mapping` normalizes both torch-style and ONNX-style op names
  (`Gemm`→`Linear`, `Relu`→`Activation`, …).
- Runs `onnx.shape_inference.infer_shapes` and records tensor shapes for inputs,
  outputs and `value_info`, preferring concrete `dim_value` over symbolic `dim_param`.
- `parse_onnx_attributes()` decodes every `AttributeProto` type; tensors are reduced to
  their **shape** by default (`onlytensorsize=True`).
- `ONNXProgram.compute_graph_extraction()` is the entry point used by `CodeExtractor`;
  `extract_compute_graph_taxonomy_style()` is an alternate writer (uses `fire`,
  `onnxruntime.tools.symbolic_shape_infer`, interpolation to 256 samples) for
  visualization-oriented output.

## `src/code_extraction/integration_llm_service.py`

A separate RAG/LLM variant used by `tests/code_embeddings/*`, parallel to
`utils/llm_service.py`; it is not used by `src/main.py`.
