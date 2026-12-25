# Inventory Import — "Neural Network Inventory" path

A second, fully deterministic population route that bypasses both the code
`*code_*.json` files and (by default) all LLM calls. Added on top of the existing
parsed-code machinery by re-using `_process_layer_nodes()`.

## Modules

### `src/ontology_population/inventory_models.py`
- Pydantic mirror of `nn_inventory_schema.json` (`_StrictModel` with
  `extra="forbid"`): `Parameter`, `Module`, `Buffer`, `TensorMetadata`, `GraphNode`,
  `SignatureArgument`, `GraphSignature`, `Execution`, `Graph`, `CaptureSource`,
  `DatabaseData`, `InventoryEntry`; `Inventory = Dict[str, InventoryEntry]`.
- **Never imports owlready2** — pure data layer, so it is importable/testable offline.
- `looks_like_inventory()` — loose structural probe (any value dict containing `db_data`).
- `validate_inventory()` — pydantic validation;
  `validate_against_json_schema()` — optional draft-2020-12 check, silently skipped when
  `jsonschema` is not installed.
- **`ONTOLOGY_TYPE_MAP`** — readable op name → existing Annett-o `Layer` subclass
  (`Linear`/`Bilinear`/`Identity` → `FullyConnectedLayer`, `Conv2d` →
  `ConvolutionLayer`, `ConvTranspose*` → `DeconvolutionLayer`, `*Pool` → `PoolingLayer`,
  `BatchNorm`/`LayerNorm`/`GroupNorm`/`InstanceNorm` → `BatchNormLayer`,
  `Dropout`, `Flatten`, `Upsample`/`Interpolate` → `UpscaleLayer`, `Cat` → `ConcatLayer`,
  `Add` → `SumLayer`, `Mul` → `MultiplyLayer`, `Clone`, `Split`, `LSTM`, `GRU`).
  This exists because the generic fuzzy matcher mislabels `Linear` as an activation
  function — `Linear` is itself an entry of `check_actfunc()`.
- **`SKIPPED_OPS`** — aten/fx ops with no ontology meaning (`view`, `reshape`, `permute`,
  `transpose`, `contiguous`, `t`, `squeeze`, `unsqueeze`, `detach`, `alias`, `getitem`,
  `getattr`, `output`, `symint`, `symfloat`, `symbool`, `tensor`, `arange`, `full`,
  `ones`, `zeros`, `empty`, `size`, `len`). They are dropped as individuals but their
  edges are bridged so the layer chain stays connected.
- `LAYER_OPS = ("call_module","call_function","call_method")` — fx node kinds that may
  become layers.
- `OP_NAMESPACE_PREFIXES` — namespaces stripped from a target before deriving a layer
  type (`torch.nn.functional.`, `torch.nn.`, `torchvision.ops.`, `torch.`, `aten.`, `F.`).
- Adapter helpers: `entry_graphs()`, `module_param_summary()`, `entry_parameter_count()`,
  `buffer_summary()`, `module_index()` (module name and last dotted segment → `Module`),
  `graph_to_parsed_code()` / `to_parsed_code()` (produce the compute-graph contract plus
  `graph_signature`, `execution`, `capture_key`, `graph_type`, `torch_version`, `library`).

### Name / type normalization helpers
- `readable_target(target)` — strips `OP_NAMESPACE_PREFIXES`
  (`torch.nn.functional.`, `torch.nn.`, `torchvision.ops.`, `torch.`, `aten.`, `F.`) and any
  `:overload` suffix, collapses `_ - /` to spaces and TitleCases each word
  (`aten.convolution` → `Convolution`, `features.0` → `Features.0`).
  `_collapse_op_path()` drops aten overload suffixes (`flatten.using_ints` → `flatten`) but
  keeps dotted module paths (`features.0`) intact by testing the first/last segment against
  `SKIPPED_OPS ∪ activations ∪ ONTOLOGY_TYPE_MAP keys`.
- `normalize_type(name)` — capitalizes the first letter (`conv2d` → `Conv2d`).
- `classify_known_type(name)` — exact match against `KNOWN_LAYER_TYPES`
  (activation / pooling / norm from `utils/known_layer_types.py`), then a two-way substring
  pass; returns the category or `None`.
- `layer_hint_for(name)` — the `layer_hint` stamped onto emitted nodes. It consults
  **`ONTOLOGY_TYPE_MAP` first**, *before* the activation list, precisely because
  `check_actfunc()` contains `Linear` (an activation) and would otherwise swallow every
  `nn.Linear`. Activations return `None` (so they stay activations downstream), pooling →
  `PoolingLayer`, norm → `BatchNormLayer`.

### Loading details
`load_inventory(path, schema_path, json_schema_check=True)` accepts a file **or a
directory**; for a directory, `*inventory*.json` files are tried first, then the remaining
`*.json` in sorted order, skipping unreadable ones, and `FileNotFoundError` is raised if
none looks like an inventory. A single file that does not look like an inventory raises
`ValueError`; an empty-but-valid inventory also raises `ValueError`.
`validate_against_json_schema()` runs first when `json_schema_check` is true (and
`jsonschema` is installed).

### `OntologyProcessor.run_inventory()`
- Forces `use_llm_generation = False` when it was `None`.
- Iterates all inventory entries; when `ann_config_name` is non-empty, entries whose key
  or `name` don't match are skipped with an info log — this is how `--name` filtering works.
- Per entry (`_process_inventory_entry`):
  1. one `ANNConfiguration` individual (source `code`), with `hasTitle` created on demand
     from `capture_source.metadata["title" | "paper_title"]`;
  2. one `Network` individual **per captured graph**, named
     `<key> <capture_key|graphN>` so it cannot collide with the ANNConfiguration IRI
     (owlready2 would otherwise rename it `*_inst`);
  3. `_process_layer_nodes()` with `layer_hint`-carrying nodes,
  4. `_process_inventory_io_layers()` → `InputLayer`/`OutputLayer` individuals from
     `graph_signature.inputs/outputs`, linked via `hasInputLayer`/`hasOutputLayer`, shapes
     stored as JSON strings in `layerInputShape`/`layerOutputShape`,
  5. `_process_layer_parameter_properties()` → per-module `layerParamCount` and
     `layerParameterNames` rollups,
  6. `_process_inventory_properties()` → network-level capture/provenance props and
     `total_network_params`, source stamped `code`,
  7. `_process_task_characterization()` only when `use_decision_model` is true.
- Saves the ontology at the end; exceptions are logged **and re-raised**.

### `populate_ontology_from_inventory()` / `src/ontology_population/populate_inventory.py`
A dedicated entry point that needs no `*code_*.json` or `*pdf*.json` at all:

```bash
python -m src.ontology_population.populate_inventory data/inventory.json
python -m src.ontology_population.populate_inventory inventory.json --base-schema --output data/owl/annett-o-inventory.owl
python -m src.ontology_population.populate_inventory inventory.json --name resnet50 --use-decision-model
```

`resolve_ontology()` chooses between an explicit `.owl` path, the pristine base schema
(`--base-schema`, `data/owl/annett-o-schema.owl`), or the `test` release
(`data/owl/annett-o-test.owl`, the default), and optionally applies
`initialize_annetto()` (`--init` semantics) so the inventory data properties exist.
Defaults: `use_decision_model=False` (fully offline), `json_schema_check=True`.

## Discovered automatically in the main pipeline
`OntologyProcessor.run()` scans `{ann_path}/*.json` for an inventory before doing
anything else, so dropping an inventory JSON into an ANN package silently switches that
package to inventory mode — the paper/code JSONs in that directory are then ignored.
