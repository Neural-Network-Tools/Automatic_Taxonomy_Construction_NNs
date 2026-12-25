# Importing a Neural Network Inventory into annett-o

This pipeline populates an [annett-o](annetto_entities.md) OWL ontology from a
**Neural Network Inventory** JSON file — the schema that describes captured
models (`db_data.network` modules, `db_data.graph` / `db_data.graphs` torch.export
node graphs, parameters, buffers and capture metadata).

Unlike the paper/code pipeline (`src/main.py` → `populate_annetto.instantiate_annetto`),
an inventory import needs **no PDFs, no `*code_*.json` docs and no LLM**: everything
comes from the structured capture.

```mermaid
flowchart LR
  A["inventory JSON<br/>(validated vs nn_inventory_schema.json)"] --> B["inventory_models.py<br/>pydantic mirror + adapter"]
  B --> C["legacy parsed-code layer nodes"]
  C --> D["OntologyProcessor<br/>_process_layer_nodes"]
  B --> E["capture / execution / params"]
  D --> F["annett-o .owl"]
  E --> F
```

## Files

| Path | Role |
| --- | --- |
| `src/ontology_population/nn_inventory_schema.json` | The JSON Schema (draft 2020-12) the input is validated against. |
| `src/ontology_population/inventory_models.py` | Pydantic mirror of the schema + adapters that convert an entry into the layer-node format the ontology builder expects. Also runnable on its own to inspect an inventory. |
| `src/ontology_population/populate_annetto.py` | `OntologyProcessor.run_inventory()` / `populate_ontology_from_inventory()`. |
| `src/ontology_population/populate_inventory.py` | Command-line importer. |
| `scripts/inventory_example.py` | Small end-to-end example program (see below). |
| `data/inventory_example/networks_inventory.json` | Bundled sample inventory (a 5-layer conv/relu/pool/flatten/fc model). |
| `tests/ontology_population/test_inventory_importer.py` | Offline unit + end-to-end tests (32 cases). |

## Quickstart: the example program

Point it at a **directory** containing an inventory JSON (or straight at the file).
With no arguments it uses the bundled sample:

```bash
# from the repo root, fully offline
python scripts/inventory_example.py

# point at your own directory (the inventory JSON is discovered inside it)
python scripts/inventory_example.py /path/to/inventory_dir

# or pass the file directly, and choose where the ontology is written
python scripts/inventory_example.py /path/to/inventory_dir/networks_inventory.json \
    --output data/owl/my_inventory.owl
```

It prints the entries it found, the individuals created, the annett-o class each
layer was typed as, the layer chain / activation links, and the capture metadata
carried onto the `Network`, then saves the `.owl`.

Expected shape of the output for the bundled sample:

```
Loading inventory from: .../data/inventory_example
Inventory entries: 1
  - tinynet: model_type='convolutional' library='pytorch' params=41402 modules=4 graphs=1 layers=5

Created individuals:
  ANNConfiguration (1): ['d41d8cd9_tinynet']
  Network (1): ['d41d8cd9_tinynet-fx_trace']
  InputLayer (1): ['d41d8cd9_x']
  OutputLayer (1): ['d41d8cd9_output']
  Layer (6):
    d41d8cd9_conv1     ->  ConvolutionLayer
    d41d8cd9_fc1       ->  FullyConnectedLayer
    d41d8cd9_flatten1  ->  FlattenLayer
    d41d8cd9_output    ->  OutputLayer
    d41d8cd9_pool1     ->  PoolingLayer
    d41d8cd9_x         ->  InputLayer

Capture metadata on the first Network:
  modelLibrary = ['pytorch']
  modelType = ['convolutional']
  torchVersion = ['2.5.1']
  captureKey = ['fx_trace']
  total_network_params = [41402]

Layer chain / activation links:
  d41d8cd9_conv1: next=['d41d8cd9_pool1'] activation=['d41d8cd9_relu1'] params=[448]
  d41d8cd9_pool1: next=['d41d8cd9_flatten1'] activation=[] params=[0]
  d41d8cd9_flatten1: next=['d41d8cd9_fc1'] activation=[] params=[0]
  d41d8cd9_fc1: next=[] activation=[] params=[40970]
```

`relu1` is intentionally absent from `hasLayer`: annett-o models activation
functions as an `ActivationFunction` hanging off the layer that produces them
(`conv1 hasActivationFunction relu1`), which is the same convention the
code-extraction pipeline uses. Owlready2 prints data-property values as lists.

> The `..._` prefix is an 8-character hash of the configuration name, added by
> `OntologyProcessor._format_instance_name` — instances never collide between
> configurations.

## Command-line importer

`scripts/inventory_example.py` above is the friendly wrapper; `populate_inventory.py`
is the general tool:

```bash
# default: extend the test ontology release
python -m src.ontology_population.populate_inventory data/inventory_example

# start from the pristine annett-o schema instead
python -m src.ontology_population.populate_inventory inventory.json \
    --base-schema --output data/owl/annett-o-inventory.owl

# import one entry only, and let the laya decision model choose the task type
python -m src.ontology_population.populate_inventory inventory.json \
    --name resnet50 --use-decision-model
```

Useful flags: `--ontology <file.owl>` (extend an existing file),
`--no-init` (skip `initialize_annetto`, only if the data properties already exist),
`--no-schema-check` (skip the JSON Schema validation).

## Python API

```python
from src.ontology_population.populate_annetto import populate_ontology_from_inventory
from src.ontology_population.initialize_annetto import initialize_annetto
from utils.annetto_utils import load_annetto_ontology
from utils.constants import Constants as C

onto = load_annetto_ontology(return_onto_from_path=C.ONTOLOGY.BASE_ONTOLOGY_PATH)
initialize_annetto(onto)  # registers the inventory data properties

populate_ontology_from_inventory(
    inventory="data/inventory_example",   # dir or .json path, or a validated dict
    ontology=onto,
    ontology_output_filepath="data/owl/inventory_example.owl",
    ann_name="",                          # "" -> import every entry
    use_decision_model=False,             # False -> fully offline
)
```

To just inspect an inventory without touching an ontology:

```bash
python -m src.ontology_population.inventory_models data/inventory_example
```

## How the inventory maps onto annett-o

| Inventory | annett-o |
| --- | --- |
| each top-level entry | one `ANNConfiguration` individual |
| `db_data.graph` and each distinct `db_data.graphs[*]` | one `Network` individual, named `<entry> <capture-key>` (see IRI-safe naming below) |
| `graph_signature.inputs` / `.outputs` | `InputLayer` / `OutputLayer` individuals, linked with `hasInputLayer` / `hasOutputLayer` |
| `call_module` / `call_function` / `call_method` nodes | `Layer` individuals linked with `hasLayer`, `nextLayer`, `previousLayer` |
| activation ops (`aten.relu`, …) | `ActivationFunction` individuals hanging off their feeding layer via `hasActivationFunction` (same convention as the code pipeline) |
| pure plumbing ops (`view`, `reshape`, `permute`, `getitem`, …) | **not** individuals; their edges are bridged so the layer chain stays connected |
| `db_data.network[*].parameters`, buffers, `tensor_metadata` | `Network` / `Layer` data properties |
| `execution`, `capture_source`, `torch_version`, `capture_key`, … | `Network` data properties (provenance) |
| `number_of_parameters` | `total_network_params` |

Layer typing uses an explicit hint map rather than fuzzy name matching. This
matters: `check_actfunc()` contains `"Linear"` (a *linear activation*), so a naive
matcher turns every `nn.Linear` into an activation function. The adapter instead
maps `Linear → FullyConnectedLayer`, `Conv2d → ConvolutionLayer`,
`MaxPool2d → PoolingLayer`, `BatchNorm → BatchNormLayer`, etc., and only creates a
new `Layer` subclass when no annett-o class fits.

Per-layer data properties: `layerParamCount`, `layerFxType`, `layerTarget`,
`layerDtype`, `layerInputShape`, `layerOutputShape`, `layerParameterNames`,
`layerBufferRefs`.

Per-network data properties: `modelLibrary`, `modelType`, `torchVersion`,
`captureKey`, `graphType`, `captureDevice`, `captureIdentity`, `captureSource`,
`captureRevision`, `captureTask`, `tensorScope`, `numModules`, `numBuffers`,
`checkpointBytes`, `architectureOnly`, `weightsMaterialized`,
`parameterCountKnown`, `trainingMode`.

All of these are declared by `add_inventory_network_properties()` /
`add_inventory_layer_properties()` in `src/ontology_population/initialize_annetto.py`,
which `initialize_annetto()` calls — so load the ontology through that function (or
`--base-schema`, which does it for you) before importing.

## Handling real `torch.export` captures

HuggingFace `transformers` captures (and `torch.export` generally) differ from a
classic fx trace in ways the adapter specifically handles:

- **The node kind lives in `op`, the aten target in `type`** — the opposite of a
  plain fx dump (`op='call_function'`, `type='linear.default'`). `node_kind()`
  accepts either order, so both a conv-net fixture and a DistilBERT capture work.
- **Weights/biases are lifted into their own `placeholder` nodes** with
  `input_kind='PARAMETER'` (or `'BUFFER'`). They never become layers or
  `InputLayer`s; instead the owning module is inferred from their parameter path
  (`layer.attention.q_lin.weight` → `layer.attention.q_lin`), so an
  `aten.linear.default` node with no module target is still typed as a
  `FullyConnectedLayer` and gets the right parameter count. Only signature
  inputs whose `input_kind` is a genuine user input become `InputLayer`s.
- **Integer / boolean mask bookkeeping** (`aten.ge`, `aten.where`, `aten.add` on
  `int64`, the whole attention-mask sub-graph) is dropped as plumbing, not turned
  into spurious `SumLayer`/`MultiplyLayer` individuals. An aten op with no
  weights is kept only when its operands are float tensors; the `SKIPPED_OPS`
  list covers the reshapes/transposes/expands that carry no layer semantics.
- **Transformer ops map to dedicated classes.** The hint map gained
  `Embedding → EmbeddingLayer`, `Matmul → MatrixMultiplyLayer`,
  `Gather → GatherLayer`; norm/activation ops reuse the existing annett-o
  classes. A `Flatten`/`Relu`/`Gelu` with no annett-o subclass gets a new
  `Layer` subclass created, exactly as the code pipeline does.
- **IRI-safe naming.** Entry keys such as `org/model` and `capture_key`s such as
  `graph:<64 hex>` are sanitized: `/`/`:` become `-`, and each `Network` is named
  with a short 16-char digest of the capture key rather than the raw hash, so the
  generated IRIs stay valid.
- **IO individuals are connected to the chain.** Each `InputLayer` gets
  `nextLayer` edges to its direct consumers (bridged only across pure plumbing,
  never across dropped computations or weight placeholders); when a graph-signature
  output names a node that already became a layer (e.g. the final `nn.Linear`),
  that individual gains the `OutputLayer` class instead of a duplicate being
  created. `nextLayer`/`previousLayer` are inverse in the schema, so only one
  direction is written to avoid owlready2 double-counting each edge.

The bundled sample (`data/inventory_example`) is a classic fx-style trace; the
`TestExportCaptureLayout` cases in the test suite reproduce the `torch.export`
layout (inverted `op`/`type`, lifted weights, int64 mask ops, a `/` in the entry
key and a hash `capture_key`) so both shapes stay green.

## Task characterization

Task type is the only field not derivable from the capture. It comes from the
`laya` decision model, which needs its model files; the importer therefore keeps it
**off** by default (`use_decision_model=False`) so inventory imports run offline.
Pass `--use-decision-model` (CLI) or `use_decision_model=True` (API) to enable it.

## Requirements

`pydantic`, `owlready2` and `jsonschema` (see
`requirements/requirements-instantiate_annetto.txt`). If `jsonschema` is missing the
JSON Schema check is skipped and only the pydantic mirror validates the input — the
mirror uses `extra="forbid"`, so unknown keys are rejected either way.

## Tests

```bash
python -m pytest tests/ontology_population/test_inventory_importer.py
```

These run without any LLM, GPU or network.
