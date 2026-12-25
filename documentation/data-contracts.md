# Data Contracts (the JSON formats that connect every stage)

Every stage of the pipeline communicates through files on disk. There is no database
or queue that carries the pipeline — the ANN *package directory* is the interface.

## The ANN package directory

```
data/userinput/<ann_name>/
├── paper.pdf
├── paper_pdf.json            # generated: paper sections
├── model.py
├── model_code_0.json         # generated: RAG-able code chunks
├── model_<Model>_torch_0.json# generated: pytorch compute graph
├── net.onnx
├── net_onnx_0.json           # generated: onnx compute graph
├── graph.pb
├── graph_pb_0.json           # generated: TF GraphDef compute graph
└── inventory.json            # optional: "Neural Network Inventory"
```

Filename *patterns* are load-bearing — the ontology populator selects files by glob:

| Glob | Consumed by | Meaning |
| --- | --- | --- |
| `{ann_path}/*pdf*.json` | `OntologyProcessor.run()` | paper documents → enables LLM mode, supplies titles |
| `{ann_path}/*code_*.json` | `OntologyProcessor.run()` | code documents → RAG context |
| `{ann_path}/**/*torch*.json` | `_process_parsed_code()` | PyTorch compute graph |
| `{ann_path}/**/*pb*.json` | `_process_parsed_code()` | TF compute graph |
| `{ann_path}/**/*onnx*.json` | `_process_parsed_code()` | ONNX compute graph |
| `{ann_path}/*{module}*.json` | `_process_parsed_code(module_names=…)` | per-PyTorch-module graph |
| `{ann_path}/*.json` probed for `db_data` | `_find_inventory_file()` | Neural Network Inventory |

## 1. Paper document JSON (`*_pdf.json`)

A **list** of LangChain `Document` dumps (produced by `src/pdf_extraction` and
`utils/document_json_utils.py`):

```json
[
  {
    "page_content": "## 1. Introduction\n…markdown body, header retained…",
    "metadata": {
      "section_header": "Introduction",
      "title": "Language Models are Unsupervised Multitask Learners",
      "type": "paper"
    }
  }
]
```

`title` and `section_header` are read back by:
`OntologyProcessor.run()._extract_titles_from_docs()` → `hasTitle` data property,
and by `LLMQueryEngine.assemble_context()` which prefixes each chunk with
`### {section_header}`.

## 2. Code document JSON (`*_code_N.json`)

Also a list of `page_content`/`metadata` objects, but `type` is one of
`python global`, `python class`, `python function`. Classes are summarized as
`"Functions: a, b, c"` rather than full source; functions keep their source with
4-space indentation converted to tabs and blank lines removed.

## 3. Compute-graph JSON (`*torch*`, `*pb*`, *onnx*, and the inventory adapter)

This is the shape `_process_layer_nodes()` requires:

```json
{
  "total_num_params": 123456,
  "graph": {
    "node": [
      {
        "name": "conv1",
        "op_type": "Conv2d",
        "op": "call_module",
        "input": ["x"],
        "output": ["relu"],
        "attributes": {"weight": [64,3,3,3], "bias": [64]},
        "num_params": 1792,

        "layer_hint": "FullyConnectedLayer",
        "fx_type": "call_module",
        "target": "fc1",
        "dtypes": ["float32"],
        "input_shape": [1, 512],
        "output_shape": [1, 1000],
        "parameter_names": ["fc1.weight", "fc1.bias"],
        "buffer_refs": []
      }
    ]
  },
  "graph_signature": {"inputs": [...], "outputs": [...]},
  "graph_type": "exported",
  "torch_version": "2.x",
  "capture_key": "graph",
  "library": "torch",
  "execution": {"device": "cpu", "training": false, "...": true}
}
```

Field semantics used by the populator:

- `name` — required; blank names are skipped entirely.
- `op_type` — required; blank/absent nodes are skipped. Drives fuzzy type matching.
- `input` / `output` — node-name lists used to assert `previousLayer` / `nextLayer`.
- `num_params` — attached as `layer_num_units`, summed into `total_network_params`.
- `layer_hint` — **bypasses fuzzy matching** and names an existing Annett-o `Layer`
  subclass directly (used only by the inventory path).
- the capture keys (`fx_type`, `target`, `dtypes`, shapes, `parameter_names`,
  `buffer_refs`) — attached as `layerFxType`, `layerTarget`, `layerDtype`,
  `layerInputShape`, `layerOutputShape`, `layerParameterNames`, `layerBufferRefs`;
  absent for plain `*code_*.json` nodes (no-op).

## 4. Neural Network Inventory JSON

Validated by the pydantic mirror in `src/ontology_population/inventory_models.py`
against `nn_inventory_schema.json` (`extra="forbid"`):

```
{ "<key>": {
    "model_type": str, "name": str,
    "number_of_parameters": int,
    "parameter_in_order_files": [ParameterReference],
    "db_data": {
       "name", "library", "parameter_count_known",
       "network": [ {"name","type","parameters":[{"name","shape","dtype","requires_grad","id"}],"attributes"} ],
       "buffers": [...],
       "graph": { "nodes":[fx nodes], "graph_signature":{...}, "execution":{...}, ... },
       "graphs": { "<capture_key>": Graph },
       "capture_source": { "identity","source","revision","task","tensor_scope",
                           "checkpoint_bytes","metadata": {...}, ... }
    }
}}
```

Detection is deliberately loose: `looks_like_inventory()` only checks that some value
of the top-level dict is a dict containing `"db_data"`.

`inventory_models.to_parsed_code()` converts an entry into contract #3 above;
`entry_graphs()` returns the graphs; `module_param_summary()` rolls per-module
parameter counts/names up for the layer data properties.

## 5. Taxonomy artifacts

- **JSON** — recursive `TaxonomyNode` serialization (`serialize()`), where ontology
  objects become IRIs and classes become names.
- **GraphML** — same node data as JSON strings on graphml nodes.
- **RDF** — namespace `http://ncats.org/taxonomy#`, `TaxonomyNode` typed nodes with
  `hasChild`, `hasCriteria`, `hasSearchOperator`, `hasValueOperator` blank nodes.
- **Faceted dict** — `{ "<levelName>_level_<i>": {"criteria": Criteria,
  "splits": {splitKey: [annConfig names]}}}`, which `utils_tabular.py` pivots into the
  CSVs read by the Streamlit taxonomy page.

## 6. Other JSON written by the pipeline

`utils/owl_utils.save_ontology()` writes RDF/XML; `src/ontology/visualization` may dump
relationship JSON (`DUMP_JSON`); `src/pdf_extraction` has a
`write_list_to_txt()` debug writer producing `---`-separated plain text.
