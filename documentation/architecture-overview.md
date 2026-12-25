# Architecture Overview

## What the system is

TaxonNeuro is an end-to-end pipeline that turns "stuff about a neural network"
(a paper, source code, or saved weights) into **individuals in an OWL ontology**
(Annett-o), and then builds a **taxonomy** over those individuals.

```mermaid
flowchart TD
    A["ANN package directory<br/>data/userinput/&lt;name&gt;/"] --> B{"artifact types"}
    B -->|"*.pdf"| C["PDF extraction<br/>src/pdf_extraction"]
    B -->|"*.py"| D["AST + torch.export<br/>src/code_extraction"]
    B -->|"*.onnx"| E["ONNX extractor<br/>utils/onnx_extractor"]
    B -->|"*.pb"| F["TF GraphDef extractor<br/>utils/pb_extractor"]
    C --> G["_pdf.json<br/>(LangChain Documents)"]
    D --> H["_code_*.json (RAG docs)<br/>_torch_*.json (compute graph)"]
    E --> I["_onnx_*.json"]
    F --> J["_pb_*.json"]
    G --> K["Ontology population<br/>src/ontology_population"]
    H --> K
    I --> K
    J --> K
    K --> L["Annett-o .owl<br/>data/userinput/user_owl.owl"]
    L --> M["Neo4j import (n10s)"]
    M --> N["Graph viz (Voila) + Cypher chat"]
    L --> O["Taxonomy generation<br/>src/taxonomy"]
    O --> P["faceted taxonomy CSV / JSON / GraphML / RDF"]
```

## The canonical entry point

`src/main.py::main(ann_name, ann_path, use_user_owl=True, ...)` performs, in order:

1. **ZIP handling** — if `ann_path` ends with `.zip`, `scripts/unzip_clean_repo.py`
   extracts it under `C.ONTOLOGY.USER_OWL_FILENAME/<ann_name>` (note: this joins a
   `.owl` path as if it were a directory — see known issues) and strips `.git`,
   `.gitignore`, `.gitattributes`.
2. **Validation** — `ann_path` must be a directory or a `ValueError` is raised.
   PDFs are globbed with `*.pdf`; if there are none a `PDFError` *would* be raised but
   the raise is commented out, so missing PDFs are silently tolerated.
3. **PDF stage** — only the **first** PDF is used (`ann_pdfs[0]`); a warning is logged
   when more than one exists. `extract_filter_pdf_to_json(ann_pdf, ann_path)` writes
   `<pdf_stem>_pdf.json` next to the PDF.
4. **Code stage** — `CodeExtractor().process_code_file(ann_path)` walks the directory
   recursively and writes per-file JSONs; it returns `pytorch_module_names`.
5. **Ontology selection** — three mutually exclusive sources:
   - `test_input_ontology_filepath` set → loads from `output_ontology_filepath`
     (a bug: the *output* path is used to load the *input*),
   - `use_user_owl=False` → `load_annetto_ontology(return_onto_from_release="stable")`,
   - otherwise → `data/userinput/user_owl.owl`.
6. **Schema initialization** — `initialize_annetto(ontology, logger)` mutates the
   ontology with extra classes/properties the pipeline depends on.
7. **Instantiation** — `instantiate_annetto(ann_name, ann_path, ontology, out_path,
   pytorch_module_names)`.
8. `__main__` block runs a hard-coded demo for `alexnet` under `data/owl_testing`.

The taxonomy section of `main()` is present but **commented out**, so running `main`
today does not produce a taxonomy. Taxonomy is reached instead through
`src/taxonomy/custom_taxonomy.py`, `src/taxonomy/create_taxonomy.py::main`,
or the MCP/Streamlit paths.

## Package map

| Path | Role |
| --- | --- |
| `src/main.py` | pipeline orchestrator |
| `src/pdf_extraction/` | PDF → markdown → sectioned LangChain `Document` JSON (Docling) |
| `src/code_extraction/` | Python AST traversal, PyTorch/TF detection, compute-graph dumping, RAG doc JSON |
| `src/ontology_population/` | Annett-o schema extension + individual instantiation; inventory importer |
| `src/taxonomy/` | criteria DSL, SPARQL/property-chain querying, clustering, taxonomy trees, tabular views |
| `src/graph_extraction/graphautoencoder/` | GCN / GraphBERT autoencoders producing graph embeddings used for clustering |
| `src/graph_rag/` | Neo4j connection, RDF → Neo4j import, Cypher QA chains, PDF → knowledge graph |
| `src/mcp/` | FastMCP servers (`owlserver.py`, `ncatserver.py`) exposing ontology + pipeline tools |
| `src/ontology/comparison/` | graph edit distance between ontology subgraphs; hierarchical clustering → ontology |
| `src/ontology/visualization/` | pyvis/networkx ontology instance visualization |
| `front_end/streamlit/` | the Streamlit app (Home, Chat, Import, Graph, Taxonomy, MCP) |
| `utils/` | shared services: ontology helpers, LLM/RAG, extractors, models, logging, constants |
| `scripts/` | repo-cleaning and helper utilities (dependency closure, unzip, inventory verification) |
| `tests/` | unittest suites plus scratch/experimental scripts (`tests/deprecated`, `tests/streamlit`) |
| `data/` | ontologies (`data/owl`), per-ANN fixtures, user uploads (`data/userinput`), outputs (`data/taxonomy`) |
| `tmp/` | scratch output for HuggingFace-sourced models |

## Two independent "population" modes

`OntologyProcessor.run()` auto-selects a mode, and the distinction is the single most
important behavioral fact in the repo:

| Mode | Trigger | Uses generation LLM? | Uses laya decision model? | Source of layer structure |
| --- | --- | --- | --- | --- |
| **Inventory** | an inventory JSON is passed or discovered in `ann_path` | never | only if `use_decision_model=True` | `db_data.network` / `db_data.graph` |
| **Paper-driven** | `*pdf*.json` docs exist | yes | yes | LLM-extracted architectures + parsed code graph |
| **Code-only** | only `*code_*.json` exist | no (skips objective/dataset/hyperparameter passes) | yes | parsed compute graph JSON |

The `use_llm_generation` parameter is tri-state: `None` = auto-detect as above,
`True` = force LLM, `False` = force code-only.

## Naming and identity behavior

Every individual created by `OntologyProcessor` is named
`{ann_config_hash}_{instance-name-lowercased-dashed}`, where `ann_config_hash` is
`md5(ann_config_name)[:8]`. This gives per-architecture namespacing inside one shared
ontology and lets `remove_ann_config_from_user_owl()` strip an architecture by
splitting on the first `_` and matching the remainder. Reading a name back for LLM
prompts goes through `_unformat_instance_name()` (Title Case, spaces).

## State and side effects to expect

- **Files written:** `<pdf>_pdf.json`, `<py>_code_N.json`, `<py>_<Model>_torch_N.json`,
  `<onnx>_onnx_N.json`, `<pb>_pb_N.json`, the target `.owl`, `logs/<name>_log_<ts>.log`,
  `data/taxonomy/faceted/**.csv`.
- **External services:** Ollama (embeddings + generation, default), OpenAI (if
  `USE_LLM_API=true`), Neo4j (`bolt://localhost:7687`), optionally Postgres
  (`utils/model_db_utils.py`, requires Tailscale/WPEB network), the laya `Router`
  on `cuda`, and a GAT/ViT HuggingFace download path.
- **Process-global mutation:** `init_engine` caches one `LLMQueryEngine` per ANN name in
  a module-level dict; `llm_service.embedding_cache` is a global in-memory embedding cache;
  `create_taxonomy.py` stores `classmapping`/`propertymapping` as module globals.
- **Hard dependency on CUDA** in several places (`Router(device='cuda')`,
  `owlinference.get_embedding(device='cuda')`), so CPU-only machines will fail there.
