# Utilities, Scripts, Tests, and Data Layout

## `utils/` — shared services

### Ontology access

**`owl_utils.py`** — the owlready2 wrapper layer used everywhere. Behaviors worth knowing:

| Function | Behavior |
| --- | --- |
| `get_highest_subclass_ancestor(cls)` | walks `is_a` upwards, skipping non-classes and `owl.Thing`, always following the **first** parent |
| `get_class_parents(cls)` | direct `ThingClass` parents (docstring notes no class has more than one parent as of Feb 2025) |
| `get_domain_class`, `get_onto_object_from_str`, `is_subclass_of_class`, `is_subclass_of_any` | typed accessors that raise `TypeError` on wrong argument types |
| `get_object_properties_with_domain_and_range` | finds properties matching an exact domain+range pair |
| `create_subclass`, `create_cls_instance`, `create_class_data_property`, `create_class_object_property`, `create_generic_data_property` | schema mutation helpers |
| `assign_object_property_relationship`, `link_data_property_to_instance` | individual assertions |
| `get_all_subclasses`, `get_immediate_subclasses`, `get_class_instances`, `get_class_data_properties`, `get_class_object_properties`, `get_connected_classes`, `get_instance_property_values` | read helpers |
| `entitiy_exists(onto, name)` (sic) | presence check — **not reliable**: owlready2 returns `None` rather than raising for unknown names, which the inventory code works around with `getattr(...) + isinstance(...)` |
| `delete_ann_configuration`, `save_ontology` | removal / RDF/XML save |

**`annetto_utils.py`** — `load_annetto_ontology(return_onto_from_path | return_onto_from_release)`
with release aliases `development`, `test`, `base`, `stable`, `MID_DEMO`; passing both
arguments raises `ValueError`, a missing path raises `FileNotFoundError`. Also name
formatting helpers used for LLM prompts and tables: `int_to_ordinal`,
`split_camel_case` (acronym-aware: `CNNModel` → `CNN Model`), `thingclass_names_to_str`,
`comma_separate`, `make_thing_classes_readable`, plus fuzzy class-name helpers.

**`constants.py`** — one nested class `Constants.ONTOLOGY` holding every OWL path and the
namespace. `USER_OWL_FILENAME` is a **file** path
(`data/userinput/user_owl.owl`) yet is joined as a directory in `src/main.py`'s ZIP branch
and in `ncatserver.create_ontology`.

**`known_layer_types.py`** — three static vocabularies (`check_actfunc`, `check_pooling`,
`check_norm`) used as the fuzzy-match targets for layer classification. They include
FAIRnets-style names (`GAN_Discriminator_Sigmoid`, `AAE_Encoder_ReLU`) as well as the
torch activation/pooling/norm families. Note `check_pooling()` has a missing comma after
`"MaxPool1d"`, which string-concatenates it with `"MaxPool2d"` into one bogus entry.

### Extractors (also documented in code-extraction.md)
`pytorch_extractor.py`, `tensorflow_extractor.py`, `pb_extractor.py`,
`onnx_extractor.py`, `instantiate_dummy_args.py`.

### LLM / RAG
`llm_service.py` (primary), `llm_service_with_code.py`, `composite_llm_service.py`,
`doc_chunker.py` (semantic + recursive splitters), `document_json_utils.py`
(save/load LangChain documents), `pydantic_models.py` (all structured-output schemas),
`util.py` (`get_sanitized_attr`, `contains_negative_words`).

### Other utilities

| File | Behavior |
| --- | --- |
| `logger_util.py` | `get_logger(base_name, max_logs=3)` writes `logs/<name>_log_<timestamp>.log`, keeps only the 3 newest files per logger name, sets `DEBUG`, `propagate=False`, and monkey-patches `logger.error` to print a banner. Logger names in use: `main`, `code_extraction`, `instantiate_annetto`, `pdf_extraction`, `populate_inventory`, `inventory_models`, `model-db-utils`, `importpage`, `testgptinsert` |
| `exception_utils.py` | `AppError(message, code, context)` with `to_dict()`, subclasses `CodeExtractionError`, `PDFError`, `LLMAPIError`, `DatabaseError` — caught by the Streamlit import page |
| `suppress_init.py` | imported for side effects by `src/main.py`: silences TF (`TF_CPP_MIN_LOG_LEVEL=3`, `TF_ENABLE_ONEDNN_OPTS=0`) and hard-disables `faiss`, `tensorflow`, `onnx`, `onnxruntime` loggers |
| `model_db_utils.py` | Postgres access (`DB_USER`/`PASSWORD`/`HOST`/`PORT`/`NAME`) with `insert_model_components`, `insert_papers`, `model_to_paper`, `_fetch_layers`, `_fetch_all_models`, `insert_model`. Docstring says it only works from the WPEB machine on Tailscale. Commented out in `main()` |
| `huggingface_utils.py` | Hub search (`limit=1` / `limit=10` sorted by downloads) and `download_model_and_make_source_code()` which **synthesizes a Python file** that loads a model via `transformers.pipeline` instead of downloading source |
| `owl_utils`-adjacent `json_utils.py` | `get_json_value(key, filename)` returning the sentinel strings `"Key not found"` / `"File not found"` / `"Invalid JSON file"` |
| `join_unique_dir_util.py` | `join_unique_dir(dir, dir2)` creates `<dir>/<dir2>` with `_1`, `_2`, … suffix on collision |
| `dynamic_imports.py` | `install_imports([...])` — `pip install`s missing packages at runtime via `subprocess` |
| `constants.py`, `util.py` | see above |

## `scripts/`

| Script | Behavior |
| --- | --- |
| `unzip_clean_repo.py` | `unzip_and_clean_repo(zip, extract_to)` extracts a repo ZIP then recursively deletes `.git` dirs and `.gitignore` / `.gitattributes` files. Called from `main()` when `ann_path` ends in `.zip` |
| `clean_repo.py` | AST import-closure tooling: `resolve_import_path` (absolute & relative imports → candidate `.py`/`__init__.py` under the repo root), `find_dependencies(file, root)` (transitive local-only closure), `extract_dependencies(root, target)` (copies the closure **relative to the CWD** via `shutil.copy2(src, rel)` — the `output_dir` argument is commented out), `clean_directory(root, target)` (deletes everything outside the closure) |
| `unzip_clean_repo` + `clean_repo` combined intent | shrink a user-supplied GitHub ZIP down to the files needed for one entry-point script |
| `verify_user_file_inputs.py` | intended LLM gate ("is this document about neural networks?") over document JSONs using `ollama.chat(model='qwen2.5:32b')` with a pydantic format. Currently broken: references an undefined `prompt` variable and compares a boolean field to the string `"true"`. Not called anywhere |
| `write_annetto_structure.py` | dumps the ontology's class structure as an indented text tree: for `ANNConfiguration` it starts from `Network` and `TrainingStrategy`, recursing through connected classes (via object properties) and subclasses, listing `- Data Prop: name (atomic)`. A global `processed_classes` set prevents cycles; `OMIT_CLASSES` is an empty kill-switch |

## `tests/`

| Location | Content |
| --- | --- |
| `tests/Taxonomy/test_create_taxonomy.py` | `unittest` cases exercising `TaxonomyCreator.create_taxonomy()` with `hasLayer`/`hasTrainingOptimizer`/`hasOptimizer` criteria (present and absent properties), `faceted=True` split-key inspection and JSON output. The base schema ships no individuals, so each test copies `annett-o-schema.owl` to a temp file, loads it in a private owlready2 `World`, asserts three `ANNConfiguration`s (layers + a `TrainingStrategy → TrainingSession → TrainingSingle` optimizer chain) and patches `querybuilder.default_world` so the SPARQL queries see that world |
| `tests/ontology_population/test_ontology_population_no_llm.py` | the offline suite: patches `init_engine`, `_query_llm` and `_query_decision_model` so no Ollama/faiss/GPU is needed, and asserts the `use_llm_generation` tri-state behavior end-to-end (instance names are derived from `md5("fake")[:8]`) |
| `tests/ontology_population/test_inventory_importer.py` | inventory adapter tests (pydantic validation, `to_parsed_code`, type map, skipped ops) |
| `tests/code_embeddings/` | parallel code-RAG experiments (`code_extractor.py`, `code_rag_json.py`, `llm_service_code.py`, own `utils/`) — scratch, not the shipped pipeline |
| `tests/streamlit/` | copies of `app.py`, `LLMchat.py`, `graphpage.py` used while developing the UI |
| `tests/neo4j/neo4j_connect.py` | manual Neo4j connection check |
| `tests/pydantic/unit_test_dataset.py` | dataset schema exercises |
| `tests/deprecated/pytorch_parsing.py` | archived FX parsing experiments |
| `tests/front_end/test.py` | scratch UI test |

`testgptinsert.py` at the **repo root** is a runnable end-to-end smoke test of the
HuggingFace, code-only branch: writes an HF pipeline script, runs `CodeExtractor`,
`initialize_annetto`, `instantiate_annetto` with `pt_network_names`; reads an optional
`OUTPUT_OWL` env var and needs Hub access plus a reachable LLM backend.

## `data/`

| Path | Content |
| --- | --- |
| `data/owl/` | Annett-o releases referenced by `Constants.ONTOLOGY` (schema/base, test, dev, stable, mid-demo) |
| `data/owl/buildhierarchicalnn.py` | an early prototype `buildTaxonomy()` that queries classes/instances/subclasses/descendants by IRI wildcard — superseded by `src/taxonomy` |
| `data/more_papers/<ann>/` | paper fixtures: PDFs, `*_pdf.json` (e.g. `gpt2_t_pdf.json`), reference implementations (`graphnn_layers.py`, `modeling_bart.py`, `unet_parts.py`, …) used as pipeline inputs |
| `data/userinput/<name>/` | per-architecture uploads created by the Streamlit Import page; the many whimsical folder names (`layaisthebest4`, `thecatbrokemyback`, `bbbb…`) are manual test runs. `data/userinput/user_owl.owl` is the accumulating user ontology |
| `data/userinput/<name>/*.py` | HuggingFace-synthesized loader scripts (`openai-community_gpt2.py`, `timm_vit_…py`, `google_gemma-…py`) plus fixture code for `cgan_gan`, `dcgan`, `gat_gnn`, `resnet`, `unet_cnn`, `vae`, … |
| `data/taxonomy/faceted/{generic,custom}/` | the CSVs the Streamlit taxonomy page reads |
| `data/alexnet`, `data/resnet`, `data/gan`, `data/vae`, `data/owl_testing` | per-ANN fixtures (PDF + code + generated JSON) used by `__main__` blocks and tests |
| `tmp/` | scratch target for HuggingFace downloads (`userdatadir='./tmp'`) |
