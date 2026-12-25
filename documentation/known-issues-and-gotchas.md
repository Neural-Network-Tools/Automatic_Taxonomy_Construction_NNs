# Known Issues, Gotchas & Dead Code

Collected by reading the code. Each item is **observed behavior**, with the file it lives
in. Nothing here has been changed — this document is a map of the terrain.

## Crashes you will hit

| Location | Behavior |
| --- | --- |
| `src/mcp/owlserver.py::load_selection` | references `options`, which is only ever built as a *local* in `list_available_options()` → `NameError` |
| `src/mcp/clienttest.py` | loads `src/mcp/servers_config.json`, which does not exist in the repo |
| `src/taxonomy/agg_to_decisiontree.py` | `import ace_tools_open` (a sandbox-only module) → unimportable locally; also imported by `ontology_cluster_dendrogram.py` |
| `src/taxonomy/create_taxonomy.py::createFacetedTaxonomy` | parameter is `topNode` but the body walks `topnode` (the module global from `main`) → `NameError` unless that global happens to exist; imported by `tests/Taxonomy` |
| `scripts/verify_user_file_inputs.py` | uses an undefined `prompt` variable (built string is named `full_prompt`) |
| `src/graph_rag/insertion.py::__main__` | calls `neo4j_connection()` which is defined in `graphRAG.py` and never imported |
| `utils/owl_utils` path `_instantiate_temp_act_class` (`populate_annetto.py`) | `create_subclass(self.ontology, entity, self.ontology.subclass)` passes the bound `subclass` **method** as a parent class |
| `front_end/streamlit/importpage.py` (per-file delete) | `except Exception:` then `logger.error(f"ERROR: {e}", …)` → `NameError` masking the real failure |
| `src/ontology_population/populate_annetto.py::_process_objective_functions` | `known_losses` is only assigned inside `if loss_name:`; a response with a regularizer but no loss raises `NameError` |
| `src/graph_rag/graphbuilder.py` | `ChatOllama(..., tmeperature=0)` typo → silently swallowed kwarg |

## Silent-wrong behavior

| Location | Behavior |
| --- | --- |
| `src/main.py` | `test_input_ontology_filepath` is accepted but the ontology is loaded from `output_ontology_filepath` instead |
| `src/main.py` ZIP branch | `os.path.join(C.ONTOLOGY.USER_OWL_FILENAME, ann_name)` treats a **`.owl` file path as a directory** |
| `src/mcp/ncatserver.py::create_ontology` | `os.path.join('data/user/', C.ONTOLOGY.USER_OWL_FILENAME)` → `data/user/data/userinput/user_owl.owl` |
| `src/main.py` | missing-PDF `PDFError` is commented out, so a package with no PDF proceeds quietly; only `ann_pdfs[0]` is ever read |
| `src/pdf_extraction/extract_filter_pdf_to_json.py` | path validation happens **after** the PDF has been loaded; `pdf_path.replace(".pdf", "_pdf.json")` replaces every occurrence in the string |
| `utils/llm_service.py::init_engine` | `_engine_instances` is keyed by ANN name and created once → the **first** JSON registered for an ANN wins, later `init_engine` calls for the same name are ignored even though `run()` calls it for every doc file |
| `LLMQueryEngine.assemble_context` | "token budget" counts **whitespace words**, and it stops at the first oversized chunk rather than skipping it; budgets under 1500 are silently raised to 3000 |
| `utils/known_layer_types.py::check_pooling` | missing comma after `"MaxPool1d"` concatenates it with `"MaxPool2d"` into a single bogus vocabulary entry |
| `utils/owl_utils.entitiy_exists` | unreliable because owlready2 returns `None` (no exception) for unknown entity names — the inventory code comments this and uses `getattr(...) + isinstance(...)` instead |
| `utils/pytorch_extractor.extract_graph` | edges come only from positional `args`; kwargs data-flow, and therefore some skip connections, are lost. `placeholder`/`get_attr`/`output` nodes get `op_type=None` and are then skipped by the populator |
| `utils/tensorflow_extractor.extract_tf_graph` | assumes a strictly linear `call()`; branches, `num_params`, and shared layers are not represented |
| `src/graph_extraction/graphautoencoder/owlinference.get_embedding` | `onto.search_one(is_a=…ANNConfiguration).instances()` targets a single class object; the per-ANN body is a bare `except: pass`; the "embedding" stored per ANN is `np.mean(embedding)` — a **scalar**, so graph clustering is 1-D k-means |
| `…graphautoencoder.processing.parse_networks` | an unmapped layer token causes the **entire network to be rejected**; `match_layer_name` falls back to arbitrary substring matching, so dict ordering changes results |
| `…owlinference.convert_network_to_json` | sorts layers **alphabetically by name**, discarding topological order for the sequential-edge fallback |
| `src/taxonomy/create_taxonomy.create_level` | ragged clustering vectors are padded with `-1`, which both skews distances and collides with legitimate negative values |
| `src/ontology/comparison/clustering.makeHierarchy` | computes `root_id = num_leaves + (num_leaves - 2)`, which is not the last merge for arbitrary linkage matrices |
| `populate_annetto._process_training_strategy` | uses `hasPrimaryTrainingSession` for both `ANNConfiguration→TrainingStrategy` and `TrainingStrategy→TrainingSession` |
| `populate_annetto._process_training_single` | links `learning_rate_decay` twice |
| `populate_annetto._process_network` | case 2 overwrites `networks_to_process` (the `ParentNetwork` instance list) with the string `"<ann> network"`, so the parent's own components are re-processed by name |
| `front_end/instances.py` + chat prompts | instance names are derived by dropping the first `_`-separated segment, which assumes the `{md5}_` prefix shape |
| `utils/annetto_utils.load_annetto_ontology` | owlready2 caches ontologies in a shared `default_world` unless a fresh `World` is used, so repeated loads in one process can merge individuals |

## Dead / duplicated code

- `src/taxonomy/model.py` is a **verbatim copy** of
  `src/graph_extraction/graphautoencoder/model.py`.
- `src/taxonomy/llm_service.py` and `src/code_extraction/integration_llm_service.py`
  duplicate `utils/llm_service.py`; `ncatserver.py` imports the `src/taxonomy` copy, whose
  big criteria `system_prompt` is active there but commented in `utils/`.
- `save_documents_to_json` / `load_documents_from_json` exist in
  `src/pdf_extraction/extract_filter_pdf_to_json.py`, `utils/document_json_utils.py`, and
  `tests/code_embeddings/utils/`. `write_list_to_txt` is defined **twice** in the
  extraction module (the second shadows the first).
- Deprecated and unusable as written:
  `OntologyProcessor._process_layers` (`onn = None; onn.init_engine()`),
  `_llm_process_layers` (logs "not implemented yet"),
  `CodeExtractor.check_pytorch` (documented DEPRECATED),
  `create_taxonomy.SplitOnCriteria` + `find_instance_properties*` (superseded by
  `querytacular`/`query_generic`), with large commented-out equivalents inline.
- `data/owl/buildhierarchicalnn.py` and `tests/taxonomy_exploration/` are earlier
  prototypes of the taxonomy builder.
- The whole taxonomy invocation inside `src/main.py` is commented out, so the CLI does not
  produce taxonomies today.
- `requirements.txt` comments out `requirements-graph_viz.txt`.
- `src/pdf_extraction/referenced_code(must cite later)/` is a citation-flagged reference
  folder, not imported.

## Security & operational notes

- `_CodeProcessor.extract_namespace` `exec()`s **arbitrary user Python** during
  extraction, and `loadModel` uses `torch.load(..., weights_only=False)` — both execute
  untrusted code if the input package is untrusted.
- `graphRAG.get_answer_for_question` builds a `GraphCypherQAChain` with
  `allow_dangerous_requests=True`, so generated Cypher may write.
- `src/graph_rag/insertion.import_rdf` and
  `front_end/streamlit/importpage.import_ontology_to_neo4j` run
  `MATCH (n) DETACH DELETE n` — **the entire Neo4j database is wiped on every import**.
- SPARQL/Cypher strings are built by f-string interpolation of user-supplied criteria
  values (`_map_vo_to_filter`, `query_generic`, the chat prompts).
- `utils/dynamic_imports.install_imports` performs `pip install` at runtime.
- `src/mcp/clienttest.Configuration.api_key = 'fff'` and hard-coded DB/Neo4j passwords
  (`neo4j`, `testtest`) are checked into the repo.
- `scripts/clean_repo.py::clean_directory` **deletes files** outside a dependency closure;
  `extract_dependencies` ignores its `output_dir` (the copy target is relative to the CWD).

## Fragile couplings to watch when editing

1. Filename patterns (`*pdf*.json`, `*code_*.json`, `*torch*`, `*pb*`, `*onnx*`) are the
   only contract between extraction and population; renaming outputs silently drops data.
2. `Constants.ONTOLOGY.USER_OWL_FILENAME` is used as both a file and (incorrectly) a
   directory.
3. Dropping any inventory-shaped JSON into an ANN package switches that package to
   inventory mode and ignores its paper/code JSONs.
4. `initialize_annetto()` must run before inventory population, or the capture data
   properties do not exist and `_get_data_property()` returns `None` (values are then
   quietly skipped rather than erroring).
5. Module-global state — `_engine_instances`, `embedding_cache`,
   `create_taxonomy.classmapping/propertymapping`, `ncatserver.options`,
   `graph_viz.CLASS_COLOR_MAP` — makes these modules non-reentrant within one process.
6. `CUDA` is hard-coded in the laya `Router` and graph-embedding paths; use
   `use_decision_model=False` / avoid `graph` clustering for CPU-only runs
   (`tests/ontology_population/test_ontology_population_no_llm.py` is the offline
   reference for that configuration).
