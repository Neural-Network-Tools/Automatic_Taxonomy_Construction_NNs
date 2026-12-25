# Ontology Population (`src/ontology_population`)

This is the heart of the system: it mutates an Annett-o OWL ontology with individuals
that describe the architecture being processed.

## `initialize_annetto.py` — schema patching

`initialize_annetto(ontology, logger)` applies a fixed list of schema mutations, each
individually wrapped in `try/except` so a partial failure never aborts the run:

| Step | Effect |
| --- | --- |
| `add_has_weight_initialization` | object property `hasWeightInitialization` (TrainingSingle → WeightInitialization) |
| `add_new_task_characterizations` | subclasses `Self-Supervised Classification`, `Unsupervised Classification` of `TaskCharacterization` |
| `add_activation_function_layer_subclass` | subclass `ActivationFunctionLayer` of `Layer` |
| `remove_annetto_default_anns` | deletes the seeded individuals `GAN`, `AAE`, `simple_classification` (marked `# TODO: Not working`) |
| `add_source_data_property` | generic `sourceData : string` |
| `add_definition_data_property` | generic `definition : string` |
| `un_functional_activation_function` | removes `owl:FunctionalProperty` from `hasActivationFunction` so a layer can have several activations |
| `subclass_network_with_parent` | subclass `ParentNetwork` of `Network` |
| `add_total_network_params` | `total_network_params : int` on `Network` |
| `add_inventory_network_properties` | ~19 `Network`-level capture/provenance props (see inventory doc) |
| `add_inventory_layer_properties` | 8 `Layer`-level capture props |

All Annett-o classes live in namespace `http://w3id.org/annett-o/`
(`utils/constants.py::Constants.ONTOLOGY.NAMESPACE`).

## `populate_annetto.py::OntologyProcessor`

### Construction & validation
Rejects non-string ANN names, non-`Ontology` objects, non-directory `ann_path`, and
output paths that do not end in `.owl`. Bad `pt_network_names` are downgraded to `[]`
with a warning rather than an error.

### Instance identity
`_format_instance_name()` → `md5(ann_config_name)[:8]_<name-with-dashes>`.
`_sourceData` is stamped on instances with one of `user`, `code`, `llm`, `default`,
recording provenance (human-supplied name vs extracted from code vs LLM-invented vs
boilerplate plumbing).

### Fuzzy type resolution (the key heuristic)
Layer `op_type` strings are matched against three curated vocabularies from
`utils/known_layer_types.py` (`check_actfunc`, `check_pooling`, `check_norm`) at
**score ≥ 70** (`rapidfuzz.fuzz.ratio`), and against the ontology's existing subclasses.
When no subclass matches, a **new subclass is created and cached** for the rest of the
run, so the ontology grows to accommodate unseen layers.

Losses/regularizers/task types match at threshold **90**; `hasTaskType`/`hasLayer`/`hasLoss`
are constants exported by `src/taxonomy/criteria.py`.

`_fuzzy_match_class(name, classes, threshold)` and `_fuzzy_match_list(name, names,
threshold)` are the two matching helpers; both lowercase and map back to original casing.

### Layer instantiation: `_process_layer_nodes()`
Two passes over the node list:

**Pass 1 — individuals.** For each node:
1. skip empty names / missing `op_type`;
2. if `layer_hint` present → instantiate that exact class (creating it under `Layer` if
   missing) and skip fuzzy matching entirely;
3. activation hit → instance under `ActivationFunction` (or `ActivationFunctionLayer`
   when `actfunc_flag=False`), recorded with `layer_type="activation"`;
4. pooling hit → under `PoolingLayer`;
5. norm hit → under `BatchNormLayer`;
6. otherwise → best-matching `Layer` subclass (created if none).
   `num_params` becomes `layer_num_units`; a warning is logged when absent.
Afterwards `_add_layer_capture_properties()` attaches fx/type/target/shape/dtype/param-name
metadata when present.

**Pass 2 — topology.** `previousLayer` and `nextLayer` are asserted from the node's
`input`/`output`. Activation functions are treated as *transparent* by default
(`actfunc_flag=True`):
- edges to/from an activation node are not asserted as layer↔layer links;
- when a layer's successor is an activation, `ActivationLayer` is created as a subclass
  named **after the activation node**, `hasActivationFunction` is asserted, and
  `_reassign_layer_linkage()` recursively walks past runs of consecutive activations to
  connect the nearest real layers in both directions.

Note: `_instantiate_temp_act_class()` calls
`create_subclass(self.ontology, entity, self.ontology.subclass)` — passing the ontology's
`subclass` *method* as a parent, i.e. this helper is broken and is not used by `run()`.

### Network / subnetwork resolution: `_process_network()`
1. If LLM generation is enabled, prompt for architectures + subnetworks using the
   `NetworkResponse` pydantic schema (few-shot examples: AlexNet, PulseFormer,
   FlowNet-Z, GliderNet). Subnetwork = has its own loss / trained independently /
   explicitly described module, and should contain the word "network".
2. Subnetworks whose names contain `layer`, `layers`, `pool`, `pooling`, `activation`,
   or that are not flagged `is_independent`, are discarded.
3. Subnetwork names are fuzzy-matched (threshold **50**) against `pt_network_names`
   (PyTorch classes found in code) to pair paper-described networks with code-extracted
   graphs.
4. Four branches (printed as `case 1`…`case 4`) decide whether a `ParentNetwork`
   individual is created from the leftover PyTorch modules, and which names become
   `Network` individuals:
   - both lists non-empty → `ParentNetwork` from unused pt modules, subnetworks processed separately;
   - no subnetworks, pt modules, no matches → `ParentNetwork`, then re-process under the name `<ann> network`;
   - no subnetworks, pt modules, matches → `ParentNetwork` only;
   - subnetworks, no pt modules → `ParentNetwork` from all parsed code + subnetworks.
5. For each network individual: `_process_parsed_code()` (layers),
   `_process_objective_functions()` and `_process_task_characterization()`.

In code-only mode step 1 is skipped (`response = None`), which routes the logic through
the pt-modules-only branches.

### Objective functions: `_process_objective_functions()`
LLM returns `{loss:{name,definition}, regularizer:{name,definition}, objective}`.
`minimize` → `MinObjectiveFunction`, otherwise `MaxObjectiveFunction`; missing objective
defaults to `MinObjectiveFunction` with a warning. Wiring is
`Network -hasObjective-> obj -hasCost-> CostFunction -hasLoss-> Loss`,
`CostFunction -hasRegularizer-> Regularizer`. Definitions land in `definition`.

### Task characterization: `_process_task_characterization()`
Default path is the **laya decision model** (`query_decision_model`) with a fixed choice
set: adversarial, self/semi/supervised classification, unsupervised classification,
discrimination, generation, clustering, regression. The LLM variant
(`TaskCharacterizationResponse`) exists behind `use_llm=True`. The returned choice is
fuzzy-matched at threshold 90 against `TaskCharacterization` subclasses (created if new)
and linked with `hasTaskType`. Failures are swallowed by a bare `except` that logs a
warning and returns.

### Training strategy & datasets
`_process_training_strategy()` always builds the boilerplate chain
`ANNConfiguration -hasPrimaryTrainingSession-> TrainingStrategy -hasPrimaryTrainingSession->
TrainingSession -hasPrimaryTrainingStep-> TrainingSingle` (note the same property reused
at two levels). Then, only when LLM generation is on, `_process_training_single()`
extracts `batch_size`, `learning_rate_decay`, `learning_rate_decay_epochs`,
`number_of_epochs` as data properties — `learning_rate_decay` is linked **twice** by
accident — and calls `_process_dataset()`.

`_process_dataset()` creates per-dataset `DatasetPipe -joinsDataSet-> Dataset`,
`Dataset -hasLabels-> Labelset` (with `labels_count`), data properties
`data_description`, `data_doi`, `data_sample_dimensionality`, `data_samples`, and
links a `DataType` subclass when one fuzzy-matches. `trainingSingleHasIOPipe` connects
the TrainingSingle to the pipe.

### Deprecated / unused
`_process_layers()` (database-driven layer loading through `DBUtils`) is marked
DEPRECATED and calls `onn = None; onn.init_engine()` — it cannot run.
`_llm_process_layers()` only logs "not implemented yet".
`SplitOnCriteria` / `find_instance_properties` style code in `src/taxonomy` is the
older, superseded counterpart of the criteria DSL.

## `instantiate_annetto()` — public entry

Validates inputs, warns (does not fail) for missing/odd `pt_network_names`, constructs
`OntologyProcessor` and calls `run()`. Prints a completion line to stdout.

## `run()` — orchestration order

1. open the ontology context manager,
2. discover an inventory file (see inventory doc) — if found, delegate to `run_inventory()` and return,
3. require at least one `*pdf*.json` or `*code_*.json`, else `FileNotFoundError`,
4. set `use_llm_generation` from the presence of `*pdf*.json`,
5. require `ANNConfiguration` to exist,
6. `init_engine(ann_config_name, json)` for **every** doc JSON (paper *and* code) so RAG
   can answer later prompts,
7. create the `ANNConfiguration` individual (`sourceData="user"`),
8. attach `hasTitle` (one value — loop overwrites) and `hasPaperPath` data properties,
9. `_process_network()` then `_process_training_strategy()`,
10. log elapsed time and `save_ontology()` (RDF/XML).

Any exception in `run()` is logged with traceback and **re-raised**.

## `src/ontology_population/populate_annetto.py` CLI block

`if __name__ == "__main__"` supports `single_instantiation()` for a hard-coded list and
`mass_instantiation(root)` which iterates subdirectories of a root, saving to
`C.ONTOLOGY.TEST_ONTOLOGY_PATH` after each model (it reloads the ontology from `test`
once, then appends).
