# Front End — the Streamlit app (`front_end/`)

Run from the repository root (`streamlit run front_end/streamlit/app.py`); several paths
in these files are relative to the CWD (`data/…`, `logs/…`).

## Navigation (`app.py`)

Sidebar selectbox with six pages, all rendered inside a broad `try/except` that shows a
generic error banner:

| Page | Module | Behavior |
| --- | --- | --- |
| 🏠 Home | `app.py::home_page` | static project blurb (UNR capstone, Team 3 contributors, advisors, resources), embeds `front_end/streamlit/data/images/Taxon_Neuro_image.png` as base64 linked to the GitHub repo |
| 🤖 Chat with AI | `LLMchat.py::chat_page` | natural-language Cypher QA over Neo4j |
| 📥 Import | `importpage.py::import_page` | upload / HuggingFace import / pipeline run / delete |
| 🧠 Ontology Graph | `graphvis.py::display_graph` | `<iframe>` of a Voila notebook at `http://localhost:8866` |
| 📊 Taxonomy Generator | `taxonomyvis.py::taxonomy_page` | generic + custom taxonomy tables |
| MCP | `mcpconnection.py::mcp_connector` | chat through the MCP client/agent loop |

A deploy button is hidden with injected CSS; the Import page also embeds a Lottie
animation whose link opens a hard-coded Tailscale IP (`http://100.102.166.78:8866/`).

## Import page (`importpage.py`)

- Text input for the architecture name (lower-cased). Files are accepted only for
  `py`, `pdf`, `pb`, `onnx` and saved under `data/userinput/<name>/`.
- Checkbox **"Check to append to ontology"** → `use_user_owl` (default True), i.e. append
  to the shared `data/userinput/user_owl.owl` rather than start from the stable release.
- **Hugging Face import:** `utils/huggingface_utils.get_models(search)` (top 10 by
  downloads, paginated 5 per page) → `download_model_and_make_source_code()` does **not**
  upload source; it builds a synthetic one-file module
  (`pipeline(tag, model=id, torchscript=True, return_dict=False)` then `model =
  pipeline.model`, `use_cache=False`) and hands it to the pipeline as a fake uploaded file.
  Text-generation models also get `generation_kwargs={"use_cache": False}`. This is why
  `data/userinput/*/openai-community_gpt2.py` and the `timm_*`/`google_*` files exist.
- `main(name, path, use_user_owl=…)` is invoked synchronously behind a spinner, guarded by
  `st.session_state.is_main_running` so a double submit cannot start two runs.
  `CodeExtractionError`, `PDFError`, `LLMAPIError`, `DatabaseError` are rendered through
  `show_error()` using `AppError.to_dict()`; everything else becomes a generic message.
- After `main` finishes, `import_ontology_to_neo4j()` wipes and re-imports the whole
  ontology and adds `display_name` properties (see the Neo4j doc).
- **Deletion:** per-file and per-folder delete buttons call
  `main.remove_ann_config_from_user_owl(arch)` (which strips the matching
  `ANNConfiguration` and saves the OWL back), re-import to Neo4j, then delete the file or
  `shutil.rmtree` the folder. The per-file handler references `e` outside its `except`
  block, so failures there raise `NameError`.

## Chat page (`LLMchat.py`)

- Instance names come from `front_end/instances.py::list_of_class_instances()` — the
  `ANNConfiguration` individuals of `data/userinput/user_owl.owl`, stripped of the
  `user_owl.` prefix and the leading hash segment. With no instances the page shows an
  explanatory card and a Rickroll video button.
- Two-stage LLM flow on a `Neo4jGraph` + the configured client:
  1. **validation chain** — prompt asks whether the question is on-domain, well-formed and
     answerable, ending with exactly `✅ This is a valid question.` or
     `❌ This is not a valid question.`;
  2. **Cypher generation** — prompt embeds the exact instance-name list and example
     `MATCH … display_name = "instance_name" … [r*1..5] … UNION ALL` queries.
- `<think>…</think>` blocks are stripped from model output before display.

## Taxonomy page (`taxonomyvis.py`)

"Generate Taxonomy" reads `data/taxonomy/faceted/generic/generic_taxonomy.csv` (which is
only produced if the commented-out taxonomy block in `src/main.py` is enabled).
A free-text query + "Generate Custom Taxonomy" calls
`src/taxonomy/custom_taxonomy.generate_custom_taxonomy()` and then reads
`data/taxonomy/faceted/custom/user_custom_taxonomy.csv`. Distinguishes
`FileNotFoundError` ("the Taxonomy was not found"), `EmptyDataError`, and unexpected
errors, and prints full exceptions for debugging.

## Graph page (`graphvis.py`)

Pure iframe embed of `http://localhost:8866` — the ontology visualization notebook served
by Voila (produced by `src/ontology/visualization/graph_viz.py` / `graph_viz_testing.py`).
Nothing here starts that server.

## `neo4j_connection.py`

`get_neo4j_credentials()` reads `NEO4J_URI`/`NEO4J_USER`/`NEO4J_PASSWORD` from a `.env`
located two directories up (overridable with `DOTENV_PATH`), defaulting to
`bolt://localhost:7687` / `neo4j` / `neo4j`; `get_driver()` returns a configured
`neo4j.Driver` with `basic_auth`.

## `src/ontology/visualization/graph_viz.py` (what the iframe shows)

Builds a `pyvis` network from ontology instances: colors are assigned per top-level class
using a deterministic SHA-256 index into a 20-color seaborn `inferno` palette
(`SEED = 42`, memoized in `CLASS_COLOR_MAP`), instance relations are recursively expanded
to a depth of 3, names are cleaned by dropping the module prefix, and `DUMP_JSON`
optionally writes the relation tree to JSON.
