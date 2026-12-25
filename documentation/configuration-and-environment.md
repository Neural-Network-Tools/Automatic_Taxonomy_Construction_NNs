# Configuration, Environment & Dependencies

## Environment variables

Read at import time (mostly via `python-dotenv` `load_dotenv(override=True)` in
`utils/llm_service.py`, so a `.env` at the repo root is picked up and **overrides** the
shell environment for that module).

| Variable | Default | Read by | Effect |
| --- | --- | --- | --- |
| `USE_LLM_API` | `false` | `utils/llm_service.py` | `true` → OpenAI backend; `false` → Ollama (local) |
| `OLLAMA_EMBEDDING_MODEL` | `bge-m3` | same | local embedding model |
| `OLLAMA_GENERATION_MODEL` | `deepseek-r1:32b-qwen-distill-q4_K_M` | same | local generation model |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | same | API embeddings |
| `OPENAI_GENERATION_MODEL` | `gpt-4o-mini-2024-07-18` | same | API generation (`LLMQueryEngine` ignores this and hard-codes the same value) |
| `OPENAI_API_KEY` | `""` | same | required when `USE_LLM_API=true`; `OpenAIClient` raises otherwise |
| `DENSE_WEIGHT` / `BM25_WEIGHT` | `0.5` / `0.5` | same | hybrid retrieval blend |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` | `bolt://localhost:7687` / `neo4j` / `neo4j` | `front_end/streamlit/neo4j_connection.py` | Neo4j driver |
| `DOTENV_PATH` | `<front_end/streamlit>/.env` | same | alternate `.env` location |
| `DB_USER`/`DB_PASSWORD`/`DB_HOST`/`DB_PORT`/`DB_NAME` | unset | `utils/model_db_utils.py` | Postgres DSN (`insert_model_components` etc., currently disabled in `main`) |
| `OUTPUT_OWL` | unset | `testgptinsert.py` | output ontology path for the smoke test |
| `KERAS_BACKEND` | set to `torch` | `src/taxonomy/create_taxonomy.py`, `src/mcp/ncatserver.py` | import-time side effect |
| `TF_CPP_MIN_LOG_LEVEL`, `TF_ENABLE_ONEDNN_OPTS` | `3`, `0` | `src/main.py`, `utils/suppress_init.py` | silences TensorFlow noise |

`src/graph_rag/graphRAG.py`, `src/graph_rag/insertion.py` and
`src/graph_rag/graphbuilder.py` **hard-code** their own Neo4j credentials instead of
reading the env (`neo4j`/`neo4j`, and `neo4j`/`testtest` in `graphbuilder.py`).

## Ontology path constants (`utils/constants.py`)

```python
Constants.ONTOLOGY.STABLE_ONTOLOGY_PATH     = data/owl/annett-o-stable.owl
Constants.ONTOLOGY.MID_DEMO_ONTOLOGY_PATH   = data/owl/annett-o-mid-demo.owl
Constants.ONTOLOGY.TEST_ONTOLOGY_PATH       = data/owl/annett-o-test.owl
Constants.ONTOLOGY.DEV_ONTOLOGY_PATH        = data/owl/annett-o-dev.owl
Constants.ONTOLOGY.BASE_ONTOLOGY_PATH       = data/owl/annett-o-schema.owl
Constants.ONTOLOGY.USER_OWL_FILENAME        = data/userinput/user_owl.owl
Constants.ONTOLOGY.NAMESPACE                = http://w3id.org/annett-o/
```

Release aliases accepted by `load_annetto_ontology`: `base`, `test`, `stable`,
`development`, `MID_DEMO`.

## Relative-path assumptions

Almost everything uses paths relative to the **current working directory**, not to the
package: `logs/`, `data/…`, `./networks.json`, `src/graph_extraction/graphautoencoder/test.pt`,
`./data/Annett-o/annett-o-0.1.owl` (in `create_taxonomy.main`). Several modules compensate
by inserting their parent directory into `sys.path`
(`create_taxonomy.py`, `owlinference.py`, `inferenceutils.py`, `llm_generate_criteria.py`,
`ncatserver.py`, `owlserver.py`) — run entry points from the repository root.

## Dependencies

`requirements.txt` is an aggregator over `requirements/requirements-*.txt`:
`doc_chunker`, `llm_service`, `owl` (`rdflib`, `owlready2`), `pdf_extraction`, `pytest`,
`instantiate_annetto`, `code_extraction`, `front_end`, `taxonomy_viz`, plus
`src/mcp/requirements.txt` and `huggingface_hub`.
`requirements-graph_viz.txt` is commented out.

Notable third-party requirements implied by the code (not all listed in one file):
`langchain*` (+ `langchain_classic`, `langchain_neo4j`, `langchain_experimental`),
`faiss-cpu`/`faiss`, `rank_bm25`, `ollama`, `openai`, `docling`, `fuzzywuzzy`
(`src/pdf_extraction`) alongside `rapidfuzz` (ontology population), `owlready2`, `rdflib`,
`networkx`, `pyvis`, `seaborn`, `graphviz`, `torch`, `torchvision`, `torch_geometric`,
`transformers`, `timm`, `keras`/`tensorflow`, `onnx`, `onnxruntime`, `scipy`, `sklearn`,
`laya` (the decision model), `mcp`, `neo4j`, `sqlalchemy`, `psycopg2`, `pandas`,
`dataframe_image`, `streamlit`, `fire`, `ipdb`, `dotenv`.

`utils/dynamic_imports.py::install_imports()` will `pip install` missing packages at
runtime if called.

## External services the running system expects

| Service | Default endpoint | Used by |
| --- | --- | --- |
| Ollama | local daemon | embeddings, structured generation, Cypher chat, criteria generation |
| Neo4j (+ **n10s** extension) | `bolt://localhost:7687` | RDF import, Cypher QA, graph visualization |
| Voila notebook server | `http://localhost:8866` | the 🧠 Ontology Graph iframe |
| LLMSherpa | `http://localhost:5001/api/parseDocument` | `src/graph_rag/graphbuilder.py` only |
| CUDA GPU | device `cuda` | `laya` `Router(device='cuda')`, `owlinference.get_embedding()` |
| Hugging Face Hub | internet | `timm`/`transformers`/`torchvision` model downloads |
| Postgres (optional) | env-driven | `utils/model_db_utils.py`, requires the Tailscale/WPEB network |

## Logging

`utils/logger_util.get_logger()` writes `logs/<name>_log_<YYYY-MM-DD_HH-MM>.log` and
prunes to the 3 most recent files per logger name. Because the timestamp has minute
granularity and handlers are only added once per process, calling `get_logger` twice in
one process reuses the first file. `logger.error` is wrapped to also print
`#################### An error was logged in '<name>'! ####################`.
Library noise is suppressed at import time by `utils/suppress_init.py` (imported by
`src/main.py`) and by ad-hoc `setLevel(logging.ERROR)` calls in `main`, `llm_service`,
`create_taxonomy`, and the PDF extractor.
