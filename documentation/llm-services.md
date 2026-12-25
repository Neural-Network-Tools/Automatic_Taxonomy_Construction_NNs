# LLM & RAG Services

## `utils/llm_service.py` — the shared engine

### Backend selection
`USE_LLM_API` (env, default **false**) chooses between:

| | Embeddings | Generation |
| --- | --- | --- |
| local (default) | `OLLAMA_EMBEDDING_MODEL` (default `bge-m3`) | `OLLAMA_GENERATION_MODEL` (default `deepseek-r1:32b-qwen-distill-q4_K_M`) |
| API | `OPENAI_EMBEDDING_MODEL` (`text-embedding-3-small`) | `OPENAI_GENERATION_MODEL` (`gpt-4o-mini-2024-07-18`); `LLMQueryEngine` hard-codes this generation model regardless of env |

`OllamaClient` is configured with `temperature=0.2`, `seed=42`, `num_ctx=10000`
(all overridable via kwargs). `OpenAIClient` uses `temperature=0.2`,
`max_tokens=4096` and raises if no API key. Both expose `test_connection()`; the OpenAI
failure path raises the typed `LLMAPIError` with code `OPENAI_API_CONNECTION_ERROR`.
`load_environment_llm(**kwargs)` returns the configured client.

### `LLMQueryEngine` — hybrid retrieval over one JSON document file
1. `load_documents_from_json(json_file_path)` → LangChain Documents.
2. `semantically_chunk_documents(docs, embedder)` (LangChain `SemanticChunker`);
   `recursively_chunk_documents()` (RecursiveCharacterTextSplitter 1000/200) exists but
   is not used here.
3. **Dense index:** embeddings for every chunk, L2-normalized, `faiss.IndexFlatIP`
   (cosine). Embeddings are memoized in a **module-global** `embedding_cache` keyed by
   SHA-256 of the text, shared across all engines.
4. **Sparse index:** `BM25Okapi` over whitespace-split lowercase chunk text.
5. `retrieve_chunks()` runs both, then `merge_candidates()` sums
   `dense_score * DENSE_WEIGHT + bm25_score * BM25_WEIGHT` (both default 0.5) and sorts.
   If one side is empty the other is returned unweighted.
6. `assemble_context(chunks, token_budget)` dedupes by content hash, skips empty chunks,
   and stops at the first chunk that would exceed the budget — **budget is measured in
   whitespace words, not tokens**. A budget below 1500 is bumped to 3000 with a warning.
   Each chunk is prefixed with `### {section_header}`.
7. `query_structured(query, cls_schema, token_budget, max_chunks)` builds
   a `Goal / Query / Context```…``` `prompt and calls
   `llm.with_structured_output(cls_schema)`; the response must be an instance of the
   schema or a `ValueError` is raised.

### Module-level registry
`_engine_instances` maps **model name → one engine**. `init_engine(name, path)` creates
it only once, so a second JSON for the same ANN name is **ignored** — `run()` therefore
effectively RAGs only the first doc file registered for an ANN.
`query_llm(name, query, schema, …)` and `query_decision_model(name, prompt, answers)`
both raise if the engine was never initialized.

`query_decision_model()` wraps the **laya** `Router(device='cuda')`: it retrieves context
from the same engine and calls
`router.predict('QUERY: … CONTEXT: …', answers, model="english")`, where `answers` is a
choice spec like `{"answer": {"type":"choice","instructions":…,"criteria":[…] | {…}}}`.
This is the "small decision model instead of an LLM" path used for task
characterization; it requires CUDA.

## `utils/composite_llm_service.py`
`CompositeLLMQueryEngine` fans one query out over several `LLMQueryEngine`s, merges all
candidates by score, truncates to `max_chunks`, and reuses `engines[0]`'s context
assembler and LLM client. Used for cross-paper questions (its `__main__` demos an
`UserAnswer` schema with `SourceReference`s).

## `src/taxonomy/llm_generate_criteria.py`
Turns a natural-language request into the taxonomy criteria DSL:
`llm_create_taxonomy(query, ontology) -> OutputCriteria`. It uses
`load_environment_llm()`, a `PydanticOutputParser`/`OutputFixingParser` pair over
`OutputCriteria` (`criteriagroup: List[Criteria]`, `description`), and Neo4j vector
retrieval (`Neo4jVector`) of paper chunks for grounding; the long system prompts (which
enumerate supported `has*` properties and ops) are present in commented form for
iteration.

## `utils/llm_service_with_code.py` and `src/code_extraction/integration_llm_service.py`
Parallel variants of the same engine that additionally index code documents; used by
`tests/code_embeddings/*`, not by the `src/main.py` pipeline.

## `utils/pydantic_models.py` — response schemas
`LLMResponse[T]` generic wrapper with a single `answer` key, and concrete detail models:
`TermDefinition`, `TrainingSingleDetails/Response`,
`TrainingOptimizerDetails/Response` (optimizer names are a `Literal` enum incl.
`UNKNOWN`), `DatasetDetails`, `MultiDatasetResponse`, `ObjectiveFunctionResponse`,
`NetworkResponse`/`NetworkDetails`/`Architecture`/`Subnetwork`,
`TaskCharacterizationResponse`/`Details`, `RenamedFacetList`/`RenamedFacetLabel`
(used by `src/taxonomy/utils_tabular.py` to rename opaque facets).

## Duplicate copies of this module

`src/taxonomy/llm_service.py` and `src/code_extraction/integration_llm_service.py` are
older parallel copies of the same engine. In the `src/taxonomy` copy the large
taxonomy-criteria `system_prompt` is **active** (not commented) and `graphviz` is imported.
`src/mcp/ncatserver.py` does `from src.taxonomy import llm_service`, so which copy is in
play depends on the entry point, and the CLI pipeline and the MCP server can behave
differently.

## Prompt style used throughout
Every ontology-extraction prompt is assembled by
`OntologyProcessor.build_prompt(task, query, instructions, examples, extra_instructions)`
and always demands `{"answer": …}` JSON with few-shot examples. Answers are then read
with `utils/util.py::get_sanitized_attr(obj, "a.b.c")`, which returns `None` when the
string contains `no`/`none`/`null` — so hedged LLM answers are treated as missing data
rather than stored verbatim.
