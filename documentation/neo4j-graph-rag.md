# Neo4j Graph-RAG & MCP Servers

Two separate ways of getting the ontology into a property graph and querying it
in natural language.

## `src/graph_rag/insertion.py` — OWL → Neo4j

`import_rdf(session, url, rdf_format="RDF/XML", options=None, inline=False, file_contents="")`
runs, in order, against a `neo4j` driver session:

1. `MATCH (n) DETACH DELETE n` — **wipes the whole database**,
2. `DROP CONSTRAINT n10s_unique_uri` (fails harmlessly the first time),
3. `CREATE CONSTRAINT n10s_unique_uri FOR (r:Resource) REQUIRE r.uri IS UNIQUE`,
4. `CALL n10s.graphconfig.init({handleVocabUris:"SHORTEN", keepLangTag:false, handleMultival:"ARRAY"})`,
5. `CALL n10s.rdf.import.fetch($url, $format, $options)` — or
   `n10s.rdf.import.inline($file_contents, 'RDF/XML')` when `inline=True`.

Returns `summary.counters`. Requires the **n10s** Neo4j extension.
`__main__` reads `src/graph_rag/import/annett-o-0.1.owl` and calls an undefined
`neo4j_connection()` (it is defined in `graphRAG.py`, not imported) — the script does not run as-is.

Connection defaults are hard-coded in this module (`bolt://localhost:7687`,
`neo4j`/`neo4j`), and `graphbuilder.py` uses a different password (`neo4j`/`testtest`).
The Streamlit path instead reads `NEO4J_URI`/`NEO4J_USER`/`NEO4J_PASSWORD` via
`front_end/streamlit/neo4j_connection.py`.

## `src/graph_rag/graphRAG.py` — Cypher question answering

- `neo4j_connection()` returns `(Neo4jGraph, session, driver)` on
  `bolt://localhost:7687` with `neo4j`/`neo4j`.
- Two prompt templates are baked in and describe the graph as containing exactly three
  ontology instances — **AAE, GAN, Simple Classification** — which is stale relative to
  the architectures the pipeline actually produces today.
- `get_answer_for_question(graph, question, driver)` builds a
  `GraphCypherQAChain.from_llm(OllamaLLM("deepseek-r1:32b-qwen-distill-q4_K_M",
  temperature=0.0), …, allow_dangerous_requests=True)` (write-capable Cypher is enabled),
  invokes it with `{"schema": …, "query": question}`, reads `cypher_query.get("query")`,
  raises `ValueError` when that is empty, then re-invokes the chain with the context to
  phrase the answer.
- Two live bugs in this module: `get_schema_from_neo4j()` returns `graph.get_schema`
  (the **method object**, never called), and the manual step passes the whole
  `cypher_query` **dict** to `queryNeo4j()` instead of `cypher_query_string`. In practice
  the chain's own internal execution is what answers the question; the hand-rolled
  query/answer loop wrapped around it is broken.

## `src/graph_rag/graphbuilder.py` — PDF → knowledge graph (experimental)

`extract_knowledge_graph(file)` loads a PDF through **LLMSherpa** (expects
`http://localhost:5001/api/parseDocument`, `strategy="sections"`, OCR off), stores chunks
as `Neo4jVector` (index `research`, node label `article`, embeddings from
`OllamaEmbeddings('llama3.1:latest')`), then converts documents to graph documents with
`LLMGraphTransformer(llm=ChatOllama('llama3.1:latest'), strict_mode=True,
ignore_tool_usage=True)` and `add_graph_documents(baseEntityLabel=True, include_source=True)`.
`load_and_extract_pdf_files(path="./papers2")` loops all PDFs in that directory.
Note the typo `tmeperature=0` in the `ChatOllama` kwargs (silently ignored as `**kwargs`).
This path is not connected to `src/main.py`.

## Neo4j post-import normalization (done by the app, not this module)

`front_end/streamlit/importpage.py::import_ontology_to_neo4j()` re-implements the import
inline and then adds a `display_name` property to every node and relationship:

- `display_name = uri`,
- strip `http://w3id.org/annett-o/`,
- drop the leading `{md5hash}_` segment (`tail(split(..., '_'))` rejoin),
- relationships get `display_name = type(r)` with the `ns0__` prefix removed.

This is what the Cypher chat prompts and the Voila graph view rely on.

## `src/mcp/owlserver.py` — "OWL Server" (FastMCP)

Tools over an rdflib-parsed `.owl` in `./data/owl`:

| Tool | Behavior |
| --- | --- |
| `list_available_options()` | `{index: path}` of `data/owl/*.owl` |
| `load_selection(option)` | parses that file into module globals `g` (rdflib) and `onto` (owlready2) |
| `list_neural_networks()` | `{index: ANNConfiguration individual}` |
| `get_neural_network(option)` | `extract_subgraph()` BFS from the individual's IRI (subject and object directions) → JSON-LD |
| `sparql_query(query)` | arbitrary SPARQL over the loaded graph |

`load_selection` references `options` before it is assigned in that scope
(`list_available_options` builds a *local* dict), so loading by index fails until the
module-level `options` happens to exist.

## `src/mcp/ncatserver.py` — "NCAT Server" (FastMCP)

Exposes the *pipeline itself* as tools, with a module-global `options` list of directory
indexes and a configurable `paperpath` (default `data/more_papers`, overridable by
`sys.argv[1]`):

| Tool | Behavior |
| --- | --- |
| `list_available_titles()` | scrapes `metadata.title` from `**/*doc*.json` under `paperpath` → `{title: {annname, choice}}` (glob pattern `*doc*` predates the current `*_pdf.json` naming) |
| `list_available_directories()` | populates `options` (required to be called first) |
| `create_json_files(idx)` | runs `extract_filter_pdf_to_json` for every PDF in that directory |
| `query_about_paper(idx, query)` | `init_engine(name, first json)` then `query_llm(name, query, ChatResponse)` |
| `query_graph_database(query)` | `neo4j_connection()` + `get_answer_for_question()` |
| `create_ontology(idx)` | runs `main(annname, dir, use_user_owl=True, test_output_ontology_filepath='data/user/' + USER_OWL_FILENAME)` then inlines the resulting OWL into Neo4j via `import_rdf` |
| resource `ontology://appname` | returns `"NCAT Server"` |

`create_ontology` passes `test_output_ontology_filepath`, which in `main()` also makes
the *input* ontology load from that (possibly nonexistent) path — the join
`os.path.join('data/user/', 'data/userinput/user_owl.owl')` yields
`data/user/data/userinput/user_owl.owl`.

## `src/mcp/clienttest.py` — MCP client + agent loop

An stdio MCP client: `Configuration.load_config("src/mcp/servers_config.json")` (file is
not present in the repo), one `Server` per entry, `LLMClient` wrapping
`utils.llm_service.load_environment_llm()`, and a `ChatSession` that asks the LLM for a
structured `ChatResponse{response, tool_call{tool, arguments[]}, need_to_call_tool}`
and dispatches tool calls. `Configuration.api_key` is hard-coded to a dummy `'fff'`.
`front_end/streamlit/mcpconnection.py` drives this in the "MCP" page.
