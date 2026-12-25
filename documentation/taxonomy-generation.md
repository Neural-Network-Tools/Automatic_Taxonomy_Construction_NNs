# Taxonomy Generation (`src/taxonomy`)

Builds a hierarchy over the `ANNConfiguration` individuals that already exist in an
ontology. Nothing here creates ontology content — it only reads it.

## The criteria DSL — `criteria.py`

Three pydantic layers, plus constants:

```
Criteria(Name="level", Searchs=[SearchOperator…])
  SearchOperator(Name=<property>, Type=TypeOperator|None, Cluster="cluster"|"none",
                 Value=[ValueOperator…], HashOn="type"|"found"|"name"|"value")
    ValueOperator(Name=<property>, Op=…, Value=[str|int|float…])
    TypeOperator(Name=""|"kmeans"|"agg"|"graph", Arguments=[…])
```

Supported `Op` values: `sequal`, `none`, `range`, `scomp`, `leq`, `less`, `greater`,
`geq`, `name`, `has`. `TypeOperator` has a model validator requiring exactly 0 or 2
`Arguments` when a clustering name is used.

`OutputCriteria` (`criteriagroup: List[Criteria]`, `description: str`) is the schema the
LLM must return from `llm_generate_criteria.llm_create_taxonomy()`; one `Criteria` = one
taxonomy level.

## Reachability: `querybuilder.py`

- `find_paths_to_classes(onto)` (in `create_taxonomy.py`) BFS's from `ANNConfiguration`
  over **both** object and data properties, recording `classmapping` (class → incoming
  properties) and `propertymapping` (property → the path of properties that reaches it).
  `sameLayerAs` is explicitly ignored to break cycles. These are stored as **module
  globals** by `TaxonomyCreator.__init__` and read by `find_instances()`.
- `find_property_chain_to_property(onto, start, target_prop, max_depth)` returns every
  property-name chain from a start class to a triple using `target_prop`; when
  `target_prop is None` it returns all object properties.
- `query_generic(onto, prop, property_chain, filter_condition)` builds a SPARQL query
  over `default_world.as_rdflib_graph()`:
  `?config a ns0:ANNConfiguration . ?config (chain)* ?test . ?test ns0:{prop} ?value`
  with `GROUP_CONCAT`, and — if it returns nothing — re-runs the **same query reversed**
  (`?test (chain)+ ?config`) to cope with inverse-property modeling.
- `_map_vo_to_filter(vo, var)` compiles a `ValueOperator` into a SPARQL `FILTER`
  expression: `STRAFTER(str(?v), "http://w3id.org/annett-o/")` comparisons for
  `name`/`none`, raw `<`/`<=`/`>`/`>=` for numeric ops, `(v >= low && v <= high)` for a
  2-number `range`, `IN (…)` for a longer/non-numeric `range`, and
  `CONTAINS(LCASE(...))` for `scomp`/`sequal`.

## Two retrieval engines coexist

`create_taxonomy.py` contains both:

| Path | Used by |
| --- | --- |
| `querytacular(search, ontology)` → SPARQL via `query_generic` | the live `TaxonomyCreator.create_level()` |
| `find_instances()` / `find_instance_properties_new()` → owlready2 attribute walking with per-op comparisons | older path, still referenced by `get_property_from_ann_for_clustering()` and much commented-out code |

Both produce the same item dict: `{'type', 'value', 'name', 'found'}`.

## `TaxonomyCreator.create_taxonomy(format='json', faceted=False)`

1. `get_class_instances(ontology.ANNConfiguration)` → the population.
2. A `TaxonomyNode` root named `Top of Taxonomy` holds all names.
3. For each `Criteria` (level) in order: `create_level()` splits each current
   partition into child partitions, keyed by a **hash string of the matched values**.
   - `SearchOperator`s whose `Cluster` is `"cluster"` are handled first and separately;
   - the rest are queried with `querytacular` and hashed on `crit.HashOn`
     (`type`/`found`/`name`/`value`; missing keys log a warning);
   - the partition key is the comma-joined sorted set of hashes; empty key becomes
     `"empty"` on the child node.
4. Node children are appended, and:
   - `faceted=True` → **every** level re-splits the whole population, and
     `newsplits = [all ann configs]`, producing a faceted (cross-product) taxonomy;
   - `faceted=False` → single-member/trivial partitions are not expanded (leaf pruning).
5. Output format: `json` (`topnode.to_json()`), `graphml`, or RDF (default branch,
   `format='xml'`/`turtle` in namespace `http://ncats.org/taxonomy#`).

Returns `(topnode, facetedTaxonomy, output_string)`.

## Clustering as a split criterion — `clustering.py` + `create_level()`

For `Cluster="cluster"` operators:

- Feature vectors come from `querytacular` per ANN, one list per `ValueOperator`.
- If `TypeOperator.Name` contains `graph`, `_load_graph_embeddings(ontology)` lazily imports
  `src/graph_extraction.graphautoencoder.owlinference.get_embedding` and each ANN's scalar
  embedding is appended as an extra dimension
  (a mean of means — see graph-encoders doc). The import is deliberately lazy, so the
  taxonomy module itself is importable on machines without a matching
  `torch`/`torch_geometric` pair; only `graph` clustering needs it.
- String values are one-hot/"binary" encoded: a per-position vocabulary maps each distinct
  string to an index, each ANN's vector becomes a 0/1 bag, and vectors are **padded with
  `-1`** to the maximum width so ragged rows align.
- `kmeans` (and `graph`, which falls back to k-means with a warning) →
  `sklearn.cluster.KMeans(n_clusters=centroids)`; `agg` → `scipy` Ward linkage +
  `fcluster(..., criterion='maxclust')`. `centroids` comes from
  `TypeOperator.Arguments[0]` (default 10) and is clamped down to the number of
  observations with a printed warning. Zero-dimensional vectors skip clustering with a
  warning.
- The resulting bucket is hashed as `cluster_{id}_{method}_{values}` and appended as an
  item with `type: 'int'`.

`src/ontology/comparison/clustering.py` is a separate, older experiment: it turns a
`scipy` linkage matrix into a `ClusterNode` owlready2 ontology with `has_subcluster`
relations, and computes L1 distance matrices.

## Entry points that produce artifacts

| Entry | Behavior |
| --- | --- |
| `custom_taxonomy.generate_custom_taxonomy(query)` | loads `data/userinput/user_owl.owl` → `llm_create_taxonomy(query)` → `TaxonomyCreator(faceted=True)` → tabular view → writes `data/taxonomy/faceted/custom/user_custom_taxonomy.csv` |
| `create_taxonomy.main()` | loads `./data/Annett-o/annett-o-0.1.owl` (a path that does not exist in this repo) and runs a hand-written list of ~12 `Criteria` (dropout ranges, learning rate, ReLU presence, missing activation via `Op="none"`/`HashOn="found"`, L2 regularization, early stopping, task type, attention layer, residual connections, compound criteria) |
| `src/mcp/ncatserver.py` | exposes taxonomy creation as MCP tools |
| `front_end/streamlit/taxonomyvis.py` | reads the two CSVs; generic from `data/taxonomy/faceted/generic/generic_taxonomy.csv`, custom regenerated on demand |

## `utils_tabular.py` — human-readable pivoting

`create_tabular_view_from_faceted_taxonomy(taxonomy_str | taxonomy_fp, format, style)`
flattens the faceted dict into a pandas DataFrame and renders it with
`dataframe_image`. Helpers: `readable_facet_criteria()` turns an operator into
`name ∈ [a, b]`, `name ≤ x`, `name = x`, `Has name`, `name unspecified`, `name ~ "x"`,
`name clustered (kmeans)`; `format_model()` strips the
`http://w3id.org/annett-o/` prefix and un-hashes the `md5_name` prefix back into
Title Case; `format_characteristic()` shortens `cluster_*` facet names.

## Other taxonomy modules

- `agg_to_decisiontree.py` — PCA → Ward linkage → cut the dendrogram at a level from the
  top → fit a `DecisionTreeClassifier` to *explain* the clusters → print rules, confusion
  matrix, optional dendrogram/PCA plots. Imports `ace_tools_open` (a sandbox-only module),
  so it is not importable in a normal environment.
- `ontology_cluster_dendrogram.py` — BFS over an ANNConfiguration's graph collecting the
  **most specific** classes of every reachable individual, plus summed layer units, then
  clusters; feeds `agg_to_decisiontree`.
- `conversion.py` — one-off FAIRnets → Annett-o URI remapping (hard-coded relative file
  loads `fairnet.ttl`, `annett-o-0.1.owl`, and a partially filled `mapping` dict).
- `visualizeutils.visualizeTaxonomy(graphml)` — networkx spring layout of the taxonomy
  graphml with `annConfigs` node labels and `splitKey` edge labels; calls `plt.show()`.
- `visualize_taxonomy.py` — a standalone demo holding a **hard-coded graphml string**
  (an old AAE / GAN / `simple_classification` taxonomy that still uses the legacy
  `HasType` criteria schema) and rendering it. Imported by nothing.
- `model.py` — a **verbatim copy** of
  `src/graph_extraction/graphautoencoder/model.py` (GCN / GraphBERT autoencoders).
  Not imported by the taxonomy code; treat it as a stray duplicate.
