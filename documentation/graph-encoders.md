# Graph Encoders (`src/graph_extraction/graphautoencoder`)

A learned model over *architecture graphs*, used as a similarity signal for taxonomy
clustering (`Cluster="cluster"`, `TypeOperator.Name="graph"`).

## `processing.py` — network JSON → tokenized graph

- `LAYER_MAPPING` is a hand-maintained vocabulary (~65 tokens) that normalizes layer
  names to integer ids, collapsing synonyms: `dense`/`linear`/`fullyconnectedlayer`/`fc`→5,
  all upsampling variants→15, all pooling-dimension variants→2/18/19/20/58,
  `attention`/`ssa`→39, `concatenate`/`concat`/`clonelayer`→36 (with a `TODO` noting
  clone ≠ concat), `batchnormalization`/`batchnorm`/`bn`→8, `rnn`/`simplernn`→46, etc.
  `REVERSE_MAPPING` inverts it (last key wins on collisions).
- `match_layer_name()` tries exact match, then **substring** match over the vocabulary —
  ordering of the dict therefore affects results.
- `parse_networks(json_str)` accepts either a single dict or a list, and two shapes:
  - legacy/FAIRnets: `{"name", "network":[{type,name,order}]}` → layers sorted by `order`,
    edges become the linear chain `(i, i+1)`;
  - Annett-o export: `{"name", "nodes":[{name, op, input, target, parameters}]}` →
    edges derived from `target` lists via a name→index map, and the **`op` field** (not
    `name`) is used as the token source.
- A layer token is resolved from the cleaned lowercase name; failure falls back to the
  generic `activation` token when `type == "activation"`, otherwise the **whole network is
  rejected** ("Rejecting network.") — an unmapped layer drops the architecture from the
  fixed-vocabulary model. Networks whose name contains `not` are also invalidated.
- `create_chain_graph()` builds a PyTorch Geometric `Data`:
  - fixed-vocabulary mode: `x` = integer token ids, bidirectional chain edges when no
    explicit `orders` are available;
  - text mode: `x` = BERT `input_ids` and `attention_mask` per node
    (`AutoTokenizer('bert-base-uncased')`, `max_length=32`, padded), edges from `orders`.

## `model.py`

- `GraphAutoencoder` — `nn.Embedding` + 4 `GCNConv(hidden)` + final `GCNConv(latent)`,
  with two decoders: `decode_adj()` reconstructs the adjacency by
  `sigmoid(bmm(z, zᵀ))` over a dense batch, and `decode_node()` (a `Linear`) predicts the
  original token per node. `forward()` also returns a graph-level embedding from
  `global_mean_pool`.
- `GraphBertAutoencoder` — same GCN stack but node features come from a frozen
  `BertModel('bert-base-uncased')` `pooler_output` passed through a `LayerNorm`;
  `encode()` returns `(z, bert_embedding)` and the node decoder predicts an embedding
  rather than a token id.
- Both files are duplicated verbatim at `src/taxonomy/model.py`.

## `inferenceutils.py`

- `load_dataset(path_or_json, selected_model)` → `(parsed, string_parsed, dataset)`;
  falls back to reading `./networks.json` from the **current working directory** when no
  JSON is passed.
- `loadModel(selected_model, device='cuda')` — `torch.load(..., weights_only=False)` of
  `test.pt` (fixed vocab) or `testbert.pt` (BERT variant) from the package directory.
  Unpickle-arbitrary-code risk, and the checkpoints must already exist.
- `get_embedding_dataset()` runs `model.encode` per graph under `torch.no_grad()` and
  returns per-graph records `{name, start, end, edge_index, embedding}`.

## `owlinference.py` — ontology → embeddings

- `convert_network_to_json(network)` walks `hasLayer`, sorts layers **alphabetically by
  name**, and emits `{"name", "nodes":[{op=class name, name, input=previousLayer names,
  target=nextLayer names, parameters}]}`. Alphabetical sorting destroys topological order
  for the legacy sequential fallback.
- `extract_layer_parameters(layer)` keeps only a fixed allow-list of data properties:
  `axes, value, dilations, group, kernel_shape, pads, strides, ceil_mode, layer_num_units`.
- `get_embedding(onto, modeltype='fixed', device='cuda')` iterates
  `onto.search_one(is_a=onto.ANNConfiguration).instances()` (the `search_one` +
  `.instances()` combination is a bug — it targets a single class object), converts each
  network, embeds it, and stores **`np.mean(embedding)`** — a *scalar* — per ANN name.
  The entire per-ANN body is wrapped in a bare `except: pass`, so failures silently omit
  architectures.
- Downstream (`create_taxonomy.create_level`) appends that scalar as one extra clustering
  dimension, so "graph clustering" is effectively 1-D k-means over mean latent norm.

## Behavioral constraints

- Requires `torch_geometric`, `transformers`, a CUDA device by default, and pre-trained
  `.pt` checkpoints committed in the package.
- `create_taxonomy.create_level()` logs `by default a graph will use kmeans` when a
  `graph` cluster type is used.
