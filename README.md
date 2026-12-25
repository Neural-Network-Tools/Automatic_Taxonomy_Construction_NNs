# Automatic_Taxonomy_Construction_NNs
user-interactive application to answer questions about NN classification manifold, automatically classifies new input into the manifold thru papers, code, or bias &amp; weights

A method of Automatic Taxonomy Construction (ATC) for neural networks. This approach uses

Models Used:
* mxbai-embed-large
* ollama pull gemma3:27b-it-q4_K_M
* ollama pull deepseek-r1:32b-qwen-distill-q4_K_M

## Documentation

* [docs/inventory_import.md](docs/inventory_import.md) - import a **Neural Network Inventory** JSON (captured architecture / graph / parameters) directly into an annett-o ontology. No PDFs, no `*code_*.json`, no LLM required.
  * Quick start: `python scripts/inventory_example.py` (uses the bundled sample in `data/inventory_example/`), or point it at any directory: `python scripts/inventory_example.py /path/to/inventory_dir`.
  * General CLI: `python -m src.ontology_population.populate_inventory <inventory.json|dir> --output out.owl`

 
