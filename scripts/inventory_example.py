#!/usr/bin/env python3
"""Small end-to-end example: inventory JSON directory -> annett-o ontology.

Point this at a directory that contains a "Neural Network Inventory" JSON file
(a *.json whose top-level entries each carry a db_data object) and it will:

    1. locate + validate the inventory file inside that directory,
    2. build a fresh annett-o ontology from the base schema,
    3. populate ANNConfiguration / Network / Layer individuals from it,
    4. print a short summary of what was created,
    5. save the resulting .owl file.

Runs fully offline (no LLM, no decision model). Examples:

    # use the bundled sample inventory
    python scripts/inventory_example.py

    # point at your own directory (or a specific inventory.json)
    python scripts/inventory_example.py path/to/inventory_dir
    python scripts/inventory_example.py path/to/inventory_dir/networks_inventory.json

    # keep the generated ontology somewhere specific
    python scripts/inventory_example.py --output data/owl/inventory_example.owl
"""

import argparse
import os
import sys
from typing import List

# Make the project importable when run as `python scripts/inventory_example.py`
# from the repo root, without requiring PYTHONPATH to be set.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from owlready2 import Ontology

from src.ontology_population.initialize_annetto import initialize_annetto
from src.ontology_population.inventory_models import (
    Inventory,
    entry_parameter_count,
    load_inventory,
    to_parsed_code,
)
from src.ontology_population.populate_annetto import populate_ontology_from_inventory
from utils.annetto_utils import load_annetto_ontology
from utils.constants import Constants as C

# Constants paths are repo-relative, so resolve them against the repo root to let
# this script run from any working directory.
def _repo_path(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(REPO_ROOT, path)

# The bundled sample inventory lives here relative to the repo root.
DEFAULT_INVENTORY_DIR = _repo_path(os.path.join("data", "inventory_example"))
DEFAULT_OUTPUT = _repo_path(os.path.join("data", "owl", "inventory_example.owl"))
BASE_SCHEMA_PATH = _repo_path(C.ONTOLOGY.BASE_ONTOLOGY_PATH)


def _instance_names(ontology: Ontology, class_name: str) -> List[str]:
    """Names of every individual of an ontology class (empty if the class is absent)."""
    cls = getattr(ontology, class_name, None)
    if cls is None:
        return []
    return sorted(individual.name for individual in cls.instances())


def _preview(inventory: Inventory, prune_plumbing: bool = False) -> None:
    """Print what the importer found in the inventory, before touching the ontology."""
    print(f"Inventory entries: {len(inventory)}")
    for key, entry in inventory.items():
        graphs = to_parsed_code(entry, prune_plumbing=prune_plumbing)
        total_layers = sum(len(doc["graph"]["node"]) for doc in graphs)
        print(
            f"  - {key}: model_type={entry.model_type!r} "
            f"library={entry.db_data.library!r} "
            f"params={entry_parameter_count(entry)} "
            f"modules={len(entry.db_data.network)} "
            f"graphs={len(graphs)} layers={total_layers}"
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Populate an annett-o ontology from a Neural Network Inventory directory.",
    )
    parser.add_argument(
        "inventory_dir",
        nargs="?",
        default=DEFAULT_INVENTORY_DIR,
        help=(
            "Directory containing an inventory JSON (or a path straight to the "
            f"JSON file). Default: {DEFAULT_INVENTORY_DIR}"
        ),
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Where to write the populated .owl file. Default: {DEFAULT_OUTPUT}",
    )
    parser.add_argument(
        "--prune-plumbing",
        action="store_true",
        help=(
            "Ignore shape/index/mask graph ops and bridge the layer chain over "
            "them. Off by default, so every graph op is kept as a layer, like "
            "the PyTorch fx and ONNX extraction paths do."
        ),
    )
    args = parser.parse_args(argv)
    prune_plumbing = args.prune_plumbing

    # Resolve a relative inventory path against the repo root if needed so the
    # script works no matter the current working directory.
    if not os.path.exists(args.inventory_dir):
        candidate = _repo_path(args.inventory_dir)
        if os.path.exists(candidate):
            args.inventory_dir = candidate

    if not os.path.exists(args.inventory_dir):
        parser.error(
            f"Inventory path does not exist: {args.inventory_dir}\n"
            f"(tip: pass a directory containing an inventory JSON, or the file itself)"
        )

    # 1) locate + validate the inventory (works for a dir or a direct file path)
    print(f"Loading inventory from: {args.inventory_dir}")
    inventory = load_inventory(args.inventory_dir)
    _preview(inventory, prune_plumbing=prune_plumbing)

    # 2) fresh ontology from the pristine annett-o schema, with inventory
    #    data properties registered
    print(f"\nLoading base schema: {BASE_SCHEMA_PATH}")
    ontology = load_annetto_ontology(return_onto_from_path=BASE_SCHEMA_PATH)
    initialize_annetto(ontology, logger=None)

    # 3) populate (ann_name="" -> import every entry; decision model off -> offline)
    print(f"\nPopulating ontology -> {args.output}")
    populate_ontology_from_inventory(
        inventory=inventory,
        ontology=ontology,
        ontology_output_filepath=args.output,
        ann_name="",
        use_decision_model=False,
        prune_plumbing=prune_plumbing,
    )

    # 4) summary of what landed in the ontology
    print("\nCreated individuals:")
    for class_name in ("ANNConfiguration", "Network", "InputLayer", "OutputLayer"):
        names = _instance_names(ontology, class_name)
        print(f"  {class_name} ({len(names)}): {names}")

    # layers, reported with the annett-o class each was typed as
    layers = _instance_names(ontology, "Layer")
    print(f"  Layer ({len(layers)}):")
    for name in layers:
        instance = getattr(ontology, name, None)
        if instance is not None:
            print(f"    {name}  ->  {type(instance).__name__}")

    # 5) a couple of data-property values carried over from the inventory
    networks = _instance_names(ontology, "Network")
    if networks:
        sample = getattr(ontology, networks[0])
        print("\nCapture metadata on the first Network:")
        for prop in ("modelLibrary", "modelType", "torchVersion", "captureKey",
                     "total_network_params"):
            print(f"  {prop} = {getattr(sample, prop, None)}")

        print("\nLayer chain / activation links:")
        for layer_name in getattr(sample, "hasLayer", []):
            activations = [
                act.name for act in getattr(layer_name, "hasActivationFunction", [])
            ]
            nxt = [n.name for n in getattr(layer_name, "nextLayer", [])]
            print(
                f"  {layer_name.name}: next={nxt} activation={activations} "
                f"params={getattr(layer_name, 'layerParamCount', None)}"
            )

    print(f"\nSaved ontology to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
