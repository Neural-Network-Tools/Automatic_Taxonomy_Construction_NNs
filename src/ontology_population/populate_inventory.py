"""Import a "Neural Network Inventory" JSON file into an annett-o ontology.

Every entry of the inventory (schema: nn_inventory_schema.json) becomes one
ANNConfiguration individual; each captured graph (db_data.graph / db_data.graphs)
becomes one Network individual whose layers, parameters and connections come from
db_data.network and the graph topology. Capture/execution metadata is stored as
Network-/Layer-level data properties (see initialize_annetto.py).

Usage:
    python -m src.ontology_population.populate_inventory data/inventory.json

    # populate a fresh copy of the base annett-o schema
    python -m src.ontology_population.populate_inventory inventory.json \
        --base-schema --output data/owl/annett-o-inventory.owl

    # import a single entry, and allow the laya decision model for task type
    python -m src.ontology_population.populate_inventory inventory.json \
        --name resnet50 --use-decision-model
"""

import argparse
import os
from typing import Optional

from owlready2 import Ontology

from src.ontology_population.initialize_annetto import initialize_annetto
from src.ontology_population.populate_annetto import populate_ontology_from_inventory
from utils.annetto_utils import load_annetto_ontology
from utils.constants import Constants as C
from utils.logger_util import get_logger

logger = get_logger("populate_inventory", max_logs=3)

DEFAULT_ONTOLOGY_RELEASE = "test"


def resolve_ontology(
    ontology_path: Optional[str],
    base_schema: bool,
    init: bool,
) -> Ontology:
    """
    Load the ontology to populate.

    :param ontology_path: explicit .owl path, or None to use a release
    :param base_schema: use the pristine annett-o schema (no default individuals)
    :param init: apply initialize_annetto() (adds the inventory data properties)
    :return: the loaded Ontology
    """
    if ontology_path:
        if not os.path.exists(ontology_path):
            raise FileNotFoundError(f"Ontology file not found: {ontology_path}")
        ontology = load_annetto_ontology(return_onto_from_path=ontology_path)
    elif base_schema:
        ontology = load_annetto_ontology(
            return_onto_from_path=C.ONTOLOGY.BASE_ONTOLOGY_PATH
        )
    else:
        ontology = load_annetto_ontology(
            return_onto_from_release=DEFAULT_ONTOLOGY_RELEASE
        )

    if init:
        initialize_annetto(ontology, logger)
    return ontology


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Populate an annett-o ontology from a 'Neural Network Inventory' JSON file."
        )
    )
    parser.add_argument(
        "inventory",
        help="Path to the inventory JSON file, or a directory containing one.",
    )
    parser.add_argument(
        "--output",
        default=C.ONTOLOGY.TEST_ONTOLOGY_PATH,
        help=f".owl file to write (default: {C.ONTOLOGY.TEST_ONTOLOGY_PATH}).",
    )
    parser.add_argument(
        "--ontology",
        default=None,
        help="Existing .owl ontology to extend (overrides --base-schema/release).",
    )
    parser.add_argument(
        "--base-schema",
        action="store_true",
        help=f"Start from the pristine schema {C.ONTOLOGY.BASE_ONTOLOGY_PATH}.",
    )
    parser.add_argument(
        "--no-init",
        action="store_true",
        help="Skip initialize_annetto() (only if the properties already exist).",
    )
    parser.add_argument(
        "--name",
        default="",
        help="Import only the inventory entry matching this name.",
    )
    parser.add_argument(
        "--use-decision-model",
        action="store_true",
        help="Allow the laya decision model to pick the task characterization.",
    )
    parser.add_argument(
        "--no-schema-check",
        action="store_true",
        help="Skip JSON Schema validation of the inventory file.",
    )
    parser.add_argument(
        "--prune-plumbing",
        action="store_true",
        help=(
            "Ignore shape/index/mask graph ops (SKIPPED_OPS) and bridge the "
            "layer chain over them. Off by default, so every graph op is kept as "
            "a layer, the way the PyTorch fx and ONNX extraction paths do."
        ),
    )
    args = parser.parse_args(argv)

    if not os.path.exists(args.inventory):
        parser.error(f"Inventory path does not exist: {args.inventory}")
    if not args.output.endswith(".owl"):
        parser.error("--output must end with .owl")

    ontology = resolve_ontology(args.ontology, args.base_schema, not args.no_init)

    populate_ontology_from_inventory(
        inventory=args.inventory,
        ontology=ontology,
        ontology_output_filepath=args.output,
        ann_name=args.name,
        use_decision_model=args.use_decision_model,
        json_schema_check=not args.no_schema_check,
        prune_plumbing=args.prune_plumbing,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
