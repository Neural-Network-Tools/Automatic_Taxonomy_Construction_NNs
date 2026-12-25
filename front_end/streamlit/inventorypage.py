"""Streamlit page for importing "Neural Network Inventory" JSON files.

An inventory JSON is a capture of a model's exported graph (``db_data.graph`` /
``db_data.graphs``) plus its modules and parameters (``db_data.network``). The
ontology it produces is the *same* ontology the code/model Import page writes to
(``data/userinput/user_owl.owl``), and it is pushed to Neo4j the same way, so the
two pages share ``_import_common`` and ``src.main.main()``.

The page differs from the code import only in what it accepts and what it can
preview: it validates the upload up front, shows which inventory entries a name
resolves to, and exposes the optional graph-pruning switch.
"""

import json
import os

import streamlit as st
import streamlit.components.v1 as components

from utils.exception_utils import *

from utils.logger_util import get_logger

from _import_common import (
    USER_INPUT_DIR,
    handle_file,
    import_ontology_to_neo4j,
    render_uploaded_archives,
    show_error,
)

logger = get_logger("inventorypage", max_logs=3)

# inventory keys are capture ids, so the UI name is matched loosely by the backend
_MATCH_HINT = (
    "The name is matched against inventory keys and entry names "
    "(exact, then substring, then fuzzy). Leave it empty to import every "
    "entry in the file."
)


def _describe_inventory(data: dict) -> list:
    """Summarise each inventory entry so the upload can be previewed before saving.

    :param data: the raw uploaded inventory JSON
    :return: one dict per entry with its key, name, module count and graph count
    """
    rows = []
    for key, entry in data.items():
        db = entry.get("db_data") or {}
        graphs = db.get("graphs") or {}
        rows.append(
            {
                "key": key,
                "name": entry.get("name", ""),
                "model_type": entry.get("model_type", ""),
                "modules": len(db.get("network") or []),
                "graphs": len(graphs) + (1 if db.get("graph") else 0),
                "params": entry.get("number_of_parameters"),
            }
        )
    return rows


def _load_uploaded_inventory(uploaded_file) -> dict | None:
    """Parse and structurally validate an uploaded inventory JSON.

    Returns None (after showing a specific error) when the file is not a usable
    inventory, so the pipeline is never started on something it cannot read.
    """
    try:
        data = json.loads(uploaded_file.getvalue().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        st.error(f"`{uploaded_file.name}` is not valid JSON: {e}")
        return None

    from src.ontology_population.inventory_models import looks_like_inventory

    if not looks_like_inventory(data):
        st.error(
            f"`{uploaded_file.name}` is not a Neural Network Inventory: expected an "
            "object whose values contain `db_data`. Files produced by the code "
            "extractors (`*_code_*.json`, `*_onnx_*.json`) are not inventories."
        )
        return None

    try:
        from src.ontology_population.inventory_models import validate_against_json_schema

        validate_against_json_schema(data)
    except ImportError:
        logger.warning("jsonschema unavailable; skipping schema check in the UI.")
    except Exception as e:
        st.error(f"`{uploaded_file.name}` failed schema validation: {e}")
        st.caption("The inventory was written by a newer capture format than this schema.")
        return None

    return data


def inventory_page():
    try:
        from src.main import main, remove_ann_config_from_user_owl

        st.markdown(
            "<h1 style='font-family: Arial, sans-serif; color: #fb8c00;'>"
            "Neural Network Inventory Import</h1>",
            unsafe_allow_html=True,
        )
        st.caption(
            "Upload a captured inventory JSON (graph + modules + parameters). It is "
            "added to the same ontology as the 📥 Import page - no code or PDF needed."
        )

        user_ann_name = st.text_input(
            "Enter the name of the neural network architecture (e.g., clipseg-rd64-refined):",
            help=_MATCH_HINT,
        )
        if user_ann_name:
            user_ann_name = user_ann_name.lower().strip()
            st.write(f"You entered: {user_ann_name}")
        else:
            st.write("Please enter a neural network architecture.")

        st.markdown(
            "<h1 style='font-family: Arial, sans-serif; color: #fb8c00;'>Upload</h1>",
            unsafe_allow_html=True,
        )

        uploaded_files = []
        with st.form(key="inventory_upload_form"):
            uploaded_files = [
                f
                for f in st.file_uploader(
                    "Choose an inventory JSON",
                    type=["json"],
                    accept_multiple_files=True,
                )
            ]
            col1, col2 = st.columns([3, 1])
            with col1:
                submit_button = st.form_submit_button(label="Import Inventory")
            with col2:
                use_user_owl = st.checkbox("Check to append to ontology", value=True)
            prune_plumbing = st.checkbox(
                "Prune shape/index/mask plumbing ops",
                value=False,
                help=(
                    "Off (default) keeps every graph op as a layer, matching the "
                    "PyTorch fx and ONNX imports. On drops view/reshape/mask style "
                    "ops and bridges the layer chain over them for a cleaner graph."
                ),
            )

        # preview each uploaded file, and stop the submit if any is unusable
        validated = {}
        for uploaded_file in uploaded_files:
            data = _load_uploaded_inventory(uploaded_file)
            if data is None:
                continue
            validated[uploaded_file.name] = data
            with st.expander(f"🔎 {uploaded_file.name}", expanded=True):
                rows = _describe_inventory(data)
                st.write(f"{len(rows)} inventory ent{'ry' if len(rows) == 1 else 'ries'}")
                for row in rows:
                    st.markdown(
                        f"- **{row['key']}** — name `{row['name']}`, type "
                        f"`{row['model_type']}`, {row['modules']} modules, "
                        f"{row['graphs']} graph(s), {row['params']} parameters"
                    )
                matched = [
                    row["key"]
                    for row in rows
                    if not user_ann_name
                    or user_ann_name in row["key"].lower()
                    or user_ann_name in (row["name"] or "").lower()
                    or (row["name"] or "").lower() in user_ann_name
                ]
                if user_ann_name and not matched:
                    st.warning(
                        f"'{user_ann_name}' matches no entry by name or substring - "
                        "every entry in this file will still be imported."
                    )
                elif user_ann_name:
                    st.info(f"Will import: {', '.join(matched)}")

        if "is_main_running" not in st.session_state:
            st.session_state.is_main_running = False

        if submit_button:
            if not uploaded_files:
                st.error("Please upload an inventory JSON file first.")
            elif not user_ann_name:
                st.error("Please enter a neural network architecture before uploading files.")
            elif len(validated) != len(uploaded_files):
                st.error("Fix the upload errors above before importing.")
            else:
                ann_path = os.path.join(USER_INPUT_DIR, user_ann_name)
                if os.path.exists(ann_path):
                    st.warning(
                        f"Files for architecture '{user_ann_name}' already exist. "
                        "Please choose a new architecture name"
                    )
                elif st.session_state.is_main_running:
                    st.warning("The processing is already running. Please wait until it's finished.")
                else:
                    os.makedirs(ann_path)
                    for uploaded_file in uploaded_files:
                        handle_file(uploaded_file, ann_path)

                    st.session_state.is_main_running = True
                    with st.spinner(
                        "Populating the ontology from the inventory. Please wait..."
                    ):
                        try:
                            main(
                                user_ann_name,
                                ann_path,
                                use_user_owl=use_user_owl,
                                prune_plumbing=prune_plumbing,
                            )
                        except (CodeExtractionError, PDFError, LLMAPIError, DatabaseError) as e:
                            show_error(e)
                        except Exception as e:
                            logger.error("An unexpected error occurred in main:\n\n", exc_info=True)
                            st.error(
                                "An unexpected error occurred during the process. Please try again."
                            )
                        finally:
                            st.session_state.is_main_running = False

                    info_placeholder = st.empty()
                    info_placeholder.info(
                        "Finished processing files. Now importing ontology into Neo4j..."
                    )
                    import_ontology_to_neo4j()
                    info_placeholder.empty()
                    st.success("Ontology successfully imported into Neo4j!")

        def _delete_ontology_for(arch: str) -> None:
            remove_ann_config_from_user_owl(arch)
            import_ontology_to_neo4j()

        render_uploaded_archives(
            USER_INPUT_DIR,
            on_delete_file=lambda arch, file_path: _delete_ontology_for(arch),
            on_delete_folder=_delete_ontology_for,
        )
    except Exception as e:
        logger.error(f"ERROR: {e}", exc_info=True)
        st.error("An unexpected error occurred. Please try again later. 🚨")

    animation_html = """
    <a href="http://100.102.166.78:8866/" target="_blank">
        <script src="https://unpkg.com/@dotlottie/player-component@2.7.12/dist/dotlottie-player.mjs" type="module"></script>
        <dotlottie-player src="https://lottie.host/756ea83b-4c33-4d3a-a2ac-3fa9050f1c8f/j7jKHC8GEv.lottie" background="transparent" speed="1" style="width: 300px; height: 300px" loop autoplay></dotlottie-player>
    </a>
    """
    st.markdown(
        "<h1 style='font-family: Arial, sans-serif; color: #fb8c00;'>Click below to view the graph in a new tab!</h1>",
        unsafe_allow_html=True,
    )
    components.html(animation_html, height=400)
