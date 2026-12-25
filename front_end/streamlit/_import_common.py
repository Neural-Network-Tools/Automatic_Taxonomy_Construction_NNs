"""Shared Streamlit helpers for the ontology import pages.

Both the code/model import page (``importpage.py``) and the Neural Network
Inventory page (``inventorypage.py``) write into the *same* ontology file
(``C.ONTOLOGY.USER_OWL_FILENAME`` -> ``data/userinput/user_owl.owl``) and push
that file to Neo4j the same way, so the upload/save/import plumbing lives here
instead of being duplicated per page.
"""

import os
import shutil
import time

import streamlit as st

from utils.logger_util import get_logger

logger = get_logger("import_common", max_logs=3)

# absolute path to data/userinput, independent of the current working directory
_STREAMLIT_DIR = os.path.dirname(os.path.abspath(__file__))
USER_INPUT_DIR = os.path.normpath(os.path.join(_STREAMLIT_DIR, "../../data/userinput"))
USER_ONTOLOGY_PATH = os.path.join(USER_INPUT_DIR, "user_owl.owl")


def show_error(e) -> None:
    """Render an application exception (or anything else) as a Streamlit error."""
    try:
        logger.error("Custom exception occurred", exc_info=True)
        error_data = (
            e.to_dict()
            if hasattr(e, "to_dict")
            else {
                "message": (
                    "An unexpected error occurred during the process. Please try again."
                )
            }
        )
        st.error(f"{error_data.get('message')}")
    except Exception as exc:
        logger.error(f"ERROR: {exc}", exc_info=True)
        st.error("An unexpected error occurred. Please try again later. 🚨")


def handle_file(uploaded_file, save_path: str) -> str:
    """Write an uploaded file into *save_path* and confirm it on screen.

    :param uploaded_file: a Streamlit UploadedFile
    :param save_path: directory to write into (created by the caller)
    :return: the path the file was written to
    """
    os.makedirs(save_path, exist_ok=True)
    file_path = os.path.join(save_path, uploaded_file.name)
    with open(file_path, "wb") as handle:
        handle.write(uploaded_file.getvalue())
    success_placeholder = st.empty()
    success_placeholder.success(f"{uploaded_file.name} saved!")
    time.sleep(2)
    success_placeholder.empty()
    return file_path


def import_ontology_to_neo4j(ontology_path: str = USER_ONTOLOGY_PATH) -> bool:
    """Replace the Neo4j graph with the contents of *ontology_path*.

    :param ontology_path: OWL file to import; defaults to the shared user ontology
    :return: True when the import ran without raising
    """
    try:
        from neo4j_connection import get_driver

        driver = get_driver()

        def queryNeo4j(driver, query):
            """Runs a single Cypher query."""
            with driver.session() as session:
                try:
                    session.run(query)
                except Exception as e:
                    logger.error(f"ERROR: {e}", exc_info=True)

        importQuery = f'CALL n10s.rdf.import.fetch("file://{ontology_path}", "RDF/XML");'
        queryNeo4j(driver, "MATCH(n) DETACH DELETE n;")
        queryNeo4j(driver, "DROP CONSTRAINT n10s_unique_uri;")
        queryNeo4j(
            driver,
            "CREATE CONSTRAINT n10s_unique_uri FOR (r:Resource) REQUIRE r.uri IS UNIQUE;",
        )
        queryNeo4j(
            driver,
            'CALL n10s.graphconfig.init({handleVocabUris: "SHORTEN", keepLangTag: false, handleMultival: "ARRAY"});',
        )
        queryNeo4j(driver, importQuery)
        queryNeo4j(
            driver,
            """
        MATCH (n)
        WHERE n.uri IS NOT NULL
        SET n.display_name = n.uri  
        """,
        )
        queryNeo4j(
            driver,
            """
        MATCH (n)
        WHERE n.display_name STARTS WITH 'http://w3id.org/annett-o/'
        SET n.display_name = replace(n.display_name, 'http://w3id.org/annett-o/', '');
        """,
        )
        queryNeo4j(
            driver,
            """
        MATCH (n)
        WHERE n.display_name IS NOT NULL
        SET n.display_name = reduce(s = '', x IN tail(split(n.display_name, '_')) | s + (CASE WHEN s = '' THEN '' ELSE '_' END) + x)
    """,
        )
        queryNeo4j(
            driver,
            """
        MATCH ()-[r]->()
        SET r.display_name = type(r)
    """,
        )
        queryNeo4j(
            driver,
            """
        MATCH (a)-[r]->(b)
        WHERE r.display_name IS NOT NULL
        SET r.display_name = REPLACE(r.display_name, 'ns0__', '')
    """,
        )
        return True
    except Exception as e:
        logger.error(f"ERROR: {e}", exc_info=True)
        st.error("An unexpected error occurred. Please try again later. 🚨")
        return False


def list_arch_dirs(user_data_dir: str = USER_INPUT_DIR) -> list:
    """Architecture folders currently held under the user input directory."""
    if not os.path.isdir(user_data_dir):
        return []
    return sorted(
        d for d in os.listdir(user_data_dir) if os.path.isdir(os.path.join(user_data_dir, d))
    )


def render_uploaded_archives(
    user_data_dir: str,
    on_delete_file,
    on_delete_folder,
    title: str = "View Uploaded Files",
) -> None:
    """Shared "View Uploaded Files" listing with per-file / per-folder delete buttons.

    :param user_data_dir: directory holding one folder per architecture
    :param on_delete_file: callable(arch, file_path) run before the file is removed
    :param on_delete_folder: callable(arch) run before the folder is removed
    :param title: heading shown above the listing
    """
    st.markdown(
        f"<h1 style='font-family: Arial, sans-serif; color: #fb8c00;'>{title}</h1>",
        unsafe_allow_html=True,
    )
    if not os.path.isdir(user_data_dir):
        st.warning("User input directory does not exist.")
        return

    arch_dirs = list_arch_dirs(user_data_dir)
    if not arch_dirs:
        st.info("No architectures found yet.")
        return

    for arch in arch_dirs:
        arch_path = os.path.join(user_data_dir, arch)
        with st.expander(f"📁 {arch}"):
            files = sorted(os.listdir(arch_path))
            if not files:
                st.write("No files uploaded yet.")

            for file in files:
                file_path = os.path.join(arch_path, file)
                file_mod_time = time.ctime(os.path.getmtime(file_path))
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.markdown(f"- **{file}**")
                    st.caption(f"Uploaded: {file_mod_time}")
                with col2:
                    if st.button(f"🗑️ Delete {file}", key=f"delete_{arch}_{file}"):
                        try:
                            on_delete_file(arch, file_path)
                        except Exception as e:
                            logger.error(f"ERROR: {e}", exc_info=True)
                        if os.path.exists(file_path):
                            os.remove(file_path)
                        st.success(f"Deleted `{file}` from `{arch}`")
                        st.rerun()

            if st.button(
                f"🧹 Delete entire `{arch}` folder", key=f"delete_folder_{arch}"
            ):
                try:
                    on_delete_folder(arch)
                except Exception as e:
                    logger.error(f"ERROR: {e}", exc_info=True)
                shutil.rmtree(arch_path)
                st.success(f"Deleted entire architecture folder: `{arch}`")
                st.rerun()
