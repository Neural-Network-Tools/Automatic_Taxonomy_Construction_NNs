import streamlit as st
import streamlit.components.v1 as components

import os

from utils.exception_utils import *

from utils.logger_util import get_logger
from utils.huggingface_utils import get_model, download_model_and_make_source_code, get_models
from neo4j_connection import get_neo4j_credentials, get_driver

# upload / ontology / Neo4j plumbing is shared with the NN Inventory page
from _import_common import (
    USER_INPUT_DIR,
    handle_file,
    import_ontology_to_neo4j,
    render_uploaded_archives,
    show_error,
)

logger = get_logger("importpage", max_logs=3)
ITEMS_PER_PAGE = 5

# A global list to store success message placeholders
success_placeholders = []
st.session_state.first_import = True

if "page_number" not in st.session_state:
    st.session_state.page_number = 0

def import_page():
    try:
        import time
        import shutil
        from src.main import main, remove_ann_config_from_user_owl
        
        st.markdown("<h1 style='font-family: Arial, sans-serif; color: #fb8c00;'>Graph Visualization & File Upload</h1>", unsafe_allow_html=True)

        user_ann_name = st.text_input("Enter the name of the neural network architecture (e.g., alexnet):")
        if user_ann_name:
            st.write(f"You entered: {user_ann_name}")
            user_ann_name = user_ann_name.lower()
        else:
            st.write("Please enter a neural network architecture.")

        user_data_dir = USER_INPUT_DIR

        st.markdown("<h1 style='font-family: Arial, sans-serif; color: #fb8c00;'>Upload</h1>", unsafe_allow_html=True)
        
        uploaded_files = []
        with st.form(key='file_upload_form'):
            uploaded_files += st.file_uploader(
                "Choose files",
                type=["py", "pdf", "pb", "onnx"],
                accept_multiple_files=True
            )
            print(uploaded_files)
            # Create columns to place the checkbox and the submit button next to each other
            col1, col2 = st.columns([3, 1])
            
            with col1:
                submit_button = st.form_submit_button(label='Submit')
            
            with col2:
                use_user_owl = st.checkbox("Check to append to ontology", value=True)

        st.markdown("<h1 style='font-family: Arial, sans-serif; color: #fb8c00;'>Upload From Hugging Face</h1>", unsafe_allow_html=True)
        huggingface_submit_button = None
        huggingface_search = st.text_input("Enter Your Search For Huggingface: ")
        if huggingface_search != "":
            huggingface_search = get_models(huggingface_search)
            model_list = [search.id for search in huggingface_search]
            model_map = {search.id:search for search in huggingface_search}
            start_idx = st.session_state.page_number * ITEMS_PER_PAGE
            end_idx = start_idx + ITEMS_PER_PAGE
            page_items = model_list[start_idx:end_idx]
            #for model in page_items:
            #    st.code(model)
            

            with st.form(key="huggingface-search"):
                selected_model = st.radio(
                    label="Available Hugging Face Models",
                    options=page_items,
                    index=0  # Defaults to the first model in the list
                )


                huggingface_submit_button = st.form_submit_button(label="Process Selected Models")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("⬅️ Previous Page") and st.session_state.page_number > 0:
                    st.session_state.page_number -= 1
                    st.rerun()

            with col2:
                if st.button("Next Page ➡️") and end_idx < len(model_list):
                    st.session_state.page_number += 1
                    st.rerun()
        if huggingface_submit_button:
            selected_model = model_map[selected_model]
            filepath = download_model_and_make_source_code(selected_model,selected_model.id,userdatadir=user_data_dir)
            uploaded_files += [filepath]

        # Check if `main` is already running
        if "is_main_running" not in st.session_state:
            st.session_state.is_main_running = False

        # Track whether the process is running
        if "is_processing" not in st.session_state:
            st.session_state.is_processing = False

        if (submit_button or huggingface_submit_button) and uploaded_files:
            if not user_ann_name:
                st.error("Please enter a neural network architecture before uploading files.")
            else:
                ann_path = os.path.join(user_data_dir, user_ann_name)

                if os.path.exists(ann_path):
                    st.warning(f"Files for architecture '{user_ann_name}' already exist. Please choose a new architecture name")
                else:
                    os.makedirs(ann_path)

                    for uploaded_file in uploaded_files:
                        file_type = uploaded_file.name.split('.')[-1].lower()

                        if file_type in ["py", "pdf", "pb", "onnx"]:
                            handle_file(uploaded_file, ann_path)
                        else:
                            st.warning(f"Unsupported file type: {uploaded_file.name}")
                    
                    # Prevent running `main` again if it's already in progress
                    if st.session_state.is_main_running:
                        st.warning("The processing is already running. Please wait until it's finished.")
                    else:
                        # Mark the process as running in session state
                        st.session_state.is_main_running = True
                        st.session_state.is_processing = True
                        
                        # Show spinner
                        with st.spinner("Processing your files and generating ontology. Please wait..."):
                            try:
                                # Run the main function with the toggle value for use_user_owl
                                main(user_ann_name, ann_path, use_user_owl=use_user_owl)
                            except (CodeExtractionError, PDFError, LLMAPIError, DatabaseError) as e:
                                show_error(e)
                            except Exception as e:
                                logger.error("An unexpected error occurred in main:\n\n", exc_info=True)
                                st.error(f"An unexpected error occurred during the process. Please try again.")
                            finally:
                                # Mark that `main` has finished running
                                st.session_state.is_main_running = False
                                st.session_state.is_processing = False
                        
                                # Once processing is done, display info and import ontology to Neo4j
                                info_placeholder = st.empty()
                                info_placeholder.info("Finished processing files. Now importing ontology into Neo4j...")
                                import_ontology_to_neo4j()
                                info_placeholder.empty()
                                st.success("Ontology successfully imported into Neo4j!")

        def _delete_ontology_for(arch: str) -> None:
            remove_ann_config_from_user_owl(arch)
            import_ontology_to_neo4j()

        render_uploaded_archives(
            user_data_dir,
            on_delete_file=lambda arch, file_path: _delete_ontology_for(arch),
            on_delete_folder=_delete_ontology_for,
        )
    except Exception as e:
        logger.error(f"ERROR: {e}", exc_info=True)
        st.error(f"An unexpected error occurred. Please try again later. 🚨")

    animation_html = """
    <a href="http://100.102.166.78:8866/" target="_blank">
        <script src="https://unpkg.com/@dotlottie/player-component@2.7.12/dist/dotlottie-player.mjs" type="module"></script>
        <dotlottie-player src="https://lottie.host/756ea83b-4c33-4d3a-a2ac-3fa9050f1c8f/j7jKHC8GEv.lottie" background="transparent" speed="1" style="width: 300px; height: 300px" loop autoplay></dotlottie-player>
    </a>
    """
    # animation_html = """ for testing
    # <a href="http://172.24.218.133:8866/" target="_blank">
    #     <script src="https://unpkg.com/@dotlottie/player-component@2.7.12/dist/dotlottie-player.mjs" type="module"></script>
    #     <dotlottie-player src="https://lottie.host/756ea83b-4c33-4d3a-a2ac-3fa9050f1c8f/j7jKHC8GEv.lottie" background="transparent" speed="1" style="width: 300px; height: 300px" loop autoplay></dotlottie-player>
    # </a>
    # """
    st.markdown("<h1 style='font-family: Arial, sans-serif; color: #fb8c00;'>Click below to view the graph in a new tab!</h1>", unsafe_allow_html=True)

    components.html(animation_html, height=400)
