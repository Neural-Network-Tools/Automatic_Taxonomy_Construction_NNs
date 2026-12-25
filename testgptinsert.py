"""
testgptinsert.py
================
Small standalone test that exercises the **HuggingFace branch** of the
insertion pipeline to populate the Annett-o ontology.

Pipeline exercised (mirrors src/main.py, but code-only, no PDF):

  1. Write a minimal HF script (transformers.pipeline -> model = pipeline.model)
  2. CodeExtractor.process_code_file()
       -> detects the HF pipeline assignment ("found huggingface model")
       -> extract_graph(nn.Module) writes *_<ModelClass>_torch_0.json
       -> returns pytorch_module_names (e.g. ["GPT2LMHeadModel"])
  3. load_annetto_ontology() + initialize_annetto()
  4. instantiate_annetto(..., pt_network_names)
       -> init_engine() RAG-ing of *code_*.json docs
       -> _process_parsed_code() instantiates the layer nodes from the
          torch graph JSON into the ontology

Prerequisites:
  - huggingface model download access (downloads the model to HF cache)
  - LLM backend reachable by utils/llm_service.init_engine:
      * default: Ollama running locally (OLLAMA_EMBEDDING_MODEL /
        OLLAMA_GENERATION_MODEL), or
      * USE_LLM_API=true + OPENAI_API_KEY for the OpenAI backend

Usage (from the repo root):
    python testgptinsert.py                 # uses gpt2
    python testgptinsert.py gpt2            # explicit ANN name
    OUTPUT_OWL=data/owl/annett-o-test-hf.owl python testgptinsert.py
"""

import os
import shutil
import sys
import tempfile

# Keep TF/faiss noise down like main.py does
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from src.code_extraction.code_extractor import CodeExtractor
from src.ontology_population.initialize_annetto import initialize_annetto
from src.ontology_population.populate_annetto import instantiate_annetto
from src.ontology_population.populate_annetto import OntologyProcessor  # noqa: F401
from utils.annetto_utils import load_annetto_ontology
from utils.constants import Constants as C
from utils.logger_util import get_logger

logger = get_logger("testgptinsert")

# The HF-style script that triggers the huggingface branch in code_extractor:
#   from transformers import pipeline  ->  pipeline(...)  ->  model = pipeline.model
HF_SAMPLE_CODE = """from transformers import pipeline

pipeline = pipeline(
    "text-generation",
    model="{model_id}",
    torchscript=True,
    return_dict=False,
    generation_kwargs={{"use_cache": False}},
)
model = pipeline.model
model.config.use_cache = False
"""

# HF model id used for the test (small, matches existing data/userinput/gpt2 sample)
DEFAULT_MODEL_ID = "openai-community/gpt2"


def main(ann_name: str = "gpt2test", model_id: str = DEFAULT_MODEL_ID) -> None:
    ann_path = tempfile.mkdtemp(prefix=f"{ann_name}_")
    output_owl = os.environ.get(
        "OUTPUT_OWL", os.path.join("data", "owl", f"annett-o-{ann_name}.owl")
    )

    try:
        # 1. Drop the HF sample script into the ANN directory
        py_path = os.path.join(ann_path, "openai-community_gpt2.py")
        with open(py_path, "w") as f:
            f.write(HF_SAMPLE_CODE.format(model_id=model_id))
        logger.info(f"Wrote HF sample script to {py_path}")

        # 2. Code extraction -> huggingface branch
        extractor = CodeExtractor()
        pytorch_module_names = extractor.process_code_file(ann_path)
        print(f"pytorch_module_names (HF branch) -> {pytorch_module_names}")
        if not pytorch_module_names:
            raise RuntimeError(
                "HuggingFace branch was NOT triggered: no nn.Module was "
                "recovered from the pipeline assignment."
            )

        # What the graph extractor produced for the HF model
        graph_files = [
            f for f in os.listdir(ann_path) if "_torch_" in f and f.endswith(".json")
        ]
        print(f"torch graph JSON files -> {graph_files}")

        # 3. Ontology setup (stable base ontology so reruns are repeatable)
        ontology = load_annetto_ontology(return_onto_from_release="stable")
        initialize_annetto(ontology, logger)
        logger.info("Initialized Annett-o ontology.")

        # 4. Population (RAG init + layer instantiation from the torch graph).
        #    use_llm_generation=None -> auto: no *pdf*.json docs here, so the
        #    generation-LLM passes are skipped and the ontology is built from
        #    the parsed code graph (the laya decision-model path still runs).
        #    Pass USE_LLM=1 to force the generation-LLM passes on anyway.
        use_llm: bool | None = None
        if os.environ.get("USE_LLM") == "1":
            use_llm = True
        instantiate_annetto(
            ann_name,
            ann_path,
            ontology,
            output_owl,
            pt_network_names=list(pytorch_module_names),
            use_llm_generation=use_llm,
        )

        # Quick verification: the network instance should exist with layer children
        # (owlready2: cls.instances() also returns instances of subclasses)
        with ontology:
            nets = list(ontology.Network.instances())
            layers = list(ontology.Layer.instances())
        print(f"Network individuals: {[i.name for i in nets if ann_name in i.name]}")
        print(f"Layer individuals instantiated: {len(layers)}")
        print(f"Output ontology saved to: {output_owl}")

    finally:
        # Keep the scratch dir on failure for debugging; clean up only the code dir
        if os.environ.get("KEEP_TMP") != "1":
            shutil.rmtree(ann_path, ignore_errors=True)
        else:
            print(f"Kept temp ANN dir: {ann_path}")


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "gpt2test"
    main(name)
