# PDF Extraction (`src/pdf_extraction`)

## Behavior

`extract_filter_pdf_to_json(pdf_path, debug=False)`

1. Loads the PDF through `DoclingPDFLoader` (`utils/docling_pdf_loader.py`), which uses
   `docling.document_converter.DocumentConverter` and exports **markdown**
   (`export_to_markdown()`), yielding one LangChain `Document` per source path.
2. Validates the input path is non-empty and ends with `.pdf` — **after** the PDF has
   already been loaded (the checks are placed after `loader.load()`).
3. Derives the output path by naive string replacement: `pdf_path.replace(".pdf", "_pdf.json")`,
   i.e. the JSON lands beside the PDF.
4. `filter_sections_from_documents()` re-segments the markdown:
   - regex `(#{1,3}\s+.+?\n)(.*?)(?=(?:#{1,3}\s)|\Z)` with `re.DOTALL`,
   - the header line is **kept and prepended** to the body,
   - header text is cleaned by `re.sub(r'^[^a-zA-Z]+', '', header.strip("# \n"))`,
   - the **first** header found becomes `metadata["title"]` and is *not* emitted as a section,
   - every remaining section becomes its own `Document` with
     `section_header`, `title`, `type="paper"`.
   - documents with no markdown headers pass through unmodified.
5. `is_excluded_section()` drops sections whose cleaned header fuzzy-matches
   (`fuzzywuzzy.fuzz.ratio`, threshold 80) any of:
   `References`, `Citations`, `Related Works`, `Authors`, `Background`.
   Section numbering like `## 3.1 Language Modeling` is handled because leading
   non-letters are stripped before comparison.
6. `save_documents_to_json()` writes the list with `indent=4`, `ensure_ascii=False`.

The module is also runnable as a CLI:
`python3 src/pdf_extraction/extract_filter_pdf_to_json.py --pdf_path <file>`.

## Interaction with the rest of the pipeline

`src/main.py` calls it once per ANN, using only the first PDF found. The resulting
`*pdf*.json` is what flips `OntologyProcessor` into *paper-driven* mode and is what
feeds `init_engine()` for RAG.

## Notable behavior

- **No PDF validation of content.** `scripts/verify_user_file_inputs.py` and a
  `# TODO: Use llm query to verify if the pdf is about a NN architecture` comment show
  an intended LLM gate on the paper that is not wired into `main()`.
  `verify_user_file_inputs()` itself is broken — it builds `full_prompt` but passes an
  undefined `prompt` to `ollama.chat`, and compares the answer to `"true"` while the
  schema declares a boolean.
- **Duplicated helpers.** `save_documents_to_json` / `load_documents_from_json` exist in
  both `src/pdf_extraction/extract_filter_pdf_to_json.py` and
  `utils/document_json_utils.py` (and again under `tests/code_embeddings/utils/`), and
  `write_list_to_txt` is defined **twice** in the extraction module — the second
  definition (with an explicit `output_path` parameter) shadows the first.
- **`pdf_path.replace(".pdf", …)`** replaces *every* occurrence, so a path such as
  `data/x.pdf/y.pdf` is rewritten in both segments.
- `referenced_code(must cite later)/Docling_RAG.py` is a reference/snippet folder, not
  imported by the pipeline.
- Logging for `docling` is silenced to `ERROR` at import time.
