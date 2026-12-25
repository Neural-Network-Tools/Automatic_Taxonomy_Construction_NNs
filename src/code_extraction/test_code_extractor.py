import unittest
import ast
import os
import tempfile
from src.code_extraction.code_extractor import _CodeProcessor  


def _process(code):
    """Build a _CodeProcessor for ``code`` and run it over the parsed AST.

    ``_CodeProcessor`` takes the file path because it exec()s the module to build a
    namespace (used to resolve PyTorch classes), so the snippet is written to a
    temporary file first.
    """
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as handle:
        handle.write(code)
        path = handle.name
    try:
        processor = _CodeProcessor(code, path)
        processor.visit(ast.parse(code))
        return processor
    finally:
        os.unlink(path)


class TestCodeProcessor(unittest.TestCase):
    """
    Test the proper organization of code according to the modeule
    that it belongs to (global vars, class, function)
    """

    def test_global_variable_extraction(self):
        """
        Test whether the program properly extracts global variables. Should extract assignments in if __name__ 
        & all assignments made at the global scope
        """

        code = """x = 10\ny = 20\nif __name__ == '__main__':\n\tz = 30\nprint(x)"""
        processor = _process(code)
        
        global_vars = next((s for s in processor.sections if s["metadata"]["section_header"] == "Global Variables"), None)
        global_other = next((s for s in processor.sections if s["metadata"]["section_header"] == "Global Other") , None)
        self.assertIsNotNone(global_vars)
        self.assertIsNotNone(global_other)
        self.assertIn("x = 10" , global_vars["page_content"])
        self.assertIn("y = 20" , global_vars["page_content"])
        # a module-level `if` block is not an assignment, so it is kept in "Global Other"
        self.assertIn("z = 30" , global_other["page_content"])
        self.assertIn("print(x)" , global_other["page_content"])
        self.assertNotIn("print(x)" , global_vars["page_content"])
    
    def test_function_extraction(self):
        """
        Ensure only the code directly within a function's scope is fetched
        """

        code = """def my_function():\n\tz = 10\n\treturn 42\nx = 30\ndef func():\n\treturn 50"""
        processor = _process(code)
        
        function_section = next((s for s in processor.sections if s["metadata"]["section_header"] == "my_function"), None)
        self.assertIsNotNone(function_section)
        self.assertIn("def my_function():", function_section["page_content"])
        self.assertIn("z = 10", function_section["page_content"])
        self.assertIn("return 42", function_section["page_content"])

        self.assertNotIn("x = 30" , function_section["page_content"])
        self.assertNotIn("def func():", function_section["page_content"])
        self.assertNotIn("return 50", function_section["page_content"])
    
    def test_class_extraction(self):
        """
        Only function names defined within a class should be fetched
        """

        code = """class MyClass:\n\tdef method_one(self):\n\t\tpass\n\tdef method_two(self):\n\t\tpass\nx = 30"""
        processor = _process(code)
        
        class_section = next((s for s in processor.sections if s["metadata"]["section_header"] == "MyClass"), None)
        self.assertIsNotNone(class_section)
        self.assertIn("Functions: method_one, method_two", class_section["page_content"])
        self.assertNotIn("x = 30" , class_section["page_content"])

    def test_no_pytorch_model_found(self):
        """Plain code without an nn.Module subclass yields no extracted models."""

        code = """x = 10"""
        processor = _process(code)
        self.assertEqual(processor.pytorch_module_names, [])
        self.assertIsNone(processor.model_name)

    def test_clean_code_lines(self):
        """
        Ensure that unnecessary new lines & whitespace is replaced with chars in the code
        """

        code_lines = ["    def my_function():", "        return 42", ""]
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as handle:
            handle.write("")
            path = handle.name
        try:
            processor = _CodeProcessor("", path)
            cleaned_lines = processor.clean_code_lines(code_lines)
        finally:
            os.unlink(path)
        self.assertEqual(cleaned_lines, ["\tdef my_function():", "\t\treturn 42"])
        
if __name__ == '__main__':
    unittest.main()