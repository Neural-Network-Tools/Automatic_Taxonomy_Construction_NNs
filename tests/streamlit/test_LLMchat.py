"""Offline test for the archived Streamlit chat page (``tests/streamlit/LLMchat.py``).

This copy of the chat page is the older snapshot that connects to a hard-coded Neo4j
instance and asks Ollama to turn a prompt into Cypher. Neo4j, Ollama and the graph
transformer are mocked so the test needs no running services.
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from LLMchat import chat_page


class TestChatPage(unittest.TestCase):

    @patch("langchain_neo4j.Neo4jGraph")
    @patch("neo4j.GraphDatabase")
    @patch("langchain_experimental.graph_transformers.LLMGraphTransformer")
    @patch("langchain_neo4j.GraphCypherQAChain")
    @patch("langchain_ollama.llms.OllamaLLM")
    @patch("streamlit.chat_input")
    @patch("streamlit.write")
    def test_chat_page(
        self,
        mock_write,
        mock_chat_input,
        MockOllamaLLM,
        MockGraphCypherQAChain,
        MockLLMGraphTransformer,
        MockGraphDatabase,
        MockNeo4jGraph,
    ):
        # The graph wrapper is never allowed to open a real connection.
        mock_graph = MagicMock()
        mock_graph.get_schema = MagicMock(return_value="mock_schema")
        MockNeo4jGraph.return_value = mock_graph

        # Mock the behavior of LLMGraphTransformer and GraphCypherQAChain
        mock_llm = MagicMock()
        mock_llm_transformer = MagicMock()
        mock_graph_cypher_chain = MagicMock()

        MockOllamaLLM.return_value = mock_llm
        MockLLMGraphTransformer.return_value = mock_llm_transformer
        MockGraphCypherQAChain.from_llm.return_value = mock_graph_cypher_chain

        # Simulate user input in Streamlit
        mock_chat_input.return_value = "What is GAN?"

        # Simulate the response from the model
        mock_graph_cypher_chain.invoke.return_value = {
            "result": "GAN stands for Generative Adversarial Networks."
        }

        chat_page()

        # Verify the Streamlit method calls
        mock_chat_input.assert_called_once_with("Enter your prompt:")
        mock_write.assert_called_with(
            "Enter a prompt, and the model will generate a response."
        )

        # The graph is opened with the hard-coded local credentials, and the LLM is
        # created twice: once for the transformer, once (temperature 0) for the chain.
        MockNeo4jGraph.assert_called_once_with(
            url="bolt://localhost:7687", username="neo4j", password="neo4j"
        )
        MockOllamaLLM.assert_any_call(model="llama3.1:8b-instruct-fp16")
        MockOllamaLLM.assert_any_call(model="llama3.1:8b-instruct-fp16", temperature=0.0)

        # The chain is invoked with the graph schema and the user question; the page then
        # renders answer["result"] into the chat container.
        mock_graph_cypher_chain.invoke.assert_called_once_with(
            {"schema": mock_graph.get_schema, "query": "What is GAN?"}
        )

    def test_chat_page_without_prompt(self):
        """With no user input the page asks for a prompt and never queries the graph."""
        chain = MagicMock()
        with (
            patch("langchain_neo4j.Neo4jGraph", MagicMock(return_value=MagicMock())),
            patch("neo4j.GraphDatabase"),
            patch("langchain_experimental.graph_transformers.LLMGraphTransformer"),
            patch(
                "langchain_neo4j.GraphCypherQAChain",
                MagicMock(from_llm=MagicMock(return_value=chain)),
            ),
            patch("langchain_ollama.llms.OllamaLLM"),
            patch("streamlit.chat_input", MagicMock(return_value=None)),
            patch("streamlit.write") as mock_write,
        ):
            chat_page()

        chain.invoke.assert_not_called()
        mock_write.assert_called_with("Please enter a prompt!")


if __name__ == "__main__":
    unittest.main()
