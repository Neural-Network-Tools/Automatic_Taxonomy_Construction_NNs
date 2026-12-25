"""Offline test for the Streamlit chat page (``front_end/streamlit/LLMchat.py``).

``chat_page`` wires a Neo4j graph plus an environment-configured LLM into a
``GraphCypherQAChain``. Everything external is mocked here, so the test needs no Neo4j
server, no Ollama and no GPU. The chat page swallows unexpected exceptions and reports
them through ``st.error``, so the assertions target the observable side effects: the
graph connection, the chain invocation and the chat history written to session state.

The page module is loaded from this directory by path under a unique module name,
because ``tests/streamlit/LLMchat.py`` is a different file with the same module name and
the two would otherwise collide in ``sys.modules``.
"""

import importlib.util
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

FRONT_END_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(FRONT_END_DIR, "..", ".."))
for _path in (REPO_ROOT, FRONT_END_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

LLMCHAT_MODULE = "taxonneuro_front_end_llmchat"
_spec = importlib.util.spec_from_file_location(
    LLMCHAT_MODULE, os.path.join(FRONT_END_DIR, "LLMchat.py")
)
LLMchat = importlib.util.module_from_spec(_spec)
sys.modules[LLMCHAT_MODULE] = LLMchat
_spec.loader.exec_module(LLMchat)

chat_page = LLMchat.chat_page

import streamlit as st
from langchain_core.runnables import RunnableLambda


class SessionState(dict):
    """Stands in for streamlit's session state (supports ``in``/``[]`` and attributes)."""

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError:
            raise AttributeError(item)

    def __setattr__(self, key, value):
        self[key] = value

    def __delattr__(self, key):
        self.pop(key, None)


class TestChatPage(unittest.TestCase):
    def test_chat_page_answers_with_cypher_chain(self):
        session_state = SessionState()

        mock_graph = MagicMock()
        mock_graph.get_schema = MagicMock(return_value="mock_schema")
        mock_graph_cypher_chain = MagicMock()
        mock_graph_cypher_chain.invoke.return_value = {
            "result": "GAN stands for Generative Adversarial Networks."
        }

        with (
            patch.object(st, "session_state", session_state),
            patch.object(
                st, "chat_input", MagicMock(return_value="What is GAN?")
            ) as mock_chat_input,
            patch.object(st, "rerun") as mock_rerun,
            patch.object(st, "error") as mock_error,
            patch.object(st, "button", MagicMock(return_value=False)),
            patch.object(st, "spinner", MagicMock(return_value=MagicMock())),
            patch.object(
                LLMchat,
                "get_neo4j_credentials",
                MagicMock(return_value=("bolt://localhost:7687", "neo4j", "neo4j")),
            ),
            patch.object(LLMchat, "load_environment_llm", MagicMock()) as mock_load_llm,
            patch(
                "front_end.instances.list_of_class_instances",
                MagicMock(return_value=["144c9def_tinynet"]),
            ),
            patch(
                "langchain_neo4j.Neo4jGraph", MagicMock(return_value=mock_graph)
            ) as MockNeo4jGraph,
            patch("langchain_neo4j.GraphCypherQAChain") as MockGraphCypherQAChain,
            patch("time.sleep"),
        ):
            # The validation chain answers through the configured LLM: accept the question.
            mock_load_llm.return_value.llm = RunnableLambda(
                lambda _: "\u2705 This is a valid question."
            )
            MockGraphCypherQAChain.from_llm.return_value = mock_graph_cypher_chain

            chat_page()

        mock_error.assert_not_called()
        MockNeo4jGraph.assert_called_once_with(
            url="bolt://localhost:7687", username="neo4j", password="neo4j"
        )
        mock_chat_input.assert_called_once()
        mock_graph_cypher_chain.invoke.assert_called_once_with({"query": "What is GAN?"})
        mock_rerun.assert_called()

        history = session_state["chat_history"]
        self.assertEqual([msg["role"] for msg in history], ["user", "assistant"])
        # the assistant reply is wrapped in styled HTML by the chat page
        joined = "\n".join(msg["content"] for msg in history)
        self.assertIn("What is GAN?", joined)
        self.assertIn("GAN stands for Generative Adversarial Networks.", joined)


if __name__ == "__main__":
    unittest.main()
