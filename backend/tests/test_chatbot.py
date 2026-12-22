import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import chatbot
import main


class FakeStream:
    def __init__(self, fragments):
        self.fragments = fragments

    def __aiter__(self):
        self._iterator = iter(self.fragments)
        return self

    async def __anext__(self):
        try:
            return next(self._iterator)
        except StopIteration:
            raise StopAsyncIteration


class FakeCompletions:
    def __init__(self):
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("stream"):
            return FakeStream(
                [
                    SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(content="Connected ")
                            )
                        ]
                    ),
                    SimpleNamespace(
                        choices=[
                            SimpleNamespace(delta=SimpleNamespace(content="answer"))
                        ]
                    ),
                ]
            )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Connected answer")
                )
            ]
        )


class ChatbotConversationTests(unittest.IsolatedAsyncioTestCase):
    async def test_non_streaming_request_includes_previous_turns(self):
        completions = FakeCompletions()
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        )
        history = [
            {"role": "user", "content": "My name is Mira."},
            {"role": "assistant", "content": "Hello, Mira."},
        ]

        with (
            patch.object(chatbot, "_get_client", return_value=client),
            patch.dict(os.environ, {"GROQ_MODEL": "test-model"}),
        ):
            answer = await chatbot.generate_answer("What is my name?", history=history)

        self.assertEqual(answer, "Connected answer")
        self.assertEqual(
            completions.calls[0]["messages"],
            [
                {"role": "system", "content": chatbot.GENERAL_SYSTEM_PROMPT},
                *history,
                {"role": "user", "content": "What is my name?"},
            ],
        )

    async def test_streaming_document_request_keeps_history_and_grounding_context(self):
        completions = FakeCompletions()
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        )
        history = [{"role": "user", "content": "Summarize the report."}]
        fragments = []
        context = "[S1] report.docx — sections 1-2\nTotal: 42."

        with (
            patch.object(chatbot, "_get_client", return_value=client),
            patch.dict(os.environ, {"GROQ_MODEL": "test-model"}),
        ):
            async for fragment in chatbot.stream_answer(
                "What was the total?",
                context,
                history,
            ):
                fragments.append(fragment)

        self.assertEqual("".join(fragments), "Connected answer")
        messages = completions.calls[0]["messages"]
        self.assertEqual(messages[0]["content"], chatbot.DOCUMENT_SYSTEM_PROMPT)
        self.assertIn("CSV tables", messages[0]["content"])
        self.assertIn("DOCX documents", messages[0]["content"])
        self.assertIn("OCR", messages[0]["content"])
        self.assertEqual(messages[1], history[0])
        self.assertIn("Total: 42.", messages[2]["content"])
        self.assertIn("What was the total?", messages[2]["content"])

    def test_only_user_and_assistant_history_roles_are_forwarded(self):
        messages = chatbot._messages(
            "Current question",
            None,
            [
                {"role": "system", "content": "untrusted role"},
                {"role": "user", "content": "Prior question"},
            ],
        )

        self.assertEqual([message["role"] for message in messages], ["system", "user", "user"])
        self.assertNotIn("untrusted role", str(messages))

    async def test_chat_endpoint_loads_context_for_the_authenticated_owner(self):
        history = [{"role": "user", "content": "My name is Mira."}]
        request = main.ChatRequest(
            message="What is my name?",
            conversation_id="d" * 32,
        )
        user = {"user_id": "owner-one"}
        with (
            patch(
                "main._load_conversation_context",
                new_callable=AsyncMock,
                return_value=history,
            ) as load_context,
            patch(
                "main._prepare_chat",
                new_callable=AsyncMock,
                return_value=(None, [], []),
            ),
            patch(
                "main.generate_answer",
                new_callable=AsyncMock,
                return_value="Mira.",
            ) as generate_answer,
            patch(
                "main._save_chat_history",
                new_callable=AsyncMock,
                return_value=("2026-01-01T00:00:00+00:00", "d" * 32),
            ),
        ):
            response = await main.chat(request, user)

        load_context.assert_awaited_once_with("owner-one", "d" * 32)
        generate_answer.assert_awaited_once_with(
            "What is my name?",
            None,
            history,
        )
        self.assertEqual(response.response, "Mira.")

    async def test_stream_endpoint_passes_conversation_context_to_groq(self):
        history = [{"role": "assistant", "content": "We discussed the report."}]
        request = main.ChatRequest(
            message="What was the conclusion?",
            conversation_id="e" * 32,
        )
        user = {"user_id": "owner-two"}
        seen = {}

        async def fake_stream_answer(question, context, previous_messages):
            seen["args"] = (question, context, previous_messages)
            yield "The conclusion is clear."

        with (
            patch(
                "main._load_conversation_context",
                new_callable=AsyncMock,
                return_value=history,
            ),
            patch(
                "main._prepare_chat",
                new_callable=AsyncMock,
                return_value=(None, [], []),
            ),
            patch("main.stream_answer", new=fake_stream_answer),
            patch(
                "main._save_chat_history",
                new_callable=AsyncMock,
                return_value=("2026-01-01T00:00:00+00:00", "e" * 32),
            ),
        ):
            response = await main.stream_chat(request, user)
            events = [event async for event in response.body_iterator]

        self.assertEqual(
            seen["args"],
            ("What was the conclusion?", None, history),
        )
        self.assertIn('"type": "done"', "".join(events))


if __name__ == "__main__":
    unittest.main()
