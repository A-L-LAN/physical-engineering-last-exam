import unittest

from serve import Reply, apply_batch_completion


class BatchAdapterTests(unittest.TestCase):

    def test_text_completion(self):
        reply = Reply()

        completion = {
            "id": "chatcmpl-test-text",
            "object": "chat.completion",
            "model": "gemma-4-26b-a4b-it",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "The maximum bending moment is 45 kN.m.",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 25,
                "total_tokens": 145,
            },
        }

        apply_batch_completion(reply, completion)

        self.assertEqual(
            reply.text,
            "The maximum bending moment is 45 kN.m.",
        )
        self.assertEqual(reply.finish, "stop")
        self.assertEqual(reply.calls, {})
        self.assertEqual(reply.usage.prompt_tokens, 120)
        self.assertEqual(reply.usage.completion_tokens, 25)

    def test_reasoning_completion(self):
        reply = Reply()

        completion = {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "reasoning": "Calculate the maximum moment using wL^2/8.",
                        "content": "The maximum moment is 45 kN.m.",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 150,
                "completion_tokens": 40,
                "total_tokens": 190,
            },
        }

        apply_batch_completion(reply, completion)

        self.assertEqual(
            reply.reasoning,
            "Calculate the maximum moment using wL^2/8.",
        )
        self.assertEqual(
            reply.text,
            "The maximum moment is 45 kN.m.",
        )
        self.assertEqual(reply.finish, "stop")

    def test_tool_call_completion(self):
        reply = Reply()

        completion = {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_test_001",
                                "type": "function",
                                "function": {
                                    "name": "bash",
                                    "arguments": (
                                        '{"command":"pwd"}'
                                    ),
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {
                "prompt_tokens": 200,
                "completion_tokens": 35,
                "total_tokens": 235,
            },
        }

        apply_batch_completion(reply, completion)

        self.assertEqual(reply.finish, "tool_calls")
        self.assertEqual(len(reply.calls), 1)

        call = reply.calls[0]

        self.assertEqual(call["id"], "call_test_001")
        self.assertEqual(call["name"], "bash")
        self.assertEqual(
            call["arguments"],
            '{"command":"pwd"}',
        )

        # Verify that the existing PLE message serializer
        # reconstructs the expected assistant tool-call message.
        message = reply.message()

        self.assertEqual(message["role"], "assistant")
        self.assertEqual(len(message["tool_calls"]), 1)
        self.assertEqual(
            message["tool_calls"][0]["function"]["name"],
            "bash",
        )

    def test_tool_call_with_dictionary_arguments(self):
        reply = Reply()

        completion = {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_test_002",
                                "type": "function",
                                "function": {
                                    "name": "bash",
                                    "arguments": {
                                        "command": "pwd"
                                    },
                                },
                            }
                        ],
                    },
                    "finish_reason": "stop",
                }
            ]
        }

        apply_batch_completion(reply, completion)

        self.assertEqual(reply.finish, "tool_calls")
        self.assertEqual(
            reply.calls[0]["arguments"],
            '{"command": "pwd"}',
        )

    def test_missing_choices_raises_error(self):
        reply = Reply()

        with self.assertRaises(RuntimeError):
            apply_batch_completion(reply, {"choices": []})


if __name__ == "__main__":
    unittest.main(verbosity=2)
