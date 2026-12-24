
from pathlib import Path

path = Path("serve.py")
source = path.read_text(encoding="utf-8")

# Do not accidentally patch an already-modified file.
if "import batch_transport" in source:
    raise SystemExit(
        "STOP: batch_transport is already imported. "
        "Inspect serve.py before patching again."
    )

# 1. Preserve the original file.
backup = Path("serve.py.before_batch")
backup.write_text(source, encoding="utf-8")
print(f"Backup created: {backup}")

# 2. Import the batch transport.
old_import = "import taskbridge\n"
new_import = "import taskbridge\nimport batch_transport\n"

if old_import not in source:
    raise SystemExit("Could not find the taskbridge import.")

source = source.replace(old_import, new_import, 1)

# 3. Add a converter for complete Chat Completions responses.
helper_marker = "class OutOfTime(Exception):"

helper = '''def apply_batch_completion(
    reply: Reply, completion: dict[str, Any]
) -> None:
  """Converts a complete batch response into the existing Reply structure."""

  choices = completion.get("choices") or []
  if not choices:
    raise RuntimeError("Batch response contains no completion choices.")

  choice = choices[0]
  message = choice.get("message") or {}

  # Preserve assistant text.
  content = message.get("content")
  if isinstance(content, str):
    reply.text = content
  elif isinstance(content, list):
    reply.text = "".join(
        part.get("text", "")
        for part in content
        if isinstance(part, dict) and part.get("type") in ("text", "output_text")
    )

  # Preserve reasoning separately from the visible answer.
  reply.reasoning = (
      message.get("reasoning_content")
      or message.get("reasoning")
      or ""
  )

  # Preserve provider-specific message fields.
  standard_fields = DELTA_FIELDS | {"role"}
  reply.extra = {
      key: value
      for key, value in message.items()
      if key not in standard_fields and value is not None
  }

  # Reuse Reply.add_call so the existing tool-call handling remains intact.
  for index, call in enumerate(message.get("tool_calls") or []):
    function = call.get("function") or {}

    function_part = types.SimpleNamespace(
        name=function.get("name") or "",
        arguments=(
            function.get("arguments")
            if isinstance(function.get("arguments"), str)
            else json.dumps(function.get("arguments") or {})
        ),
        model_extra={
            key: value
            for key, value in function.items()
            if key not in FUNCTION_FIELDS and value is not None
        },
    )

    part = types.SimpleNamespace(
        index=call.get("index", index),
        id=call.get("id") or "",
        type=call.get("type") or "function",
        function=function_part,
        model_extra={
            key: value
            for key, value in call.items()
            if key not in CALL_FIELDS and value is not None
        },
    )

    reply.add_call(part)

  # Preserve the endpoint's finish reason.
  reply.finish = choice.get("finish_reason")

  if reply.calls and reply.finish in (None, "stop"):
    reply.finish = "tool_calls"

  # Reconstruct usage in the same attribute-based format used by report().
  usage = completion.get("usage")
  if usage:
    details = usage.get("prompt_tokens_details") or {}
    reply.usage = types.SimpleNamespace(
        prompt_tokens=usage.get("prompt_tokens", 0),
        completion_tokens=usage.get("completion_tokens", 0),
        prompt_tokens_details=types.SimpleNamespace(
            cached_tokens=details.get("cached_tokens", 0)
        ),
    )


'''

if helper_marker not in source:
    raise SystemExit("Could not find the OutOfTime insertion point.")

source = source.replace(helper_marker, helper + helper_marker, 1)

# 4. Insert batch transport into the existing Chat Completions read path.
stream_marker = "      stream = await client.chat.completions.create(\n"

batch_branch = '''      # Offline batch mode: exchange complete requests and responses
      # through files instead of contacting an OpenAI-compatible endpoint.
      transport = os.environ.get("PLE_TRANSPORT", "batch").lower()

      if transport == "batch":
        completion = await batch_transport.submit(
            endpoint="chat.completions",
            payload={
                "model": MODEL,
                "messages": marked(messages),
                "tools": self.tools,
                "tool_choice": tool_choice,
                "stream": False,
                **self.effort,
                **{self.token_limit: self.max_output},
            },
        )
        apply_batch_completion(reply, completion)
        return

      if transport != "openai":
        raise RuntimeError(
            f"Unknown PLE_TRANSPORT={transport!r}; "
            "use 'batch' or 'openai'."
        )

'''

if stream_marker not in source:
    raise SystemExit(
        "Could not find the original Chat Completions stream call."
    )

source = source.replace(stream_marker, batch_branch + stream_marker, 1)

# 5. Write the complete updated serve.py.
path.write_text(source, encoding="utf-8")

print("Updated serve.py successfully.")
print("Original backup: serve.py.before_batch")
print("Default transport: batch")
print("Optional original transport: PLE_TRANSPORT=openai")
