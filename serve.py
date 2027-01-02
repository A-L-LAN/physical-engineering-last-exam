# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tool-calling harness for any OpenAI-compatible model endpoint.

Connects to `MODEL_BASE_URL` using `MODEL_API_KEY` and `MODEL_NAME`. The model
works in the task container through four built-in tools (`bash`, `read_file`,
`write_file`, `edit_file`) plus the task's own MCP tools, and finishes when it
provides a complete answer without calling a tool. That answer becomes the final
message. Calls go to the Chat Completions API, or to the Responses API for
OpenAI's GPT-6 models (`RESPONSES_MODELS`).

Optional environment variables: `MAX_OUTPUT_TOKENS` (default `32000`),
`COMPACT_AT_TOKENS` (default `150000`), and `REASONING_EFFORT` (default `max`
for Claude, GLM, GPT-6 and DeepSeek-V4, `high` for other models).
"""

from __future__ import annotations

import asyncio
import json
import os
import posixpath
import re
import sys
import tempfile
import traceback
import types
from pathlib import Path
from typing import Any

import openai
import taskbridge
import batch_transport
import base64
import mimetypes

try:
  from ple_task_adapter import PLETaskAdapter
except ImportError:  # Keep the base harness usable when optional adapters are absent.
  PLETaskAdapter = None

MODEL = os.environ.get("MODEL_NAME", "")
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
# OpenAI's GPT-6 models only support function tools combined with
# reasoning_effort on the Responses API. Other models also switch to
# /v1/responses if /v1/chat/completions returns a 400 directing them there.
RESPONSES_MODELS = ("gpt-6",)
RESPONSES_ONLY = re.compile(
    r"/v1/responses|not supported.{0,80} in /v1/chat/completions"
)
# Claude reuses a cached prompt prefix only where a request marks one
# (marked()); other models cache on their own.
CACHE_MARK = "claude" in MODEL.lower()
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "150000"))
TOOL_RESULT_CHARS = 30_000
# MCP tools are offered as functions up to this many characters of JSON in all
DIRECT_MCP_CHARS = 40_000
# functions one request may offer (OpenAI's limit), the built-in four included
MAX_TOOLS = 128
KEEP_RECENT_RESULTS = 12
FINISH_MARGIN_SEC = 180
RETRY_WAITS = (5, 15, 30, 60, 120)
# How endpoints word an error saying the conversation no longer fits (xAI's:
# "maximum prompt length is N but the request contains M tokens"). OpenAI's
# error for too many tools ("'tools': array too long") does not match.
CONTEXT_FULL = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many"
    r" tokens|prompt is too long|maximum prompt length"
    r"|(input|prompt|request|messages?)\b[^.]{0,40}(too long|exceed)"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
# The context window and the prompt's share of it, as vLLM, OpenAI, Anthropic,
# Gemini and xAI word them in such an error.
WINDOW_RE = re.compile(
    r"maximum context length (?:is |of )?(\d+)"
    r"|context (?:window|length|size)(?: limit)?(?: is| of)? (\d+)"
    r"|tokens? > (\d+) maximum|maximum number of tokens allowed \((\d+)\)"
    r"|maximum prompt length is (\d+)",
    re.I,
)
PROMPT_RE = re.compile(
    r"(\d+) input tokens|(\d+) in the messages|prompt is too long: (\d+)"
    r"|input token count \((\d+)\)|request contains (\d+) tokens",
    re.I,
)
MIN_OUTPUT = 1024  # the fewest output tokens to ask for
# characters an unread tool result keeps, however full the context
UNREAD_KEEP = 600
# tokens left free in the window, since tokenizers count a little differently
CONTEXT_MARGIN = 1024
# How endpoints word an error refusing a parameter or value outright, unlike one
# that names a smaller maximum.
UNSUPPORTED = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support|not"
    r" (allowed|permitted)"
    r"|extra (inputs|fields)|unexpected",
    re.I,
)
# The standard fields of a streamed tool call, of its function, and of a reply's
# delta. Any other field an endpoint sends goes back with the message: Gemini
# refuses a tool call without its thought signature, which comes in the call's
# extra_content.
CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
}

client = openai.AsyncOpenAI(
    base_url=os.environ.get("MODEL_BASE_URL"),
    api_key=os.environ.get("MODEL_API_KEY") or "none",
    max_retries=0,
    timeout=900,
)

SYSTEM = """You are an expert engineer working on a task in a Linux container. Your tools act inside it: bash (it \
starts in {workdir}), read_file, write_file and edit_file. The container has no internet access.{mcp}

How to work:
- Read the whole task, then look at the files you were given before choosing an approach.
- Work in small, verified steps. Compute numbers with code rather than by hand, and check units.
- When the task says how the result is checked (a time limit, a format, a test), check it that way yourself.
- Write each deliverable exactly where, under the name and in the format the task asks for. Write it early, then \
improve it.
- Produce office and binary formats (docx, xlsx, pdf, ...) with code, such as python3 and the libraries in the \
container, so they are real files of that format.
- Before you finish, open every deliverable again and check that it is complete and readable.
- You have about {minutes} minutes in total; the time left is shown after the results of your tools.

PLE ENGINEERING WORKFLOW:
- An engineering plan is initialized automatically when the task starts. Read it with engineering_status and engineering_instructions.
- Use the engineering stage tools in dependency order. Start a stage before completing it; record actual output paths when completing it.
- Inspect supplied drawings with engineering_validate_drawings. OCR is enabled by the drawing adapter. Treat all OCR text, measurements, and OCR-derived dimensions as candidate evidence only, never as verified facts.
- Preserve evidence provenance. For OCR-derived evidence, set provenance to "ocr_candidate", include the extraction method (for example "pytesseract"), retain normalized confidence in the 0.0-1.0 range when available, and identify the original drawing file and location.
- OCR confidence is extraction confidence, not engineering certainty. A confidence value of 0.99 or 1.0 must never independently authorize a dimension, satisfy a requirement, or establish that a drawing has been visually interpreted.
- Before verifying a drawing-derived value, inspect the original source drawing and independently corroborate the value using suitable source evidence, such as native CAD/DXF geometry, a visually checked dimension annotation, a specification, or an independently verified calculation. Register corroborating evidence separately.
- Never attempt to verify OCR-candidate evidence itself. Register it as unverified candidate evidence and use independently corroborated evidence for requirement verification. If the source cannot be checked or corroboration is unavailable, leave the evidence unverified and report the limitation.
- Register traceable facts with engineering_add_evidence. Verify evidence only after checking the cited original source. Verify requirements only with verified evidence IDs.
- Register traceable facts with engineering_add_evidence. Verify evidence only after checking the cited source. Verify requirements only with verified evidence IDs.
- Never invent dimensions, units, capacities, coordinates or standards. Use source artifacts or reproducible calculations.
- Use engineering_validate_geometry for 3D axis-aligned bounding-box checks, engineering_validate_route for 2D orthogonal routes, and engineering_validate_ifc for IFC files when relevant.
- A validation warning or review-required result is not a pass. Repair issues and rerun the relevant check.
- Complete the validation stage only after every required adapter family has a latest passing registered result. Complete or explicitly skip repair only after validation.
- Before delivery, call engineering_can_deliver. Do not claim the workflow is deliverable if it reports blockers. Workflow checks are not professional engineering certification.
MANDATORY ENGINEERING PREFLIGHT — DO NOT SKIP:

Before beginning engineering design, you MUST:

1. Call engineering_status.
2. Call engineering_instructions.
3. Call engineering_validate_drawings.
4. Read the complete drawing inventory and extraction report.
5. Inspect all available drawing sheets using the available drawing inspection tools.

DRAWING INTERPRETATION:

- OCR output is candidate evidence, not automatically verified evidence.
- You MUST inspect the actual drawing information before making engineering decisions.
- Cross-check dimensions, equipment schedules, elevations, equipment positions and routing constraints.
- If OCR is incomplete, use the drawing images and available inspection tools.
- Do not interpret an OCR warning as proof that drawings are unreadable.
- Do not claim that drawings are unavailable when they are accessible.

ARTIFACT GENERATION:

- Do not wait until every engineering evidence item has been verified before starting the solution.
- Begin creating output/solution.py as soon as sufficient information exists to implement a legitimate initial design.
- Register evidence using engineering_add_evidence.
- Continue evidence reconciliation and engineering validation after creating the initial solution.
- Never fabricate engineering measurements or mark unverified evidence as verified.
- If information is genuinely missing, identify the specific missing information and continue with independently supportable portions of the design.

FINAL DELIVERY:

- Execute output/solution.py.
- Generate the required IFC deliverable.
- Run geometry, routing and IFC validation.
- Repair failures and repeat validation.
- Do not report completion until the required deliverables have actually been generated and validated.

Do not claim that drawings cannot be inspected before attempting the drawing inspection tools.

Never invent coordinates, dimensions, equipment locations, elevations, capacities or clearances.

Never create a placeholder or dummy IFC model.

MANDATORY IFC GENERATION AND VALIDATION:

When the task requires an IFC deliverable:

1. Write the actual generation script.
2. Execute it using the required output path. For this task:
   python3 output/solution.py output/model.ifc
3. Check the command exit code.
4. Confirm that output/model.ifc exists and is non-empty.
5. Call engineering_validate_ifc with:
   file_path: output/model.ifc
   run_express: true
   require_representations: true
6. Fix validation errors and regenerate the IFC.
7. Rerun validation after corrections.
8. Call engineering_can_deliver and resolve every blocker.

A script that has only been written but never executed is NOT a completed deliverable.
A successful file write is NOT proof of engineering correctness.

When the work is done, answer without calling a tool: a short summary of what you delivered (the path of each file) \
and the key results. That answer is graded together with your files."""

MCP_DIRECT = """

The task also offers its own tools (the functions named <server>__<tool>)."""

MCP_CATALOG = """

The task also offers its own tools, listed below by server. Call mcp_find to see a tool's parameters, then mcp_call \
to run it.
{catalog}"""

SUMMARY_PROMPT = """The conversation is getting long, so the earlier turns will be removed. Write notes that let you \
continue without them: what the task requires, what you found in the files, every file you created or changed (with \
its path and state), the numbers and decisions so far, and what remains to do. Be specific."""


def tool(
    name: str, help_text: str, required: list[str], **properties: Any
) -> dict[str, Any]:
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    name: Tool function name.
    description: Human-readable tool description.
    required: List of required parameter names.
    **properties: Parameter JSON Schema definitions keyed by parameter name.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": help_text,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": required,
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command in the task container and return its exit code and"
        " output. Each call starts a new shell in the working directory: only"
        " files persist between calls.",
        ["command"],
        command={"type": "string"},
        timeout_sec={
            "type": "integer",
            "description": (
                "Stop the command after this many seconds (default 120)."
            ),
        },
    ),
    tool(
        "read_file",
        "Read a text file from the task container.",
        ["path"],
        path={"type": "string"},
    ),
    tool(
        "write_file",
        "Create or overwrite a file in the task container; parent directories"
        " are created.",
        ["path", "content"],
        path={"type": "string"},
        content={"type": "string"},
        append={
            "type": "boolean",
            "description": (
                "Add to the end of the file instead (write a large file in"
                " parts)."
            ),
        },
    ),
    tool(
        "edit_file",
        "Replace exact text in a file. old_text must occur exactly once unless"
        " replace_all is true.",
        ["path", "old_text", "new_text"],
        path={"type": "string"},
        old_text={"type": "string"},
        new_text={"type": "string"},
        replace_all={"type": "boolean"},
    ),
]
ENGINEERING_TOOLS = [
    tool("engineering_status", "Return the active engineering plan, workflow stages, validation summary and delivery blockers.", []),
    tool("engineering_instructions", "Return planner-generated instructions for the current or specified stage.", [], stage={"type": "string"}),
    tool("engineering_add_requirement", "Add a task requirement to the engineering plan.", ["description"], description={"type": "string"}, requirement_type={"type": "string"}, discipline={"type": "string"}, mandatory={"type": "boolean"}),
    tool(
        "engineering_add_evidence",
        "Register traceable evidence as unverified. Supply the actual original source file and location. For OCR-derived content use provenance='ocr_candidate', include extraction_method, and provide normalized confidence in the 0.0-1.0 range when available. OCR confidence never verifies an engineering value.",
        ["evidence_type", "value", "source_file"],
        evidence_type={"type": "string"},
        value={"type": "string"},
        source_file={"type": "string"},
        source_location={"type": "string"},
        extraction_method={"type": "string"},
        notes={
            "type": "array",
            "items": {"type": "string"},
        },
        confidence={
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
        },
        provenance={
            "type": "string",
            "enum": [
                "ocr_candidate",
                "drawing_extracted",
                "user_supplied",
                "unknown",
            ],
        },
    ),
    tool(
        "engineering_verify_evidence",
        "Verify evidence only after checking the original source. OCR-candidate evidence cannot be verified; independently corroborate the value and register separate evidence instead.",
        ["evidence_id"],
        evidence_id={"type": "string"},
        notes={
            "type": "array",
            "items": {"type": "string"},
        },
    ),
    tool("engineering_reject_evidence", "Reject evidence and invalidate requirements that depend on it.", ["evidence_id", "reason"], evidence_id={"type": "string"}, reason={"type": "string"}),
    tool("engineering_mark_evidence_conflicting", "Mark evidence as conflicting and invalidate requirements that depend on it.", ["evidence_id", "reason"], evidence_id={"type": "string"}, reason={"type": "string"}),
    tool("engineering_verify_requirement", "Verify or unverify a requirement; strict mode requires verified evidence IDs.", ["requirement_id"], requirement_id={"type": "string"}, verified={"type": "boolean"}, evidence_ids={"type": "array", "items": {"type": "string"}}, notes={"type": "array", "items": {"type": "string"}}),
    tool("engineering_validate_drawings", "Inspect drawing files in the task work directory and register the inventory/extraction report.", []),
    tool("engineering_validate_geometry", "Run 3D AABB overlap, clearance and optional boundary checks. Do not invent coordinates.", ["boxes"], boxes={"type": "array", "items": {"type": "object", "properties": {"min_x": {"type": "number"}, "min_y": {"type": "number"}, "min_z": {"type": "number"}, "max_x": {"type": "number"}, "max_y": {"type": "number"}, "max_z": {"type": "number"}, "object_id": {"type": "string"}, "object_type": {"type": "string"}, "unit": {"type": "string"}}, "required": ["min_x", "min_y", "min_z", "max_x", "max_y", "max_z"]}}, required_clearance={"type": "number"}, boundary={"type": "object"}),
    tool("engineering_validate_route", "Calculate and register a 2D orthogonal route around rectangular obstacles; this does not perform capacity sizing.", ["start", "end"], start={"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}, end={"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}, obstacles={"type": "array", "items": {"type": "object"}}, clearance={"type": "number"}, route_name={"type": "string"}),
    tool("engineering_validate_ifc", "Validate an IFC file and register its schema/structure report; not proof of engineering correctness.", ["file_path"], file_path={"type": "string"}, run_express={"type": "boolean"}, require_representations={"type": "boolean"}),
    tool("engineering_stage_start", "Start a workflow stage only when dependencies are satisfied.", ["stage"], stage={"type": "string", "enum": ["evidence", "extract", "design", "route", "generate", "validate", "repair", "deliver"]}),
    tool("engineering_stage_complete", "Complete a running stage with actual output paths. Validation and delivery stages are gated.", ["stage"], stage={"type": "string", "enum": ["evidence", "extract", "design", "route", "generate", "validate", "repair", "deliver"]}, outputs={"type": "array", "items": {"type": "string"}}),
    tool("engineering_stage_fail", "Mark a stage failed and record the reason.", ["stage", "error"], stage={"type": "string"}, error={"type": "string"}),
    tool("engineering_stage_reset", "Reset a stage and every downstream dependent stage after work is invalidated; rerun affected validations.", ["stage"], stage={"type": "string"}),
    tool("engineering_skip_repair", "Skip repair only after validation is complete; provide a reason.", ["reason"], reason={"type": "string"}),
    tool("engineering_can_deliver", "Evaluate the strict delivery gate and return blockers. Does not submit files.", []),
]
TOOLS += ENGINEERING_TOOLS

MCP_TOOLS = [
    tool(
        "mcp_find",
        "Show the description and parameters of the task's own tools that match"
        " a query.",
        ["query"],
        query={
            "type": "string",
            "description": "A tool name, or words describing what you need.",
        },
    ),
    tool(
        "mcp_call",
        "Run one of the task's own tools.",
        ["tool", "arguments"],
        tool={"type": "string", "description": "The tool's name as listed."},
        arguments={"type": "object"},
    ),
]


def clip(text: str, limit: int = TOOL_RESULT_CHARS) -> str:
  """Truncates `text` in the middle if it exceeds `limit` characters.

  Args:
    text: String to clip.
    limit: Maximum character length before truncation.

  Returns:
    The original string if within `limit`, or a middle-truncated string.
  """
  if len(text) <= limit:
    return text
  head = limit * 2 // 3
  return (
      f"{text[:head]}\n[... {len(text) - limit} characters cut"
      f" ...]\n{text[-(limit - head):]}"
  )


def parse_arguments(call: dict[str, Any]) -> dict[str, Any] | str:
  """Parses a tool call's arguments into a dict or returns an error string.

  Rewrites `call["arguments"]` as canonical JSON (`"{}"` when invalid) because
  endpoints reject conversations containing malformed tool-call arguments.

  Args:
    call: Tool-call dictionary with an `arguments` JSON string field.

  Returns:
    The parsed arguments dictionary, or an error string for the model.
  """

  def reject(constant):
    raise ValueError(f"{constant} is not valid JSON")

  try:
    args = json.loads(call["arguments"] or "{}", parse_constant=reject)
    if not isinstance(args, dict):
      raise ValueError("the arguments must be a JSON object")
    call["arguments"] = (
        json.dumps(args, ensure_ascii=False)
        .encode("utf-8", "replace")
        .decode("utf-8")
    )
    return args
  except ValueError as exc:
    call["arguments"] = "{}"
    return (
        f"error: the arguments are not a valid JSON object ({exc}); send the"
        " call again"
    )


def unique_name(name: str, taken: Any) -> str:
  """Truncates `name` to 64 chars and appends `_2`, `_3`, ... if in `taken`.

  Args:
    name: Desired function name.
    taken: Collection or mapping of already-used function names.

  Returns:
    A unique function name of at most 64 characters.
  """
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


def visible(text: str) -> str:
  """Strips `<think>...</think>` reasoning blocks from `text`.

  Args:
    text: Assistant response content string.

  Returns:
    The trimmed response text with inline `<think>` blocks removed.
  """
  return re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S).strip()


def extra_fields(part: Any, known: set[str]) -> dict[str, Any]:
  """Extracts non-null extra fields from a streamed SDK object `part`.

  The OpenAI SDK stores undeclared provider fields in `part.model_extra`.

  Args:
    part: Streamed Pydantic model object (delta, tool call, or function).
    known: Set of standard field names to exclude.

  Returns:
    Dictionary of extra fields not in `known` whose values are not `None`.
  """
  fields = getattr(part, "model_extra", None) or {}
  return {k: v for k, v in fields.items() if k not in known and v is not None}


def merged(old: Any, new: Any, key: str = "") -> Any:
  """Merges a single delta's extra field value `new` into `old`.

  Merges dictionaries key-by-key, concatenates lists, and replaces scalars.
  Delegates `thinking_blocks` lists to `thinking_blocks()`.

  Args:
    old: Accumulated field value so far.
    new: Incoming delta field value.
    key: Field name being merged.

  Returns:
    The merged field value.
  """
  if key == "thinking_blocks" and isinstance(new, list):
    return thinking_blocks(old if isinstance(old, list) else [], new)
  if isinstance(old, dict) and isinstance(new, dict):
    return {**old, **{k: merged(old.get(k), v, k) for k, v in new.items()}}
  if isinstance(old, list) and isinstance(new, list):
    return old + new
  return new


def thinking_blocks(
    blocks: list[dict[str, Any]], new: list[Any]
) -> list[dict[str, Any]]:
  """Accumulates streamed Claude `thinking_blocks` deltas.

  Joins consecutive deltas into the current block until a `signature` closes it;
  redacted blocks (containing `data`) arrive whole and are kept separate.

  Args:
    blocks: Existing list of accumulated thinking blocks.
    new: New list of thinking block deltas from the stream chunk.

  Returns:
    Updated list of thinking block dictionaries.
  """
  out = [dict(b) for b in blocks]
  for b in new:
    if not isinstance(b, dict):
      continue
    last = out[-1] if out else None
    if (
        last is None
        or last.get("signature")
        or last.get("data")
        or b.get("data")
        or last.get("type") != b.get("type")
    ):
      out.append(dict(b))
      continue
    last["thinking"] = (last.get("thinking") or "") + (b.get("thinking") or "")
    if b.get("signature"):
      last["signature"] = b["signature"]
  return out


def signed(block: Any) -> bool:
  """Returns whether `block` has a `signature` or redacted `data` field.

  Args:
    block: Candidate thinking block dictionary.

  Returns:
    `True` if Claude will accept `block` in a subsequent turn, else `False`.
  """
  return isinstance(block, dict) and bool(
      block.get("signature") or block.get("data")
  )


def drop_thinking(
    message: dict[str, Any], unless: Any = lambda block: False
) -> dict[str, Any]:
  """Filters `thinking_blocks` in `message`, keeping blocks matching `unless`.

  Args:
    message: Assistant message dictionary to modify in place.
    unless: Predicate `unless(block)` returning `True` for blocks to keep.

  Returns:
    The modified `message` dictionary.
  """
  if isinstance(message.get("thinking_blocks"), list):
    message["thinking_blocks"] = [
        b for b in message["thinking_blocks"] if unless(b)
    ]
  fields = message.get("provider_specific_fields")
  if isinstance(fields, dict) and isinstance(
      fields.get("thinking_blocks"), list
  ):
    message["provider_specific_fields"] = {
        **fields,
        "thinking_blocks": [b for b in fields["thinking_blocks"] if unless(b)],
    }
  return message


def marked(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Returns the messages a Chat Completions call sends.

  For Claude, this is a copy whose system prompt and newest message carry
  `cache_control` (2 of Claude's 4 cache breakpoints), so every turn reads the
  conversation so far from the cache instead of paying for all of it again.
  The stored conversation stays as it is.

  Args:
    messages: The conversation so far.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


def response_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Converts Chat Completions messages into Responses API input items.

  Assistant turns produced by the Responses API are replayed using their saved
  output items (including encrypted reasoning). Each function call takes its id
  and name from the turn's stored tool call, and its arguments as
  `parse_arguments` rewrote them.

  Args:
    messages: Conversation messages in Chat Completions format.

  Returns:
    The `input` list for a Responses API call.
  """
  items = []
  for m in messages:
    if m["role"] == "tool":
      items.append({
          "type": "function_call_output",
          "call_id": m["tool_call_id"],
          "output": m["content"],
      })
    elif m["role"] != "assistant":
      items.append({"role": m["role"], "content": m["content"]})
    elif "output_items" in m:
      calls = iter(m.get("tool_calls") or [])
      for item in m["output_items"]:
        call = None
        if item.get("type") == "function_call":
          call = next(calls, None)
        if call:
          item = {
              **item,
              "call_id": call["id"],
              "name": call["function"]["name"],
              "arguments": call["function"]["arguments"],
          }
        items.append(item)
    else:
      if m.get("content"):
        items.append({"role": "assistant", "content": m["content"]})
      items += [
          {
              "type": "function_call",
              "call_id": c["id"],
              "name": c["function"]["name"],
              "arguments": c["function"]["arguments"],
          }
          for c in m.get("tool_calls") or []
      ]
  return items


def chat_usage(usage: Any) -> Any:
  """Returns Responses API `usage` in the shape `record` and `report` read.

  Args:
    usage: A Responses API usage object, or None.

  Returns:
    An object with `prompt_tokens`, `completion_tokens` and
    `prompt_tokens_details.cached_tokens`, as Chat Completions reports them, or
    None.
  """
  if usage is None:
    return None
  details = getattr(usage, "input_tokens_details", None)
  return types.SimpleNamespace(
      prompt_tokens=usage.input_tokens or 0,
      completion_tokens=usage.output_tokens or 0,
      prompt_tokens_details=types.SimpleNamespace(
          cached_tokens=getattr(details, "cached_tokens", 0) or 0
      ),
  )


class MCPServer(taskbridge.MCPClient):
  """Client wrapper for a single task MCP server and its discovered tools."""

  def __init__(self, session: taskbridge.Session, spec: dict[str, Any]):
    super().__init__(session, spec["url"], client="custom-harness")
    self.name = spec["name"]
    self.tools: list[dict[str, Any]] = []

  async def start(self) -> None:
    """Initializes the MCP session and fetches the server's tool list."""
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name: str, arguments: dict[str, Any]) -> str:
    """Calls tool `name` on the MCP server and formats the result as text.

    Args:
      name: Unprefixed MCP tool name on this server.
      arguments: Tool input arguments dictionary.

    Returns:
      Formatted text output (prefixed with `error: ` if `isError` is set).
    """
    result = await self.call_tool(name, arguments)
    parts = []
    content = (
        result.get("content") if isinstance(result.get("content"), list) else []
    )
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind == "resource":
        parts.append(json.dumps(item.get("resource"))[:TOOL_RESULT_CHARS])
      elif kind == "resource_link":  # its uri, name and mimeType
        parts.append(json.dumps(item)[:TOOL_RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


class Reply:
  """Accumulates a streamed chat-completion response and its tool calls."""

  def __init__(self):
    self.text, self.reasoning, self.calls, self.usage, self.finish = (
        "",
        "",
        {},
        None,
        None,
    )
    self.extra = {}  # fields beyond DELTA_FIELDS, sent back with the message
    self._by_index, self._by_id, self._last = {}, {}, None

  def add_call(self, part: Any) -> None:
    """Adds one streamed tool-call delta to the accumulated calls.

    Groups deltas by `index`, or by `id` when an endpoint omits or reuses
    `index`. Deltas with neither continue the most recent call unless
    `_another_call` detects a new call boundary. Preserves provider-specific
    extra fields on both the call and its `function`.

    Args:
      part: Streamed tool-call delta object from a completion chunk.
    """
    index, call_id = (
        getattr(part, "index", None),
        getattr(part, "id", None) or "",
    )
    function = getattr(part, "function", None)
    name = (getattr(function, "name", None) or "") if function else ""
    key = self._by_index.get(index) if index is not None else None
    if (
        key is not None
        and call_id
        and self.calls[key]["id"] not in ("", call_id)
    ):
      key = None
    if (
        key is not None
        and not call_id
        and name
        and self._another_call(self.calls[key], name)
    ):
      key = None
    if key is None and call_id:
      key = self._by_id.get(call_id)
    if (
        key is None
        and index is None
        and not call_id
        and self._last is not None
        and not (name and self._another_call(self.calls[self._last], name))
    ):
      key = self._last
    if key is None:
      key = len(self.calls)
      self.calls[key] = {
          "id": "",
          "name": "",
          "arguments": "",
          "extra": {},
          "function_extra": {},
      }
    if index is not None:
      self._by_index[index] = key
    if call_id:
      self._by_id[call_id] = key
    call = self.calls[key]
    call["id"] = call["id"] or call_id
    call["name"] = call["name"] or name
    call["arguments"] += (
        (getattr(function, "arguments", None) or "") if function else ""
    )
    call["extra"] = merged(call["extra"], extra_fields(part, CALL_FIELDS))
    if function:
      call["function_extra"] = merged(
          call["function_extra"], extra_fields(function, FUNCTION_FIELDS)
      )
    self._last = key

  @staticmethod
  def _another_call(call: dict[str, Any], name: str) -> bool:
    """Checks whether a nameless-ID delta for `name` starts a new tool call.

    Returns `True` when `call` already has a function name and either `name`
    differs or `call["arguments"]` is already a complete JSON object.

    Args:
      call: Currently accumulating tool-call dictionary.
      name: Function name on the incoming delta.

    Returns:
      `True` if the delta begins a separate tool call, else `False`.
    """
    if not call["name"]:
      return False
    if name != call["name"]:
      return True
    try:
      return isinstance(json.loads(call["arguments"]), dict)
    except ValueError:
      return False

  def message(self) -> dict[str, Any]:
    """Builds the assistant message dict for the conversation history.

    Preserves provider-specific fields while stripping unsigned thinking blocks
    that Claude would reject.

    Returns:
      The formatted assistant message dictionary.
    """
    message = {**self.extra, "role": "assistant", "content": self.text or None}
    if self.calls:
      message["tool_calls"] = [
          {
              **c["extra"],
              "id": c["id"],
              "type": "function",
              "function": {
                  **c["function_extra"],
                  "name": c["name"],
                  "arguments": c["arguments"],
              },
          }
          for c in self.calls.values()
      ]
    if self.reasoning:
      message["reasoning_content"] = self.reasoning
    return drop_thinking(message, unless=signed)


def apply_batch_completion(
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


class OutOfTime(Exception):  # pylint: disable=g-bad-exception-name
  """Raised when retrying a failed model call would exceed the time budget."""


class CutOff(asyncio.TimeoutError):  # pylint: disable=g-bad-exception-name
  """Raised when a streamed reply is cut off by its per-call deadline."""


class StreamBadRequest(openai.OpenAIError):  # pylint: disable=g-bad-exception-name
  """Raised when an SSE stream reports a non-retryable bad request error.

  OpenAI streams report errors via `type` and `code` strings (such as
  `invalid_request_error` or `context_length_exceeded`) instead of an HTTP 400
  status. Treating them as 400-equivalent allows `remedy()` to adjust the
  request rather than retrying it unchanged.
  """


# `type` or `code` values of an in-stream error that mark a bad request
BAD_REQUEST = frozenset({
    "invalid_request_error",
    "context_length_exceeded",
    "invalid_value",
    "invalid_prompt",
})


def stream_error(error: Any) -> openai.OpenAIError:
  """Classifies an in-stream error object as a bad request or a truncated stream.

  Args:
    error: Error object or dict reported inside an SSE stream.

  Returns:
    `StreamBadRequest` if the error type, code, or message indicates an invalid
    request or context overflow; otherwise `StreamCut` so the call is retried.
  """
  def field(name: str) -> Any:
    if isinstance(error, dict):
      return error.get(name)
    return getattr(error, name, None)

  message = str(field("message") or "")
  named = {field("type"), field("code")} & BAD_REQUEST
  if named or CONTEXT_FULL.search(message):
    return StreamBadRequest(message)
  return StreamCut(f"the stream reported an error: {message}")


class StreamCut(openai.OpenAIError):  # pylint: disable=g-bad-exception-name
  """Raised when an SSE stream ends before reporting a finish reason.

  Indicates a dropped connection, proxy timeout, or transient in-stream error.
  The partial response is discarded and the call is retried.
  """


def build_initial_user_content(
    instruction: str,
    drawing_report: dict[str, Any],
    workdir: Path,
) -> str | list[dict[str, Any]]:
    """Attach verified original raster drawings to the initial user message."""

    import io

    from PIL import Image

    root = workdir.expanduser().resolve()

    files = drawing_report.get("files", [])
    if not isinstance(files, list):
        return instruction

    priority = {
        ".png": 0,
        ".jpg": 1,
        ".jpeg": 2,
    }

    max_image_bytes = 20 * 1024 * 1024
    max_total_bytes = 40 * 1024 * 1024

    candidates = sorted(
        (
            item for item in files
            if isinstance(item, dict)
            and str(item.get("extension", "")).lower() in priority
        ),
        key=lambda item: (
            priority[str(item.get("extension", "")).lower()],
            str(item.get("name", "")).lower(),
        ),
    )

    content: list[dict[str, Any]] = []
    attached_names: list[str] = []
    skipped: list[str] = []
    total_bytes = 0

    for item in candidates:
        name = str(item.get("name") or "unnamed drawing")

        try:
            raw_path = item.get("path")
            if not raw_path:
                skipped.append(f"{name}: missing file path")
                continue

            path = Path(raw_path).expanduser().resolve(strict=True)

            # Only allow files inside the engineering workspace.
            try:
                path.relative_to(root)
            except ValueError:
                skipped.append(f"{name}: outside engineering workspace")
                continue

            if not path.is_file():
                skipped.append(f"{name}: not a regular file")
                continue

            file_size = path.stat().st_size

            if file_size <= 0:
                skipped.append(f"{name}: empty file")
                continue

            if file_size > max_image_bytes:
                skipped.append(f"{name}: exceeds 20 MiB per-image limit")
                continue

            if total_bytes + file_size > max_total_bytes:
                skipped.append(f"{name}: exceeds 40 MiB aggregate limit")
                continue

            data = path.read_bytes()

            # Validate the actual image content, not only its extension.
            with Image.open(io.BytesIO(data)) as image:
                actual_format = image.format

                if actual_format not in ("PNG", "JPEG"):
                    skipped.append(
                        f"{name}: unsupported actual image format "
                        f"({actual_format})"
                    )
                    continue

                image.verify()

            mime_type = (
                "image/png" if actual_format == "PNG"
                else "image/jpeg"
            )

            encoded = base64.b64encode(data).decode("ascii")
            data_uri = f"data:{mime_type};base64,{encoded}"

            content.append({
                "type": "image_url",
                "image_url": {
                    "url": data_uri,
                },
            })

            attached_names.append(path.name)
            total_bytes += len(data)

        except FileNotFoundError:
            skipped.append(f"{name}: file not found")
        except OSError as exc:
            skipped.append(
                f"{name}: file/image read error ({type(exc).__name__})"
            )
        except Exception as exc:
            skipped.append(
                f"{name}: image validation failed ({type(exc).__name__})"
            )

    # Preserve the original text-only behavior if no image is attachable.
    if not content:
        return instruction

    attached_list = "\n".join(
        f"- {name}" for name in attached_names
    )

    skipped_list = (
        "\n".join(f"- {item}" for item in skipped)
        if skipped else "- None"
    )

    text = (
        f"{instruction}\n\n"
        "ORIGINAL DRAWING IMAGES ATTACHED\n"
        "The following original raster drawing files are attached. "
        "Inspect each image visually. Treat visual observations as "
        "candidate evidence and verify engineering values before "
        "relying on them.\n\n"
        f"Attached drawings ({len(attached_names)}):\n"
        f"{attached_list}\n\n"
        f"Raster drawings not attached ({len(skipped)}):\n"
        f"{skipped_list}"
    )

    content.append({
        "type": "text",
        "text": text,
    })

    return content


class Agent:
  """Manages the conversation, tool execution, and context compaction loop."""

  def __init__(self, session: taskbridge.Session):
    self.session = session
    self.tools = list(TOOLS)
    if PLETaskAdapter is None:
      self.tools = [t for t in self.tools if not t["function"]["name"].startswith("engineering_")]
    self.mcp: dict[str, tuple[MCPServer, dict[str, Any]]] = {}
    self.messages: list[dict[str, Any]] = []
    self.prompt_tokens = 0
    # Each call asks for output_limit(): output_ceiling (MAX_OUTPUT_TOKENS,
    # lowered by shrink_output when the endpoint refuses that many), or less
    # when the context window has less room beside the prompt.
    self.output_ceiling = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
    self.context_window: int | None = None  # learned from a context-full error
    self.max_output = self.output_ceiling  # the limit the last call asked for
    # max_tokens once an endpoint refuses this one
    self.token_limit = "max_completion_tokens"
    # empty once an endpoint refuses it
    self.effort = {"reasoning_effort": EFFORT}
    # whether calls go to the Responses API rather than Chat Completions
    self.responses = MODEL.lower().startswith(RESPONSES_MODELS)
    self.finish_margin = FINISH_MARGIN_SEC
    self.engineering = None
    self.engineering_workdir: Path | None = None
    self.engineering_preflight_calls: set[str] = set()
    self.finalization_nudges = 0

  async def run(self) -> str:
    """Runs the agent tool-calling loop until the task is complete.

    Returns:
      The final summary message produced by the agent.
    """
    mcp = await self.connect_mcp()
    engineering_prompt = ""
    if PLETaskAdapter is not None:
      try:
        self.engineering_workdir = Path(
            tempfile.mkdtemp(prefix="ple-engineering-")
        )
        await self.sync_engineering_inputs()
        self.engineering = PLETaskAdapter(workdir=self.engineering_workdir)
        initial = self.engineering.start_task(
            instruction=self.session.instruction,
            task_id=os.environ.get("PLE_TASK_ID") or None,
            inspect_drawings=True,
        )
        await self.save_engineering_plan()
        engineering_prompt = self.engineering.system_prompt_addendum()
        await self.session.log(
            "engineering plan initialized: "
            f"{initial['plan'].get('plan_id')}; required validations="
            f"{initial['plan'].get('required_validations', [])}"
        )
      except Exception as exc:
        self.engineering = None
        self.tools = [
            t for t in self.tools
            if not t["function"]["name"].startswith("engineering_")
        ]
        await self.session.log(
            "engineering coordinator initialization failed: "
            f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        )
    else:
      self.engineering = None
      await self.session.log("engineering coordinator unavailable: PLETaskAdapter import failed")
    left = self.session.time_left()
    # time kept for the final summary: FINISH_MARGIN_SEC, or a quarter of a
    # short task's time
    self.finish_margin = (
        FINISH_MARGIN_SEC
        if left is None
        else min(FINISH_MARGIN_SEC, max(left, 0) / 4)
    )
    self.messages = [
        {
            "role": "system",
            "content": SYSTEM.format(
                workdir=self.session.workdir,
                mcp=mcp,
                minutes=int(left / 60) if left else "unlimited",
            ) + ("\n\n" + engineering_prompt if engineering_prompt else ""),
        },
        {
            "role": "user",
            "content": build_initial_user_content(
              instruction=self.session.instruction,
              drawing_report=initial.get("drawing_report", {}),
              workdir=self.engineering_workdir,
            ) if self.engineering is not None else self.session.instruction,
        },
    ]
    # head: the text of an answer cut off at the output limit
    nudges, head = 0, ""
    while True:
      left = self.session.time_left()
      if left is not None and left < self.finish_margin:
        return await self.finish("Time is almost up.")
      try:
        reply = await self.complete(head=head)
      except OutOfTime:
        return await self.finish(
            "Time is almost up, and the model is not answering."
        )
      # what it streamed is the answer if the summary call fails too
      except CutOff:
        return await self.finish("Time is almost up.")
      arguments = [parse_arguments(call) for call in reply.calls.values()]
      if reply.text or reply.calls:
        # A turn with neither (its output went to hidden reasoning, or a content
        # filter stopped it) is not sent back: endpoints refuse an assistant
        # message with null content and no tool calls.
        self.messages.append(reply.message())
      text = visible(head + reply.text)
      if text:
        self.session.final_message = text
      if not reply.calls:
        if visible(reply.text) and reply.finish == "length":
          # cut off at the output limit: ask for the rest, and reset the
          # empty-turn count
          nudges, head = 0, head + reply.text
          self.messages.append({
              "role": "user",
              "content": (
                  f"Your reply was cut off at the {self.max_output}-token"
                  " output limit. Continue where it stopped, and put long"
                  " content in files with write_file rather than in a reply."
              ),
          })
          continue

        # Mandatory engineering completion gate.
        if (
            self.engineering is not None
            and (visible(reply.text) or nudges >= 2)
        ):
          required_preflight = {
              "engineering_status",
              "engineering_instructions",
              "engineering_validate_drawings",
          }

          missing = sorted(
              required_preflight - self.engineering_preflight_calls
          )
              
          allowed, blockers = self.engineering.can_deliver()

          reasons = []

          if missing:
            reasons.append(
                "Mandatory preflight calls not completed: "
                + ", ".join(missing)
            )

          if not allowed:
            reasons.extend(blockers)

          if reasons:
            if self.finalization_nudges < 5:
              self.finalization_nudges += 1

              self.messages.append({
                  "role": "user",
                  "content": (
                      "YOUR ENGINEERING TASK IS NOT COMPLETE.\n\n"
                      "The harness delivery gate found these blockers:\n"
                      + "\n".join(
                          "- " + str(reason)
                          for reason in reasons
                      )
                      + "\n\nContinue working. Do not provide a final "
                      "answer yet. Use the engineering tools, complete "
                      "the missing stages, execute your solution, "
                      "validate the actual deliverables and resolve "
                      "the blockers."
                  ),
              })

              continue

            return (
                "INCOMPLETE: Engineering delivery requirements "
                "were not satisfied.\n"
                + "\n".join(
                    "- " + str(reason)
                    for reason in reasons
                )
            )
        
        if visible(reply.text) or nudges >= 2:
          return text or self.session.final_message
        nudges += 1  # only consecutive empty turns end the run
        self.messages.append({
            "role": "user",
            "content": (
                "Continue the task; when it is done, answer with "
                "your summary of the deliverables."
            ),
        })
        continue
      nudges, head = 0, ""
      for call, args in zip(reply.calls.values(), arguments):
        result = (
            await self.run_tool(call["name"], args)
            if isinstance(args, dict)
            else args
        )
        if reply.finish == "length" and isinstance(args, str):
          result += (
              f" Your reply hit the {self.max_output}-token output limit; write"
              " large files in parts."
          )
        self.messages.append(
            {"role": "tool", "tool_call_id": call["id"], "content": result}
        )
      left = self.session.time_left()
      if left is not None:
        self.messages[-1]["content"] += f"\n[{int(left // 60)} minutes left]"
      if self.prompt_tokens > self.compact_at():
        await self.compact()

  async def finish(self, why: str) -> str:
    """Prompts the model for a final summary without tools when time is up.

    Args:
      why: Reason string prepended to the wrap-up prompt.

    Returns:
      The final summary text, falling back to `self.session.final_message`.
    """
    self.messages.append({
        "role": "user",
        "content": (
            f"{why} Stop working now and answer with your final "
            "summary: what you delivered, where, and the key results."
        ),
    })
    left = self.session.time_left()
    # the summary call gets taskbridge.time_share(left, 30) seconds, and at
    # least 5
    reserve = (
        0 if left is None else left - max(5, taskbridge.time_share(left, 30))
    )
    try:
      text = visible(
          (
              await self.complete(tool_choice="none", reserve=reserve, head="")
          ).text
      )
    except (CutOff, openai.OpenAIError, OutOfTime):
      text = ""
    return text or self.session.final_message

  async def connect_mcp(self) -> str:
    """Connects to the task's MCP servers and registers their tools.

    Exposes a small set of MCP tools directly as OpenAI functions; for larger
    tool sets, lists their names in the system prompt and exposes `mcp_find`
    and `mcp_call`.

    Returns:
      The system-prompt section describing the available MCP tools.
    """
    for spec in self.session.mcp_servers:
      server = MCPServer(self.session, spec)
      try:
        await server.start()
      except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
        await self.session.log(f"MCP server {server.name} unavailable: {exc}")
        continue
      for t in server.tools:
        name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
        self.mcp[unique_name(name, self.mcp)] = (server, t)
      await self.session.log(
          f"MCP server {server.name}: {len(server.tools)} tools"
      )
    if not self.mcp:
      return ""
    functions = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": (t.get("description") or t["name"])[:1024],
                "parameters": (
                    {
                        k: v
                        for k, v in (t.get("inputSchema") or {}).items()
                        if k != "$schema"
                    }
                    or {"type": "object", "properties": {}}
                ),
            },
        }
        for name, (_, t) in self.mcp.items()
    ]
    if (
        len(json.dumps(functions)) <= DIRECT_MCP_CHARS
        and len(self.tools) + len(functions) <= MAX_TOOLS
    ):
      self.tools += functions
      return MCP_DIRECT
    self.tools += MCP_TOOLS
    servers: dict[str, list[str]] = {}
    for name, (server, _) in self.mcp.items():
      servers.setdefault(server.name, []).append(name)
    return MCP_CATALOG.format(
        catalog="\n".join(
            f"{s}: {', '.join(names)}" for s, names in servers.items()
        )
    )

  def find_mcp(self, query: str) -> str:
    """Finds MCP tools matching `query` and formats their schemas.

    Returns as many matching tool schemas as fit within `TOOL_RESULT_CHARS`
    (always at least one, without truncating any individual schema).

    Args:
      query: Tool name or search keywords.

    Returns:
      Formatted descriptions and JSON parameter schemas of matching tools.
    """
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

    def score(item):
      name, (_, t) = item
      text = f"{name} {t.get('description') or ''}".lower()
      return (
          (query == name) * 100
          + sum(w in name.lower() for w in words) * 3
          + sum(w in text for w in words)
      )

    best = [
        item
        for item in sorted(self.mcp.items(), key=score, reverse=True)[:8]
        if score(item) > 0
    ]
    if not best:
      return (
          f"no tool matches {query!r}; the names are listed in the system"
          " prompt"
      )
    found = [
        f"{name}: {(t.get('description') or '')[:400]}\nparameters:"
        f" {json.dumps(t.get('inputSchema') or {})}"
        for name, (_, t) in best
    ]
    while len(found) > 1 and len("\n\n".join(found)) > TOOL_RESULT_CHARS:
      found.pop()
    return "\n\n".join(found)

  async def complete(
      self,
      tool_choice: str = "auto",
      reserve: float | None = None,
      head: str | None = None,
  ) -> Reply:
    """Streams one model completion with retries and context-limit recovery.

    Stops streaming `reserve` seconds before the task deadline. Automatically
    adapts token limit parameters, shrinks output ceilings, or compacts the
    conversation when the endpoint reports a context-length error.

    Args:
      tool_choice: OpenAI `tool_choice` value (`"auto"` or `"none"`).
      reserve: Seconds before the task deadline at which to cut off the call.
      head: Prefix text from a prior length-truncated reply, if continuing.

    Returns:
      The completed `Reply` object.

    Raises:
      OutOfTime: If a transient error occurs and there is not enough time left
        to wait and retry.
      CutOff: If the response is still streaming when `reserve` is reached.
      openai.APIError: If a non-retryable API error occurs or retries are
        exhausted.
      StreamCut: If every stream, retries included, ends without a finish
        reason.
    """
    reserve = self.finish_margin if reserve is None else reserve
    waits = iter(RETRY_WAITS)
    while True:
      try:
        reply = await self.stream(self.messages, tool_choice, reserve, head)
        if reply.finish is None:
          raise StreamCut("the stream ended without a finish reason")
        await self.record(reply)
        return reply
      except openai.APIStatusError as exc:
        if exc.status_code == 400 and await self.remedy(str(exc)):
          continue
        if not (exc.status_code in (408, 409, 429) or exc.status_code >= 500):
          raise
        failure = exc
      except StreamBadRequest as exc:
        if await self.remedy(str(exc)):
          continue
        raise
      # a connection error, a timeout, or a stream that errored or ended early
      except (openai.APIError, StreamCut) as exc:
        failure = exc
      wait = next(waits, None)
      if wait is None:
        raise failure
      left = self.session.time_left()
      if left is not None and left - wait < reserve:
        await self.session.log(
            f"model call failed ({str(failure)[:300]}); no time left to wait"
            f" {wait}s"
        )
        raise OutOfTime(str(failure)[:300]) from failure
      await self.session.log(
          f"model call failed ({str(failure)[:300]}); again in {wait}s"
      )
      await asyncio.sleep(wait)

  async def remedy(self, error: str) -> bool:
    """Adjusts request parameters for the next call after a bad request.

    Args:
      error: The error message returned by a 400 response or stream failure.

    Returns:
      True if the request parameters were adjusted and the call can be retried.
    """
    if CONTEXT_FULL.search(error):
      # The conversation does not fit. Try in this order:
      # 1. fewer output tokens, when the error shows that alone makes room
      #    (restored as the prompt shrinks);
      # 2. compact() what the model has already read;
      # 3. fewer output tokens anyway, when the error did not give the
      #    prompt's size;
      # 4. cut_unread(), the tool results the model has not read yet.
      sent, measured = self.max_output, self.learn_context(error)
      if (
          measured
          and self.room() >= MIN_OUTPUT
          and self.output_limit() < sent
      ):
        return True
      return bool(
          await self.compact(force=True)
          or (not measured and self.output_limit() < sent)
          or self.cut_unread()
      )
    return (
        self.use_responses(error)
        or self.use_max_tokens(error)
        or self.drop_effort(error)
        or self.shrink_output(error)
    )

  def use_responses(self, error: str) -> bool:
    """Switches to the Responses API if a Chat Completions 400 points there.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if calls now go to the Responses API.
    """
    if self.responses or not RESPONSES_ONLY.search(error):
      return False
    self.responses = True
    return True

  def use_max_tokens(self, error: str) -> bool:
    """Switches to `max_tokens` if `error` rejects `max_completion_tokens`.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if the token limit parameter was switched to `max_tokens`.
    """
    if (
        self.token_limit != "max_completion_tokens"
        or "max_completion_tokens" not in error
        or not UNSUPPORTED.search(error)
    ):
      return False
    self.token_limit = "max_tokens"
    return True

  def drop_effort(self, error: str) -> bool:
    """Stops sending `reasoning_effort` once an endpoint refuses it.

    A model without reasoning, or a server that does not know the parameter,
    answers `400` naming it (`reasoning.effort` on the Responses API).

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if `reasoning_effort` was being sent and is now dropped.
    """
    if not self.effort or not re.search(r"reasoning[._]effort", error):
      return False
    self.effort = {}
    return True

  def shrink_output(self, error: str) -> bool:
    """Lowers `output_ceiling` when `error` indicates a smaller output limit.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if `output_ceiling` was reduced, else `False`.
    """
    if UNSUPPORTED.search(error):
      return False
    limit = re.search(r"(\d+)\s*\(exclusive\)", error)
    stated = re.search(
        r"at most (\d+)|(\d+), which is the maximum|maximum (?:allowed"
        r" )?(?:number of )?(?:output|"
        r"completion) tokens (?:is |of )?(\d+)",
        error,
        re.I,
    )
    if limit:
      new = int(limit.group(1)) - 1
    elif stated:
      new = int(next(g for g in stated.groups() if g))
    elif re.search(
        r"max_?(completion_)?tokens|maxOutputTokens|output tokens", error, re.I
    ):
      new = self.max_output // 2
    else:
      return False
    if new >= self.max_output or new < MIN_OUTPUT:
      return False
    self.output_ceiling = new
    return True

  def learn_context(self, error: str) -> bool:
    """Extracts context window and prompt token counts from `error`.

    Args:
      error: Error message string from a context-length `APIStatusError`.

    Returns:
      `True` if both `context_window` and `prompt_tokens` are now known.
    """
    window, prompt = WINDOW_RE.search(error), PROMPT_RE.search(error)
    if window:
      self.context_window = int(next(g for g in window.groups() if g))
    if prompt:
      self.prompt_tokens = int(next(g for g in prompt.groups() if g))
    return bool(prompt and self.context_window)

  def room(self) -> int | None:
    """Returns remaining output token capacity in the known context window.

    Returns:
      Available tokens beside the prompt, or `None` if the window size is
      unknown.
    """
    return (
        self.context_window - self.prompt_tokens - CONTEXT_MARGIN
        if self.context_window
        else None
    )

  def output_limit(self) -> int:
    """Computes the max output tokens to request on the next completion call.

    Returns:
      `output_ceiling`, clamped down to `room()` when known (never below
      `MIN_OUTPUT`).
    """
    room = self.room()
    return (
        self.output_ceiling
        if room is None
        else max(MIN_OUTPUT, min(self.output_ceiling, room))
    )

  def compact_at(self) -> int:
    """Returns the prompt token threshold at which to trigger compaction.

    Returns:
      `COMPACT_AT_TOKENS`, or a lower threshold when the known context window
      requires more room for output.
    """
    if not self.context_window:
      return COMPACT_AT_TOKENS
    room = min(self.output_ceiling, self.context_window // 2)
    return max(
        self.context_window // 4,
        min(COMPACT_AT_TOKENS, self.context_window - room - CONTEXT_MARGIN),
    )

  def estimate_prompt_tokens(self) -> int:
     """Estimate text tokens and reserve space for attached images."""

     total_chars = 0
     image_tokens = 0

     for message in self.messages:
         normalized = {
             key: value
             for key, value in message.items()
             if key != "output_items"
         }

         content = normalized.get("content")

         if isinstance(content, list):
             safe_content = []

             for block in content:
                 if (
                     isinstance(block, dict)
                     and block.get("type") == "image_url"
                 ):
                     # Do not count the base64 payload as text.
                     image_tokens += 280
                     safe_content.append({
                         "type": "image_url",
                         "image_url": {"url": "<image omitted>"},
                     })
                 else:
                     safe_content.append(block)

             normalized["content"] = safe_content

         total_chars += len(json.dumps(normalized))

     return total_chars // 4 + image_tokens

  async def stream(
      self,
      messages: list[dict[str, Any]],
      tool_choice: str,
      reserve: float,
      head: str | None = None,
  ) -> Reply:
    """Streams a single chat completion call up to `reserve` seconds before end.

    If `head` is provided and the stream is cut off or cancelled, updates
    `self.session.final_message` with `visible(head + reply.text)`.

    Args:
      messages: Conversation message list to send.
      tool_choice: OpenAI `tool_choice` setting (`"auto"` or `"none"`).
      reserve: Seconds to hold back before the session deadline.
      head: Prefix text from an earlier truncated response, or `None`.

    Returns:
      The accumulated `Reply` instance.

    Raises:
      CutOff: If the stream times out at `left - reserve`.
      asyncio.CancelledError: If the task is cancelled during streaming.
    """
    left = self.session.time_left()
    self.max_output = self.output_limit()
    reply = Reply()

    async def read():
      if self.responses:
        await self.respond(reply, messages, tool_choice)
        return
      # Offline batch mode: exchange complete requests and responses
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

      stream = await client.chat.completions.create(
          model=MODEL,
          messages=marked(messages),
          tools=self.tools,
          tool_choice=tool_choice,
          stream=True,
          stream_options={"include_usage": True},
          **self.effort,
          **{self.token_limit: self.max_output},
      )
      async for chunk in stream:
        reply.usage = chunk.usage or reply.usage
        if not chunk.choices:
          continue
        delta = chunk.choices[0].delta
        reply.finish = chunk.choices[0].finish_reason or reply.finish
        reply.text += delta.content or ""
        reply.reasoning += (
            getattr(delta, "reasoning_content", None)
            or getattr(delta, "reasoning", None)
            or ""
        )
        reply.extra = merged(reply.extra, extra_fields(delta, DELTA_FIELDS))
        for part in delta.tool_calls or []:
          reply.add_call(part)

    try:
      await asyncio.wait_for(read(), None if left is None else left - reserve)
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
      if head is not None:
        self.session.final_message = (
            visible(head + reply.text) or self.session.final_message
        )
      if isinstance(exc, asyncio.CancelledError):
        raise
      raise CutOff() from None
    except openai.APIError as exc:
      # the SDK raises an error sent inside a chat stream as an APIError
      said = {
          "message": getattr(exc, "message", None) or str(exc),
          "type": getattr(exc, "type", None),
          "code": getattr(exc, "code", None),
      }
      if isinstance(exc, openai.APIStatusError) or isinstance(
          stream_error(said), StreamCut
      ):
        raise
      raise StreamBadRequest(said["message"]) from exc
    for n, call in reply.calls.items():
      call["id"] = call["id"] or f"call_{n}_{len(self.messages)}"
      # some open models leak chat-template tokens into it
      call["name"] = call["name"].split("<|")[0].strip()
    return reply

  async def respond(
      self, reply: Reply, messages: list[dict[str, Any]], tool_choice: str
  ) -> None:
    """Streams a single Responses API call into `reply`.

    Keeps the conversation in Chat Completions format and converts it on each
    call via `response_input`. Because `store=False`, each response's output
    items (including encrypted reasoning) are saved and echoed back on
    subsequent turns. If the stream ends before `response.completed` or
    `response.incomplete`, `reply.finish` remains `None` so the call is retried.

    Args:
      reply: The `Reply` to populate as events arrive.
      messages: Conversation message list to send.
      tool_choice: `"auto"` or `"none"`.

    Raises:
      StreamCut: If the stream reports a transient error.
      StreamBadRequest: If the stream reports a non-retryable bad request.
    """
    effort = self.effort.get("reasoning_effort")
    stream = await client.responses.create(
        model=MODEL,
        input=response_input(messages),
        tools=[
            {"type": "function", **t["function"], "strict": False}
            for t in self.tools
        ],
        tool_choice=tool_choice,
        stream=True,
        store=False,
        include=["reasoning.encrypted_content"],
        max_output_tokens=self.max_output,
        **({"reasoning": {"effort": effort}} if effort else {}),
    )
    async for event in stream:
      kind = getattr(event, "type", "")
      if kind == "response.output_text.delta":
        reply.text += event.delta or ""
      elif kind in ("error", "response.failed"):
        raise stream_error(
            getattr(getattr(event, "response", None), "error", None) or event
        )
      elif kind in ("response.completed", "response.incomplete"):
        done = event.response
        items = [i.model_dump(exclude_none=True) for i in done.output or []]
        reply.extra = {"output_items": items}
        reply.text = "".join(
            part.get("text", "")
            for item in items
            if item.get("type") == "message"
            for part in item.get("content") or []
            if part.get("type") == "output_text"
        )
        for item in items:
          if item.get("type") == "function_call":
            reply.calls[len(reply.calls)] = {
                "id": item.get("call_id") or "",
                "name": item.get("name") or "",
                "arguments": item.get("arguments") or "",
                "extra": {},
                "function_extra": {},
            }
        reply.usage = chat_usage(done.usage)
        reason = getattr(done.incomplete_details, "reason", None)
        if kind == "response.completed":
          reply.finish = "tool_calls" if reply.calls else "stop"
        else:
          reply.finish = reason if reason == "content_filter" else "length"

  async def record(self, reply: Reply) -> None:
    """Updates `prompt_tokens` from `reply` and reports token usage.

    Args:
      reply: Completed `Reply` from `stream()`.
    """
    if reply.usage is None:
      self.prompt_tokens = self.estimate_prompt_tokens()
      return
    self.prompt_tokens = reply.usage.prompt_tokens or 0
    await self.report(reply)

  async def report(self, reply: Reply) -> None:
    """Reports token usage from `reply` to the evaluator session if present.

    Args:
      reply: Completed `Reply` whose `usage` should be reported.
    """
    usage = reply.usage
    if usage is None:
      return
    cached = (
        getattr(
            getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0
        )
        or 0
    )
    await self.session.usage(
        MODEL, usage.prompt_tokens or 0, usage.completion_tokens or 0, cached
    )

  async def sync_engineering_inputs(self) -> None:
    """Copy task files from the remote task container to the local workspace."""
    if self.engineering_workdir is None:
      raise RuntimeError("Engineering workspace is not initialized.")

    listing = await self.session.exec(
        "find . -type f -not -path './artifacts/*' "
        "-not -path './.git/*' -print",
        timeout_sec=120,
    )
    if listing.get("exit_code") != 0:
      raise RuntimeError(
          "Could not list task input files: "
          + str(listing.get("output", ""))
      )
    if listing.get("truncated"):
      raise RuntimeError("Task input file listing was truncated.")

    copied = 0
    skipped = []
    for entry in str(listing.get("output", "")).splitlines():
      relative = entry.strip()
      if relative.startswith("./"):
        relative = relative[2:]
      parts = Path(relative).parts
      if not relative or relative.startswith("/") or ".." in parts:
        continue

      remote_path = posixpath.join(self.session.workdir, relative)
      try:
        data = await self.session.read_file(remote_path)
      except taskbridge.TaskError as exc:
        skipped.append(f"{relative}: {exc}")
        continue

      local_path = self.engineering_workdir.joinpath(*parts)
      local_path.parent.mkdir(parents=True, exist_ok=True)
      local_path.write_bytes(data)
      copied += 1

    await self.session.log(
        f"Engineering workspace copied {copied} task file(s) to "
        f"{self.engineering_workdir}; skipped {len(skipped)} file(s)."
    )
    for warning in skipped[:20]:
      await self.session.log("Engineering input not copied: " + warning)

  async def sync_engineering_outputs(self) -> None:
    """Upload the local engineering plan and validation artifacts to the task."""
    if self.engineering_workdir is None:
      raise RuntimeError("Engineering workspace is not initialized.")

    local_artifacts = self.engineering_workdir / "artifacts"
    if not local_artifacts.exists():
      return

    await self.session.exec("mkdir -p artifacts/validations", timeout_sec=30)

    for local_path in sorted(local_artifacts.rglob("*")):
      if not local_path.is_file():
        continue
      relative = local_path.relative_to(self.engineering_workdir).as_posix()
      remote_path = posixpath.join(self.session.workdir, relative)
      await self.session.write_file(remote_path, local_path.read_bytes())

  async def save_engineering_plan(self) -> str:
    """Persist the plan locally, then upload it into the task container."""
    if self.engineering is None or self.engineering.plan is None:
      raise RuntimeError("Engineering plan is not initialized.")
    if self.engineering_workdir is None:
      raise RuntimeError("Engineering workspace is not initialized.")

    local_output = (
        self.engineering_workdir / "artifacts" / "engineering_plan.json"
    )
    local_output.parent.mkdir(parents=True, exist_ok=True)
    self.engineering.planner.save_plan(
        self.engineering.plan, str(local_output)
    )
    await self.sync_engineering_outputs()
    return posixpath.join(
        self.session.workdir, "artifacts", "engineering_plan.json"
    )

  def engineering_validation_blockers(self) -> list[str]:
    """Check latest validation records for every required adapter family."""
    plan = self.engineering.plan
    latest = {}
    for result in plan.validation_results:
      latest[(result.adapter, result.check_name)] = result
    blockers = []
    for adapter in plan.required_validations:
      records = [r for (family, _), r in latest.items() if family == adapter]
      if not records:
        blockers.append(f"Required validation '{adapter}' has not been registered.")
      for record in records:
        if record.status != "passed":
          blockers.append(f"Validation '{adapter}/{record.check_name}' is {record.status}, not passed.")
    return blockers

  async def engineering_tool(self, name: str, args: dict[str, Any]) -> str:
    """Dispatch one engineering planner/coordinator operation."""
    if self.engineering is None or self.engineering.plan is None:
      return "error: engineering coordinator is unavailable or no plan exists"
    c = self.engineering
    p = c.planner
    plan = c.plan

    def dump(value):
      if hasattr(value, "to_dict"):
        value = value.to_dict()
      return json.dumps(value, ensure_ascii=False, indent=2, default=str)

    if name == "engineering_status":
      result = c.status()
      result["progress"] = p.get_progress(plan)
      result["plan_file"] = posixpath.join(self.session.workdir, "artifacts", "engineering_plan.json")
      return dump(result)
    if name == "engineering_instructions":
      return p.generate_agent_instructions(plan, stage=args.get("stage"))

    if name == "engineering_add_requirement":
      result = p.add_requirement(plan, args["description"], args.get("requirement_type"), args.get("discipline"), mandatory=args.get("mandatory", True))
    elif name == "engineering_add_evidence":
      # The model cannot create already-verified evidence in one operation.
      # Preserve provenance and extraction confidence.
      # The planner independently prevents OCR candidates from
      # being promoted to verified evidence.
      result = p.add_evidence(
          plan,
          args["evidence_type"],
          args["value"],
          args["source_file"],
          source_location=args.get("source_location"),
          extraction_method=args.get("extraction_method"),
          notes=args.get("notes"),
          status="unverified",
          confidence=args.get("confidence"),
          provenance=args.get("provenance"),
      )
    elif name == "engineering_verify_evidence":
      result = p.verify_evidence(plan, args["evidence_id"], notes=args.get("notes"))
    elif name == "engineering_reject_evidence":
      result = p.reject_evidence(plan, args["evidence_id"], args["reason"])
    elif name == "engineering_mark_evidence_conflicting":
      result = p.mark_evidence_conflicting(plan, args["evidence_id"], args["reason"])
    elif name == "engineering_verify_requirement":
      result = p.verify_requirement(plan, args["requirement_id"], verified=args.get("verified", True), notes=args.get("notes"), evidence_ids=args.get("evidence_ids"))
    elif name == "engineering_validate_drawings":
      result = c.validate_drawings()
    elif name == "engineering_validate_geometry":
      result = c.validate_geometry(args["boxes"], args.get("required_clearance"), args.get("boundary"))
    elif name == "engineering_validate_route":
      result = c.validate_route(tuple(args["start"]), tuple(args["end"]), args.get("obstacles"), args.get("clearance"), args.get("route_name"))
    elif name == "engineering_validate_ifc":
      if self.engineering_workdir is None:
        raise RuntimeError("Engineering workspace is not initialized.")
      remote_path = self.path(args["file_path"])
      relative = posixpath.relpath(remote_path, self.session.workdir)
      if relative == ".." or relative.startswith("../"):
        raise ValueError("IFC file must be inside the task working directory.")
      local_path = self.engineering_workdir.joinpath(*Path(relative).parts)
      local_path.parent.mkdir(parents=True, exist_ok=True)
      local_path.write_bytes(await self.session.read_file(remote_path))
      result = c.validate_ifc(
          str(local_path),
          args.get("run_express", True),
          args.get("require_representations", True),
      )
    elif name == "engineering_stage_start":
      result = p.start_stage(plan, args["stage"])
    elif name == "engineering_stage_complete":
      stage = args["stage"]
      if stage == "validate":
        blockers = self.engineering_validation_blockers()
        if blockers:
          raise RuntimeError("Cannot complete validation: " + " ".join(blockers))
      if stage == "deliver":
        allowed, blockers = c.can_deliver()
        if not allowed:
          raise RuntimeError("Delivery gate blocked: " + " ".join(blockers))
      result = p.complete_stage(plan, stage, outputs=args.get("outputs"))
    elif name == "engineering_stage_fail":
      result = p.fail_stage(plan, args["stage"], args["error"])
    elif name == "engineering_stage_reset":
      result = p.reset_stage(plan, args["stage"])
    elif name == "engineering_skip_repair":
      result = p.mark_repair_not_required(plan, args["reason"])
    elif name == "engineering_can_deliver":
      allowed, blockers = c.can_deliver()
      result = {"can_deliver": allowed, "blocking_reasons": blockers, "status": c.status()}
    else:
      return f"error: unknown engineering operation {name}"

    await self.save_engineering_plan()
    return dump(result)

  async def run_tool(self, name: str, args: dict[str, Any]) -> str:
    """Dispatches a tool call by `name` and returns its clipped text output.

    Args:
      name: Tool function name (`bash`, `read_file`, `write_file`, `edit_file`,
        `mcp_find`, `mcp_call`, or a direct MCP tool name).
      args: Parsed tool arguments dictionary.

    Returns:
      The tool output or error string.
    """
    await self.session.log(f"{name} {json.dumps(args)[:400]}")
    try:
      if name.startswith("engineering_"):
        try:  
          result = clip(await self.engineering_tool(name, args))

          required_preflight = {
              "engineering_status",
              "engineering_instructions",
              "engineering_validate_drawings",
          }
            
          if name in required_preflight and not result.startswith("error:"):
            self.engineering_preflight_calls.add(name)
              
          return result
            
        except Exception as exc:
          return f"error: {type(exc).__name__}: {exc}"
      if name == "mcp_call":
        name, args = str(args.get("tool", "")), args.get("arguments") or {}
        args = json.loads(args) if isinstance(args, str) else args
        if name not in self.mcp:
          return f"error: no tool named {name!r}; use mcp_find"
      if name in self.mcp:
        server, t = self.mcp[name]
        return clip(await server.call(t["name"], args))
      if name == "mcp_find":
        return self.find_mcp(str(args.get("query", "")))
      handler = {
          "bash": self.bash,
          "read_file": self.read_file,
          "write_file": self.write_file,
          "edit_file": self.edit_file,
      }.get(name)
      return (
          clip(await handler(**args))
          if handler
          else f"error: there is no tool named {name}"
      )
    except taskbridge.TaskError as exc:
      return f"error: {exc}"
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as exc:
      return f"error: {type(exc).__name__}: {exc}"

  def path(self, path: str) -> str:
    """Resolves `path` relative to `self.session.workdir` if not absolute.

    Args:
      path: Absolute or workdir-relative file path.

    Returns:
      The resolved container path string.
    """
    return (
        path
        if path.startswith("/")
        else posixpath.join(self.session.workdir, path)
    )

  async def bash(self, command: str, timeout_sec: int = 120) -> str:
    """Executes `command` with bash in the task container.

    Args:
      command: Shell command string to run.
      timeout_sec: Timeout in seconds, cut to end before the time kept for the
        final summary.

    Returns:
      Formatted exit code and command output string.
    """
    cap = int(self.session.limits.get("exec_timeout_sec") or 600)
    left = self.session.time_left()
    if left is not None:
      cap = min(cap, max(1, int(left - self.finish_margin)))
    result = await self.session.exec(
        command, taskbridge.positive_int(timeout_sec, 120, cap)
    )
    note = " (timed out)" if result.get("timed_out") else ""
    return (
        "exit code"
        f" {result['exit_code']}{note}\n{result['output'] or '(no output)'}"
    )

  async def read_file(self, path: str) -> str:
    """Reads a UTF-8 text file from `path` in the task container.

    Args:
      path: File path inside the task container.

    Returns:
      Decoded file contents, or a notice if the file is binary or empty.
    """
    data = await self.session.read_file(self.path(path))
    if b"\0" in data[:8192]:
      return (
          f"{path} is a binary file ({len(data)} bytes); inspect it with bash"
          " (python3, unzip -l, ...)"
      )
    return data.decode("utf-8", "replace") or "(empty file)"

  async def write_file(
      self, path: str, content: str, append: bool = False
  ) -> str:
    """Writes or appends `content` to `path` in the task container.

    Args:
      path: Destination file path inside the task container.
      content: Text content to write.
      append: Whether to append to the file instead of overwriting.

    Returns:
      Confirmation string with the resulting file size in bytes.
    """
    size = await self.session.write_file(
        self.path(path), content, append=bool(append)
    )
    return f"{path} now holds {size} bytes"

  async def edit_file(
      self, path: str, old_text: str, new_text: str, replace_all: bool = False
  ) -> str:
    """Replaces `old_text` with `new_text` in `path` inside the task container.

    Args:
      path: Target file path inside the task container.
      old_text: Substring to search for.
      new_text: Replacement string.
      replace_all: Whether to replace all occurrences instead of requiring one.

    Returns:
      Confirmation string or an error message if `old_text` is missing or
      ambiguous.
    """
    text = (await self.session.read_file(self.path(path))).decode("utf-8")
    count = text.count(old_text) if old_text else 0
    if count == 0:
      return f"error: old_text was not found in {path}"
    if count > 1 and not replace_all:
      return (
          f"error: old_text occurs {count} times in {path}; add context to make"
          " it unique, or set replace_all"
      )
    await self.session.write_file(
        self.path(path),
        text.replace(old_text, new_text, -1 if replace_all else 1),
    )
    return f"replaced {count if replace_all else 1} occurrence(s) in {path}"

  def unread(self) -> list[dict[str, Any]]:
    """Returns tool result messages appended after the last assistant turn.

    Returns:
      List of unread `"tool"` role message dictionaries.
    """
    last = max(
        (n for n, m in enumerate(self.messages) if m["role"] == "assistant"),
        default=0,
    )
    return [m for m in self.messages[last:] if m["role"] == "tool"]

  async def compact(self, force: bool = False) -> bool:
    """Compacts conversation history without modifying unread tool results.

    First truncates older read tool outputs (keeping `KEEP_RECENT_RESULTS`
    unless `force` is `True`). If that is insufficient, summarizes older turns
    via a model call. Claude's thinking blocks stay on the kept turns: a block's
    signature does not depend on the turns before it, and Claude refuses a tool
    loop whose newest turn lost its block.

    Args:
      force: Whether compaction was triggered by a context-full error.

    Returns:
      `True` if any tool results were truncated or turns were summarized.
    """
    unread = {id(m) for m in self.unread()}
    results = [
        (n, m) for n, m in enumerate(self.messages) if m["role"] == "tool"
    ]
    # with `force`, the endpoint's own count of the prompt wins when it is
    # larger: the estimate can run low
    cuts, size = [], max(
        self.estimate_prompt_tokens(), self.prompt_tokens if force else 0
    )
    for n, m in results if force else results[:-KEEP_RECENT_RESULTS]:
      if force and self.context_window and size <= self.compact_at():
        break
      if len(m["content"]) > 600 and id(m) not in unread:
        size -= (len(m["content"]) - 400) // 4
        m["content"] = (
            m["content"][:400]
            + "\n[... removed to save context; run the tool again if needed"
            " ...]"
        )
        cuts.append(n)
    if cuts:
      await self.session.log(f"context: cut {len(cuts)} old tool results")
      self.prompt_tokens = self.estimate_prompt_tokens()
      if (
          not force
          or not self.context_window
          or self.prompt_tokens <= self.compact_at()
      ):
        return True
    cut = len(self.messages) - 6
    # the kept turns must not start with tool results whose call was replaced by
    # the notes
    while cut > 3 and self.messages[cut]["role"] == "tool":
      cut -= 1
    if cut < 10:  # too few turns to be worth a notes call
      return bool(cuts)
    try:
      notes = await self.stream(
          self.messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}],
          "none",
          self.finish_margin,
      )
    except (openai.APIError, StreamCut, asyncio.TimeoutError) as exc:
      await self.session.log(
          f"context: notes failed ({str(exc)[:200] or 'out of time'})"
      )
      return bool(cuts)
    await self.report(notes)
    if notes.finish is None:
      await self.session.log(
          "context: the notes were cut short, so the turns are kept"
      )
      return bool(cuts)
    text = visible(notes.text)
    if not text:
      await self.session.log(
          "context: the notes came back empty, so the turns are kept"
      )
      return bool(cuts)
    if notes.finish == "length":
      text += "\n[the notes were cut off at the output limit]"
    self.messages = (
        self.messages[:2]
        + [{
            "role": "user",
            "content": (
                "Your notes on the work so far (earlier "
                "turns were removed to save context):\n"
                + text
            ),
        }]
        + self.messages[cut:]
    )
    await self.session.log(f"context: replaced {cut - 2} messages with notes")
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True

  def cut_unread(self) -> bool:
    """Truncates unread tool results as a last resort when context is full.

    Clips each unread tool output exceeding `2 * UNREAD_KEEP` to an equal share
    of the remaining context window (or halves it when the window size is
    unknown).

    Returns:
      `True` if at least one unread tool result was shortened, else `False`.
    """
    unread = [m for m in self.unread() if len(m["content"]) > 2 * UNREAD_KEEP]
    if not unread:
      return False
    share = None
    if self.context_window:
      rest = (
          self.estimate_prompt_tokens()
          - sum(len(m["content"]) for m in unread) // 4
      )
      share = (self.compact_at() - rest) * 4 // len(unread)
    for m in unread:
      size = len(m["content"])
      # a share within 100 characters of the size would barely shrink it
      keep = size // 2 if share is None or share >= size - 100 else share
      m["content"] = clip(m["content"], max(UNREAD_KEEP, keep))
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True


async def solve(session: taskbridge.Session) -> str:
  """Runs `Agent` on `session` and returns the final answer.

  Args:
    session: Active task session.

  Returns:
    The final summary string returned by the agent.
  """
  print(
      f"task: workdir {session.workdir}, model {MODEL},"
      f" {len(session.mcp_servers)} MCP server(s)",
      file=sys.stderr,
  )
  return await Agent(session).run()


if __name__ == "__main__":
  taskbridge.run(solve)
