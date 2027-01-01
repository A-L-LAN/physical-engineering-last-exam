

# custom-openai: Gemma 4-powered physical engineering agent

A full-featured AI agent harness for physical engineering tasks, powered by **Google Gemma 4 26B A4B IT**.

The implementation provides an agent runtime that manages conversation history, engineering tools, MCP discovery, drawing inspection, multimodal inputs, context management, streaming, retries, and task deadlines.

The model is Google's Gemma 4. The OpenAI-compatible API is a communication protocol, not the model provider. Using this protocol does not make Gemma an OpenAI model.

The project supports two inference configurations:

- **Batch testing:** The local harness exchanges requests and responses with an inference worker through the batch transport.
- **Official PLE submission:** The harness communicates with the Google-sponsored Gemma endpoint using the evaluator-provided OpenAI-compatible Chat Completions configuration.

The batch transport is retained for development and testing. It is not the official model endpoint configuration.

## Architecture

### Current batch-testing architecture

```text
                  PLE TASK
                     |
                     v
              LOCAL AGENT HARNESS
                     |
                   serve.py
                     |
          +----------+----------+
          |                     |
          v                     v
    Drawing adapter        MCP discovery
          |                     |
          v                     |
  Drawing inspection           |
  OCR / metadata               |
  Image preparation            |
          |                     |
          +----------+----------+
                     |
                     v
              BATCH TRANSPORT
                     |
                     v
               INFERENCE WORKER
                     |
                     v
                   vLLM
                     |
                     v
             GOOGLE GEMMA 4
                     |
             +-------+-------+
             |               |
             v               v
        Text response     Tool calls
                             |
                             v
                      LOCAL AGENT HARNESS
                             |
                       Tool execution
                             |
                             v
                        Tool results
                             |
                             v
                         GEMMA 4
                             |
                             v
                       FINAL RESPONSE
```

### Official PLE submission architecture

```text
                  PLE EVALUATOR
                       |
                       v
               LOCAL AGENT HARNESS
                       |
                     serve.py
                       |
                       v
              OPENAI-COMPATIBLE
                CHAT COMPLETIONS
                       |
                       v
              GOOGLE GEMMA 4 ENDPOINT
                       |
               +-------+-------+
               |               |
               v               v
          Text response     Tool calls
                               |
                               v
                        LOCAL AGENT HARNESS
                               |
                         Tool execution
                               |
                               v
                          Tool results
                               |
                               v
                            GEMMA 4
                               |
                               v
                         FINAL RESPONSE
```

The official endpoint connection is configured through environment variables supplied by the PLE evaluator. The harness does not need to hard-code the endpoint URL or API credentials.

## Model

**Model:** Google Gemma 4 26B A4B IT

**Model family:** Google Gemma 4

**Official PLE model identifier:**

```text
google-cloud/gemma-4-26b
```

**Official runtime model name:**

```text
gemma-4-26b
```

**Local inference-worker model identifier:**

```text
gemma-4-26b-a4b-it
```

**Communication interface:** OpenAI-compatible Chat Completions API

The official PLE submission identifier and the local inference-worker identifier serve different purposes. They should not be substituted for one another.

The inference worker can load Gemma using its local model identifier. The official PLE evaluator supplies the model name and connection configuration for the sponsored endpoint.

Gemma's native tool-call output can be parsed and converted into the compatible tool-call structure expected by the existing agent runtime.

This preserves the established engineering execution architecture without requiring the engineering tools themselves to be rewritten.

## Repository structure

| File | Purpose |
|---|---|
| `serve.py` | Main agent loop, model communication, tool execution, streaming, context compaction, and deadline management. |
| `batch_transport.py` | Transfers inference requests and responses between the local harness and inference worker. |
| `ple_task_adapter.py` | PLE task integration, engineering workspace preparation, and drawing inspection. |
| `submission.yaml` | Official model declaration, environment configuration, installation, and server startup. |
| `requirements.txt` | Python dependencies. |
| `test_batch_adapter.py` | Batch transport and adapter tests. |

## How it works

### 1. Agent runtime

The local harness receives a PLE task and initializes the agent session.

It prepares the engineering workspace, builds the initial conversation, loads relevant task information, and exposes the available tools to the model.

The agent maintains conversation history throughout the task and coordinates model inference with local tool execution.

### 2. Model inference

The model receives conversation messages and available tool definitions.

For batch testing, the inference worker loads Gemma 4 and processes requests received through the batch transport.

For official submission, the harness connects directly to the evaluator-provided model endpoint using the OpenAI-compatible Chat Completions interface.

The model generates text responses or tool calls. The harness processes the returned tool calls and continues the conversation.

### 3. Batch transport

The batch transport supports communication between the harness and inference worker.

It handles:

- Request submission.
- Unique request identification.
- Request serialization.
- Worker-side request processing.
- Response generation.
- Response matching.
- Timeout handling.

The harness submits a request and waits for its corresponding inference response.

The request carries conversation messages, available tool definitions, and generation parameters.

Batch transport is retained for local testing and development. The official submission can use the direct endpoint transport without removing the batch implementation.

### 4. Tool execution

When Gemma requests a tool, the model returns the tool call in the expected compatible format.

The local harness dispatches the tool, executes it, and returns the result to the model.

This process continues until the model produces a final response or the task deadline requires the agent to finish.

## Tools and MCP discovery

The model receives four core tools that execute inside the task container:

- `bash`
- `read_file`
- `write_file`, including append support for large files.
- `edit_file`, using exact string replacement.

When a task provides MCP servers, such as document, spreadsheet, email, CAD, or engineering services, their tools become available to the model.

Small tool catalogs can be exposed directly as function tools.

When a catalog is too large, the harness provides `mcp_find` and `mcp_call` so the model can discover and invoke tools on demand without including every tool schema in every prompt.

The harness handles tool dispatch and returns execution results to the model for subsequent reasoning.

## Engineering drawing integration

The PLE harness supports engineering drawing inspection and preparation.

The drawing adapter handles:

- Drawing file discovery.
- Drawing metadata extraction.
- OCR text extraction.
- Drawing reports.
- Engineering workspace preparation.
- Raster image preparation for multimodal inference.

### Visual drawing input

Gemma 4 supports multimodal input, allowing drawing images to be supplied alongside textual instructions.

For raster images, the harness uses an OpenAI-compatible image content structure:

```python
{
    "role": "user",
    "content": [
        {
            "type": "image_url",
            "image_url": {
                "url": "data:image/png;base64,..."
            }
        },
        {
            "type": "text",
            "text": "Inspect the attached engineering drawing."
        }
    ]
}
```

The image block is provided before the text instruction.

Original drawing images are used for visual inference rather than treating OCR output as a replacement for the actual drawing.

OCR and drawing metadata remain useful sources of candidate evidence, but they must not automatically be treated as independently verified engineering measurements.

**Endpoint compatibility note:** The drawing-image request construction has been implemented and tested with the batch request path. Image input support through the official sponsored PLE endpoint must be validated separately; support for Chat Completions and tool calling alone does not establish multimodal compatibility.

### Engineering evidence and verification

The agent must distinguish between:

1. Information directly visible in an engineering drawing.
2. Information extracted through OCR.
3. Values calculated using engineering tools.
4. Values independently validated against authoritative drawing information.

Visual observations and OCR results must not automatically be treated as verified engineering facts.

Engineering calculations and validation must use the appropriate tools and preserve source provenance.

The agent must not claim professional certification or validation unless the required validation process has actually been completed.

## Context window and context management

Gemma 4 26B A4B IT has an advertised context capability of approximately 262,144 tokens (256K).

The effective context available to the agent depends on the actual inference endpoint configuration and runtime limits.

The harness uses `COMPACT_AT_TOKENS` to determine when conversation compaction should begin.

The official submission currently configures:

```yaml
COMPACT_AT_TOKENS: "200000"
MAX_OUTPUT_TOKENS: "48000"
```

The 200,000-token value is a configured prompt-compaction threshold, not a verified runtime context limit.

The 48,000-token value is the requested maximum generation allowance, subject to the endpoint's accepted limits and remaining context capacity.

The harness also accounts for available output room when it has learned the effective context window from a context-length error.

Context consumption includes:

- System instructions.
- Conversation history.
- Tool definitions.
- Tool results.
- Drawing information.
- Image and multimodal tokens.
- Generated responses.

The inference runtime's context configuration and the local harness's compaction threshold must be coordinated.

### Context compaction

To keep long-running engineering tasks within the available context window, the harness:

1. Truncates large tool outputs using head/tail preservation.
2. Removes older tool-output content already seen by the model when necessary.
3. Summarizes older conversation turns when the prompt remains too large.
4. Preserves important recent conversation information.
5. Handles context-length errors through the existing retry and compaction mechanisms.

## Streaming and deadline handling

Every model call is streamed.

Tool calls execute and return results along with the remaining time from `limits.agent_timeout_sec`.

If a response is truncated at the token limit or empty, the harness prompts the model to continue and stitches truncated replies together.

The harness caps every Bash command's timeout so that it ends before the task wrap-up window.

Three minutes before the task deadline, it interrupts any in-flight stream and asks the model for its final summary.

If time runs out before the summary finishes, whatever text has streamed so far is sent as `final_message`.

## Retries and error handling

The harness supports retries for:

- Timeouts.
- HTTP 429 rate limits.
- HTTP 5xx errors.
- Dropped connections.
- Mid-stream errors.
- Streams that end without a finish reason.

Retries use backoff and stop before the task wrap-up window.

Failed partial responses are not added to conversation history.

If an endpoint rejects `max_completion_tokens`, the harness can fall back to `max_tokens` or reduce the requested completion limit automatically.

## Model and endpoint configuration

### Official PLE submission

The official submission uses the following model declaration in `submission.yaml`:

```yaml
name: custom-openai
model_api: google-cloud/gemma-4-26b
```

The PLE evaluator supplies the following runtime variables:

```text
MODEL_NAME
MODEL_BASE_URL
MODEL_API_KEY
```

These provide the model name, endpoint URL, and authentication credentials.

The submission should not hard-code these evaluator-provided values.

The current official submission configuration also includes:

```yaml
env:
  MAX_OUTPUT_TOKENS: "48000"
  COMPACT_AT_TOKENS: "200000"
```

### Local inference-worker configuration

For local batch testing, the inference worker uses its local Gemma model identifier:

```bash
MODEL_NAME=gemma-4-26b-a4b-it
```

This identifier is specific to the local inference setup. It is not the official PLE `model_api` identifier.

### Environment variables

| Variable | Purpose |
|---|---|
| `MODEL_NAME` | Runtime model identifier. |
| `MODEL_BASE_URL` | OpenAI-compatible inference endpoint. |
| `MODEL_API_KEY` | API authentication key. |
| `PORT` | Local agent server port. |
| `PLE_TRANSPORT` | Selects the transport mechanism. |
| `PLE_BATCH_DIR` | Batch request and response directory. |
| `BATCH_POLL_INTERVAL` | Interval between batch response checks. |
| `BATCH_REQUEST_TIMEOUT` | Maximum wait for an inference response. |
| `COMPACT_AT_TOKENS` | Prompt threshold that triggers context compaction. |
| `MAX_OUTPUT_TOKENS` | Maximum requested completion token allowance, subject to endpoint and context limits. |
| `REASONING_EFFORT` | Optional reasoning-effort override. |

## Running locally

Run the agent harness from the repository directory.

Create and activate the Python environment:

```bash
cd /mnt/c/Users/Allan/Desktop/my-harness

python3 -m venv .venv

source .venv/bin/activate

pip install -r requirements.txt
```

Configure the model and batch transport:

```bash
export PORT=8765
export MODEL_NAME=gemma-4-26b-a4b-it
export PLE_TRANSPORT=batch
export PLE_BATCH_DIR=/mnt/c/Users/Allan/Desktop/my-harness/batch_exchange
export BATCH_POLL_INTERVAL=2
export BATCH_REQUEST_TIMEOUT=21600
export COMPACT_AT_TOKENS=200000
export MAX_OUTPUT_TOKENS=32000
```

The local example retains the 32,000-token output default so existing batch-testing behavior is not silently changed.

Start the agent server:

```bash
.venv/bin/python serve.py
```

Ensure the inference worker is running and connected to the configured batch-exchange mechanism.

## Running a PLE evaluation

From the competition repository, connect the evaluation runner to the local server:

```bash
uv run python eval/run.py \
    --url ws://127.0.0.1:8765 \
    --name custom-openai \
    --tasks data-center-site-model
```

Replace the task name with the intended evaluation task.

## Testing and validation

Before using the agent for full engineering tasks, validate the following.

### Model integration

- [ ] Official PLE model identifier is `google-cloud/gemma-4-26b`.
- [ ] Official runtime receives the expected model name and endpoint variables.
- [ ] Local inference worker loads Gemma 4 successfully.
- [ ] Batch transport submits and receives matching requests.
- [ ] Gemma generates valid compatible responses.
- [ ] Official endpoint accepts the configured generation allowance.

### Tool integration

- [ ] Gemma generates valid tool calls.
- [ ] Tool calls are parsed correctly.
- [ ] Local harness dispatches tool calls.
- [ ] Tool results return to Gemma.
- [ ] Multi-turn tool execution works.

### Drawing integration

- [ ] Original drawing images are attached to requests.
- [ ] Image data survives batch transport.
- [ ] Gemma successfully processes multimodal requests.
- [ ] Official endpoint image input compatibility is verified.
- [ ] Visual observations can be independently checked against the original drawing.
- [ ] OCR and visual evidence remain distinguishable.
- [ ] Engineering calculations use appropriate validation tools.

### Context management

- [ ] Effective inference context capacity is confirmed.
- [ ] Compaction threshold is below the effective context limit.
- [ ] Image tokens are accounted for appropriately.
- [ ] Output allowance is accepted by the endpoint.
- [ ] Long-running tasks preserve important engineering information.

## Project objective

The objective is to develop a reliable Gemma-powered physical engineering agent capable of:

1. Understanding complex engineering task instructions.
2. Inspecting engineering drawings using OCR and visual input.
3. Discovering and executing engineering tools.
4. Performing engineering calculations and technical analysis.
5. Coordinating multiple engineering operations.
6. Validating engineering outputs using available validation tools.
7. Producing traceable and evidence-based engineering deliverables.

The migration to Gemma 4 preserves the existing PLE agent architecture while introducing a multimodal inference model with a larger advertised context capability.

**Model provider:** Google

**Model:** Gemma 4 26B A4B IT

**Agent runtime:** Python

**Communication interface:** OpenAI-compatible Chat Completions API

**Current development transport:** Batch exchange

**Official submission model identifier:** `google-cloud/gemma-4-26b`

**Engineering integration:** PLE task adapter, drawing inspection, MCP and engineering tools

