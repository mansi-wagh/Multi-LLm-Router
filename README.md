# JevRouter

JevRouter is a FastAPI-based intelligent LLM router that sends each user request to an appropriate model lane based on privacy, task type, and configured routing rules. It provides a browser chat interface, server-sent streaming responses, model availability controls, automatic fallback, and reproducible benchmark reports.

## Problem It Solves

Applications that use a single model are often inefficient or unsafe: simple requests can consume expensive model resources, private information can be sent to cloud providers, and provider failures can interrupt an entire chat session.

JevRouter separates routing from response generation so the project can:

- Keep private or sensitive requests on a local model.
- Route code, reasoning, simple questions, greetings, and general requests to suitable model lanes.
- Combine deterministic rules with a local labeller or the Jev classification service.
- Try another enabled model when a provider fails before returning a token.
- Display routing decisions and model usage in a lightweight web interface.
- Evaluate routing accuracy and performance without relying only on external APIs.

## Key Features

- Rule-first routing for greetings, privacy patterns, keywords, and configured labels.
- Optional local LLM classification through Ollama.
- Optional Jev classification for task, difficulty, privacy, and web requirements.
- Local-only routing for private conversations.
- Automatic fallback across enabled models in the selected lane.
- Server-sent events for route, token, error, and completion messages.
- Runtime model enable/disable controls.
- Runtime switching between local and Jev routing modes.
- Persistent chat response records in `result/`.
- Unit, streaming, privacy, routing, and benchmark coverage.
- Offline evaluation that requires no Ollama or cloud API.

## System Flow

```mermaid
flowchart TD
    A[User sends chat message] --> B[FastAPI /chat endpoint]
    B --> C[Scan complete conversation for private data]
    C --> D{Private request?}
    D -->|Yes| E[Private label and private lane]
    D -->|No| F{Matching rule?}
    F -->|Yes| G[Rule-based label]
    F -->|No| H{Jev mode enabled?}
    H -->|Yes| I[Call Jev classifier]
    I -->|Success| J[Jev labels]
    I -->|Failure| K[Local Ollama labeller or default label]
    H -->|No| K
    E --> L[Select enabled local model]
    G --> M[Select enabled model in lane]
    J --> M
    K --> M
    M --> N{Model stream succeeds?}
    N -->|Yes| O[Send SSE tokens and completion]
    N -->|No| P{Another enabled model available?}
    P -->|Yes| M
    P -->|No| Q[Send clear SSE error]
```

## Privacy Behavior

A request is considered private when:

- It contains an email address, supported phone number, account number, or other configured private pattern.
- The request includes the private-conversation flag.
- Jev identifies the prompt as private.

Private requests are mapped to the `private` lane and model selection filters out every cloud model. The remaining candidates must have `kind: local` in `config.yaml`.

## Project Structure

```text
app/
  config.py       Configuration loading and environment API-key access
  label_jev.py    Jev classification client
  main.py         FastAPI endpoints, SSE streaming, and fallback orchestration
  models.py       Ollama and OpenAI-compatible model clients
  route.py        Label resolution and model selection
  rules.py        Private-data and keyword routing rules

benchmarks/
  bench_router.py Offline and live benchmark suite
  results/        Generated JSON and Markdown reports

tests/
  test_router.py  Routing, privacy, streaming, and API tests

ui/
  index.html      Browser chat and control interface

config.yaml       Required application configuration
.env.example      Optional provider API-key template
```

## Requirements

- Python 3.11 or newer is recommended.
- Windows, Linux, or macOS.
- Ollama only if local model inference or local-LLM routing is used.
- API keys only if the corresponding provider is enabled.

## Installation

```powershell
python -m venv env
.\env\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

If your execution policy blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\env\Scripts\Activate.ps1
```

## Configuration

`config.yaml` is required. The application reads it during import and does not use a complete fallback configuration.

Deleting or corrupting `config.yaml` can cause startup errors such as `FileNotFoundError`, YAML parsing errors, or missing-key failures. An empty file will not provide valid model, lane, label, or routing values.

The `.env` file supplies provider credentials:

```dotenv
GROQ_API_KEY=your-groq-key
GEMINI_API_KEY=your-gemini-key
OPENCODE_API_KEY=your-opencode-key
```

Provider keys are not required for:

- Unit tests.
- Offline routing benchmarks.
- Rules-only routing.
- Private-only routing with an available local model.

## Running the Application

Start Ollama separately only when using the local model or local labeller.

```powershell
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open:

```text
http://localhost:8000
```

The interface allows models and routing modes to be changed at runtime. API documentation is intentionally disabled in the application configuration.

## Running Tests

```powershell
python -m unittest discover -s tests -v
```

The suite covers routing rules, private-routing safeguards, label parsing, fallback behavior, model selection, router mode updates, and SSE streaming.

## Benchmarking

### Offline benchmark

This is the recommended evaluation mode when Ollama or a cloud provider is unavailable:

```powershell
python benchmarks\bench_router.py --offline
```

Offline mode evaluates:

- Unit-test status.
- Private-data detection.
- Rule matching and routing speed.
- Routing accuracy across 30 labeled prompts.
- Private requests remaining outside cloud lanes.
- Jev-unavailable fallback behavior.

### Live benchmark

Start the server first:

```powershell
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then run:

```powershell
python benchmarks\bench_router.py
```

Live mode measures model TTFT, total answer time, concurrency, provider success, and live routing behavior. It may be affected by API keys, provider quotas, Ollama availability, network conditions, and model installation state.

## Benchmark Results

The offline benchmark generated on 2026-12-22 at 18:19:22 produced:

- Project tests: **19/19 passed**.
- Rules-only routing accuracy: **30/30, 100%**.
- Default-fallback routing accuracy: **30/30, 100%**.
- Jev-unavailable fallback routing accuracy: **30/30, 100%**.
- Private prompts routed to cloud: **0**.
- `looks_private`: **11.049 us/call**.
- `matching_rule`: **35.169 us/call**.
- `route_by_rules`: **36.209 us/call**.

Detailed report:

- [Markdown report](benchmarks/results/router_benchmark_20261222T181922Z.md)
- [JSON report](benchmarks/results/router_benchmark_20261222T181922Z.json)

These values are deterministic Python/routing measurements and unit-test results. They do not represent live model generation latency.

### Live-provider observation

A live run previously showed that provider availability must be reported separately from router correctness:

- Groq: 9/10 successful TTFT runs.
- Local Ollama: provider unavailable; 0/10 successful runs.
- Gemini: provider unavailable or rejected; 0/10 successful runs.
- Routing correctness remained 30/30 in all tested routing modes.
- Private routing did not select a cloud model.

These outcomes should be interpreted as environment and provider availability evidence, not as proof that the routing algorithm is defective.

## Limitations

- Routing accuracy is measured against a curated 30-case dataset, not a production-scale dataset.
- The offline benchmark does not measure real model answer quality or TTFT.
- Private detection is pattern-based and may miss sensitive formats not represented by the rules.
- Jev classification accuracy depends on the external service and API availability.
- Ollama must be running and the configured local model must be installed.
- Cloud models require valid keys and sufficient provider quotas.
- Results vary with hardware, network latency, provider status, and concurrent load.

## Reproducible Final Report

Use the following commands for a final offline verification package:

```powershell
.\env\Scripts\Activate.ps1
python -m unittest discover -s tests -v
python benchmarks\bench_router.py --offline
```

Preserve the generated JSON and Markdown files under `benchmarks/results/` together with the environment details and test output.

## License

License terms should be added before publishing or distributing the project.
