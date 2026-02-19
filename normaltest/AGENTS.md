# AGENTS.md

## Project Description

Agent Lightning training project for Football Analysis AI - uses Groq LLM API to analyze and predict football match outcomes.

## Tech Stack

- Python 3.12
- Agent Lightning framework
- Groq API (LLama 3.3 70B)

## Project Structure

```
/run_store.sh      - Terminal 1: Start LightningStore server
/run_runner.py     - Terminal 2: Worker that processes tasks
/run_algorithm.py  - Terminal 3: Training algorithm
/config.yaml       - Configuration
```

## Build & Run Commands

```bash
# Activate virtual environment
source venv/bin/activate

# Start training (3 terminals required)
# Terminal 1:
./run_store.sh

# Terminal 2:
python run_runner.py

# Terminal 3:
dont run python run_algorithm.py
```

## Code Style

- Use Python type hints
- Use async/await for LightningStore operations
- Follow PEP 8

## Environment Variables

- `GROQ_API_KEY` - Required for LLM API access

## Architecture

- Store: Central task queue (port 4747)
- Runner: Worker that calls LLM and calculates rewards
- Algorithm: Controller that tests prompts and finds best one


