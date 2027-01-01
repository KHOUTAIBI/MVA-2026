# Language model agent for Zork I

The [agent](agent.py) records attempted commands and their outcomes by location. A [FastMCP server](mcp_server.py) exposes Jericho observations, valid actions and checkpoints through a small [adapter](adapter.py). The policy checks each proposed action against the available commands before executing it. The animation illustrates two scripted scenes.

![Scripted examples of action selection outside the house and in the trophy room](https://raw.githubusercontent.com/KHOUTAIBI/KHOUTAIBI/main/assets/zork-house.svg)

## Run the experiment

From this directory, use Python 3.11 in a virtual environment.

```bash
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python agent.py /path/to/zork1.z5 --steps 10
```

Supply your own compatible story file. The default runs the local action-ranking fallback. For the language model policy, set `HF_TOKEN` in your shell and pass `--model Qwen/Qwen2.5-72B-Instruct` or another available chat model. That option sends observation text, recent action history and candidate commands to the configured Hugging Face inference service.

Adapted from my submission to the [Agentic Zork practical](https://huggingface.co/spaces/LLM-course/Agentic-zork). No story files, transcripts or credentials are distributed here.
