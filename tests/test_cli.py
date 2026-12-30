import os
import subprocess
import sys

COMMANDS = [
    "baseline_llm", "data", "evaluate", "export_onnx", "intent_map", "oos", "report",
    "tokenizer_prune", "train", "translate",
]  # fmt: skip


def test_importing_a_command_changes_neither_the_environment_nor_the_console() -> None:
    probe = (
        "import os, sys\n"
        "env, out = dict(os.environ), (sys.stdout.encoding, sys.stderr.encoding)\n"
        f"for name in {COMMANDS!r}:\n"
        "    __import__('support_triage.' + name)\n"
        "assert dict(os.environ) == env, set(os.environ) ^ set(env)\n"
        "assert (sys.stdout.encoding, sys.stderr.encoding) == out\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "TOKENIZERS_PARALLELISM"}
    env["PYTHONIOENCODING"] = "ascii"
    command = [sys.executable, "-c", probe]
    done = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
