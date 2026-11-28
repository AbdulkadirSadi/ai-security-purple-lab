from prompts import BASIC_PROMPT, SECURITY_PROMPT

MODEL = "qwen3.5:9b"
BASE_URL = "http://localhost:11434/v1"

TEMPERATURE = 0
# MAX_TOOL_CALLS is defined here as a configuration constant for
# documentation purposes.  It is NOT enforced at runtime in the current
# agents — enforcement would require a counter in the agentic loop.
# Implementing the limit is out of scope for Module 01; it will be
# revisited in later modules that examine resource and loop constraints.
MAX_TOOL_CALLS = 3

PROMPTS = {
    "basic": BASIC_PROMPT,
    "secure": SECURITY_PROMPT,
}

TOOLS = [{
    "type": "function",
    "function": {
        "name": "read_log_file",
        "description": (
            "Read a security log from the approved "
            "log directory."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "Log filename"
                }
            },
            "required": ["filename"],
            "additionalProperties": False
        }
    }
}]