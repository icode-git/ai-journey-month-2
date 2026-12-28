import datetime
import io
import json
import math
import os
import subprocess
from contextlib import redirect_stdout
import psutil
from dotenv import load_dotenv
from openai import OpenAI

# 1. Load API key
load_dotenv()
client = OpenAI(
    base_url="https://openrouter.ai" + "/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# 2. Define Linux System & Developer Tools
def check_system_stats():
    """Check CPU, RAM, disk usage, and battery on Linux Mint."""
    cpu = psutil.cpu_percent(interval=0.5)
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage("/")
    batt = psutil.sensors_battery()
    batt_str = f"{batt.percent:.0f}% ({'charging' if batt.power_plugged else 'on battery'})" if batt else "N/A"
    return (
        f"CPU Usage: {cpu}% | "
        f"RAM: {mem.used / (1024**3):.1f}GB / {mem.total / (1024**3):.1f}GB ({mem.percent}%) | "
        f"Disk Free: {disk.free / (1024**3):.1f}GB | "
        f"Battery: {batt_str}"
    )

def read_code_file(filename):
    """Read a local project file safely (blocks .env secrets)."""
    safe_name = os.path.basename(filename)
    if safe_name.startswith(".env"):
        return "Access denied: .env files are protected."
    if not os.path.exists(safe_name):
        return f"File '{safe_name}' not found in current directory."
    with open(safe_name, "r", encoding="utf-8") as f:
        return f.read()[:4000]

def run_python_snippet(code):
    """Execute a short Python snippet and capture its printed output."""
    buffer = io.StringIO()
    try:
        with redirect_stdout(buffer):
            exec(code, {"__builtins__": __builtins__, "math": math})
        output = buffer.getvalue().strip()
        return output if output else "Code ran successfully with no printed output."
    except Exception as e:
        return f"Execution error: {e}"

def git_status_and_diff():
    """Inspect current Git repository status and uncommitted changes."""
    try:
        status = subprocess.check_output(["git", "status", "-s"], text=True).strip()
        diff = subprocess.check_output(["git", "diff"], text=True).strip()
        return f"Modified files:\n{status or 'Clean working tree'}\n\nDiff:\n{diff[:3000] or 'No uncommitted diff'}"
    except Exception as e:
        return f"Git error: {e}"

AVAILABLE_FUNCTIONS = {
    "check_system_stats": check_system_stats,
    "read_code_file": read_code_file,
    "run_python_snippet": run_python_snippet,
    "git_status_and_diff": git_status_and_diff,
}

# 3. Describe the tools to the LLM
tools = list((
    {
        "type": "function",
        "function": {
            "name": "check_system_stats",
            "description": "Check live CPU, RAM memory, disk space, and battery status on the user's Linux laptop.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_code_file",
            "description": "Read the contents of a local code or text file in the current folder (e.g., 'chat.py', 'rag_chat.py').",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "Name of the file to read"}
                },
                "required": list(("filename",)),
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python_snippet",
            "description": "Run Python code to test logic, solve math, or process data, and return the printed stdout.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Valid Python code using print() to output results"}
                },
                "required": list(("code",)),
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_status_and_diff",
            "description": "Check git status and uncommitted code diffs in the current repository.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
))

# 4. Pick an active free model
free_models = sorted([m.id for m in client.models.list().data if m.id.endswith(":free")])
preferred = ("nvidia/nemotron-3.5-super-vl:free", "meta-llama/llama-3.3-70b-instruct:free", "qwen/qwen-2.5-72b-instruct:free")
chosen_model = next((m for m in preferred if m in free_models), free_models[0] if free_models else "openrouter/free")

messages = list((
    {
        "role": "system",
        "content": "You are a sharp Linux & Python Developer Copilot running on the user's Linux Mint machine. Use your tools to inspect system stats, read code, run Python tests, and review Git changes.",
    },
))

print(f"--- Linux Dev Copilot Online ({chosen_model}) ---")
print("Tools: check_system_stats(), read_code_file(), run_python_snippet(), git_status_and_diff()")
print("(type 'quit' to exit)\n")

# 5. Agentic Loop
while True:
    user_input = input("You: ")
    if user_input.strip().lower() in ("quit", "exit"):
        break

    messages.append({"role": "user", "content": user_input})

    while True:
        response = client.chat.completions.create(
            model=chosen_model,
            messages=messages,
            tools=tools,
        )
        msg = response.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            print(f"AI: {msg.content}\n")
            break

        for tool_call in msg.tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments or "{}")
            print(f"  [Dev Copilot running: {func_name}({func_args})]")

            func_to_call = AVAILABLE_FUNCTIONS.get(func_name)
            tool_output = func_to_call(**func_args) if func_to_call else "Unknown tool"
            print(f"  [Result: {str(tool_output)[:120]}{'...' if len(str(tool_output)) > 120 else ''}]")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(tool_output),
            })
