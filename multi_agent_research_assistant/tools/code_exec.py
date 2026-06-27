import sys
import subprocess
import tempfile
import os

class CodeExecutionTool:
    """Safely runs short Python code snippets in a separate process."""

    def __init__(self):
        self.name = "python_interpreter"
        self.description = "Execute Python code snippets. Input must be a valid python script. Returns standard output."

    def run(self, code: str) -> str:
        # Avoid running dangerous modules
        forbidden = ["import os", "import sys", "import subprocess", "import shutil", "eval(", "exec(", "open(", "socket"]
        if any(block in code for block in forbidden):
            return "Error: Importing system-level libraries or executing file I/O operations is restricted for safety."
            
        with tempfile.NamedTemporaryFile(suffix=".py", delete=False) as f:
            f.write(code.encode("utf-8"))
            temp_file = f.name

        try:
            # Run python command with timeout
            proc = subprocess.run(
                [sys.executable, temp_file],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5.0
            )
            out = proc.stdout
            err = proc.stderr
            
            result = []
            if out:
                result.append(f"STDOUT:\n{out}")
            if err:
                result.append(f"STDERR:\n{err}")
            if not out and not err:
                result.append("Execution successful with no output.")
            return "\n".join(result)
        except subprocess.TimeoutExpired:
            return "Error: Execution timed out (limit: 5 seconds)."
        except Exception as e:
            return f"Error running script: {str(e)}"
        finally:
            if os.path.exists(temp_file):
                os.remove(temp_file)
