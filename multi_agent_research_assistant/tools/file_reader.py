import os

class FileReaderTool:
    """Reads the text content of files."""

    def __init__(self):
        self.name = "file_reader"
        self.description = "Read the contents of a file on disk. Arguments: file_path (str)."

    def run(self, file_path: str) -> str:
        if not os.path.exists(file_path):
            return f"Error: File not found at {file_path}"
            
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read(2000) # limit to first 2000 chars for LLM safety
                if len(content) == 2000:
                    content += "\n...[truncated due to length]..."
                return content
        except Exception as e:
            return f"Error reading file: {str(e)}"
