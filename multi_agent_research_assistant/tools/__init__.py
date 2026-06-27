from multi_agent_research_assistant.tools.calculator import CalculatorTool
from multi_agent_research_assistant.tools.search import SearchTool
from multi_agent_research_assistant.tools.doc_retrieval import DocRetrievalTool
from multi_agent_research_assistant.tools.file_reader import FileReaderTool
from multi_agent_research_assistant.tools.sql_tool import SQLTool
from multi_agent_research_assistant.tools.code_exec import CodeExecutionTool

def load_all_tools(hybrid_retriever, reranker, db_path="data/research.db"):
    return {
        "calculator": CalculatorTool(),
        "web_search": SearchTool(),
        "document_retrieval": DocRetrievalTool(hybrid_retriever, reranker),
        "file_reader": FileReaderTool(),
        "sql_query": SQLTool(db_path=db_path),
        "python_interpreter": CodeExecutionTool()
    }
