import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from . import register_tool_parser
from .abstract_tool_parser import ToolParser

logger = logging.getLogger(__name__)


@register_tool_parser("glm4")
class Glm4ToolParser(ToolParser):
    """
    Tool parser implementation for GLM4 model.

    This parser handles the specific format used by GLM4 for tool calls,
    which uses JSON code blocks wrapped in markdown format.

    """

    def __init__(self):
        """
        Initialize the GLM4 tool parser.
        """
        super().__init__()
        # Regex pattern to match JSON code blocks
        self.tool_calls_regex = r"\s*```json\s*(.*?)\s*```"

    def _parse_json_function_call(
        self,
        function_call_str: str,
    ) -> str:
        """
        Parse JSON function call from string.

        Args:
            function_call_str (str): The function call string to parse.

        Returns:
            str: Parsed result or original string if no match found.

        """
        match = self.tool_calls_regex.search(function_call_str)
        if match:
            result = match.group(1)
            return result
        return function_call_str

    @staticmethod
    def _parse_call_dict(payload: Any) -> Optional[Tuple[str, Dict[str, Any]]]:
        if not isinstance(payload, dict):
            return None
        name = payload.get("name")
        if not isinstance(name, str) or not name.strip() or "arguments" not in payload:
            return None
        raw_arguments = payload["arguments"]
        if isinstance(raw_arguments, dict):
            return name, raw_arguments
        if isinstance(raw_arguments, str):
            try:
                arguments = json.loads(raw_arguments)
            except (json.JSONDecodeError, TypeError):
                return None
            if isinstance(arguments, dict):
                return name, arguments
        return None

    def extract_tool_calls(
        self, model_output: str
    ) -> List[Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]]:
        """
        Extract tool calls from complete model output.

        Parses the model output to find JSON code blocks containing tool calls
        and extracts function names and parameters. Handles JSON parsing errors
        gracefully and deduplicates identical tool calls.

        Args:
            model_output (str): The complete output string from the model.

        Returns:
            List[Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]]:
            A list of tuples where each tuple contains:
            - content (str or None): Raw content if parsing failed, None if successful
            - function_name (str or None): Name of the function to call
            - parameters (dict or None): Function parameters

        Example:
            >>> parser = Glm4ToolParser()
            >>> output = {"name": "get_weather", "parameters": {"location": "Beijing"}}
            >>> result = parser.extract_tool_calls(output)
            >>> print(result)
            [(None, 'get_weather', {'location': 'Beijing'})]
        """
        if isinstance(model_output, dict):
            call = self._parse_call_dict(model_output)
            if call is not None:
                return [(None, call[0], call[1])]
            logger.error("Can't parse glm output: %s", model_output)
        return [(str(model_output), None, None)]

    def extract_tool_calls_streaming(
        self, previous_text: List[str], current_text: str, delta_text: str
    ) -> Optional[Any]:
        """
        Extract tool calls from streaming output.

        Currently has limited support for GLM4 model streaming. This method raises
        a ValueError indicating that streaming tool call extraction is only
        available for specific model/backend combinations.

        Args:
            previous_text (List[str]): Previous text chunks from the stream.
            current_text (str): Current accumulated text.
            delta_text (str): New text delta in this chunk.
        """
        if isinstance(current_text, dict):
            call = self._parse_call_dict(current_text)
            if call is not None:
                return (None, call[0], call[1])
            logger.error("Can't parse glm output: %s", current_text)
            return (str(current_text), None, None)
        return (delta_text, None, None)
