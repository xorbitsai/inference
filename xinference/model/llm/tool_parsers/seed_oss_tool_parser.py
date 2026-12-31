import re

from . import register_tool_parser
from .minimax_tool_parser import MiniMaxToolParser


@register_tool_parser("seed-oss")
class SeedOssToolParser(MiniMaxToolParser):
    """
    Tool parser implementation for Seed-OSS.

    The block has the shape of MiniMax's with different markup:
    <seed:tool_call> holds <function=name> blocks, which hold
    <parameter=key>value</parameter> pairs.
    """

    def __init__(self):
        super().__init__()
        self.think_start_token = "<seed:think>"
        self.think_end_token = "</seed:think>"
        self.tool_call_start_token = "<seed:tool_call>"
        self.tool_call_end_token = "</seed:tool_call>"

        self.think_regex = re.compile(r"<seed:think>(.*?)</seed:think>", re.DOTALL)
        self.tool_call_complete_regex = re.compile(
            r"<seed:tool_call>(.*?)</seed:tool_call>", re.DOTALL
        )
        self.tool_call_regex = re.compile(
            r"<seed:tool_call>.*?</seed:tool_call>|<seed:tool_call>.*?$",
            re.DOTALL,
        )
        self.invoke_regex = re.compile(
            r"<function=([^>\s]+)>(.*?)</function>", re.DOTALL
        )
        self.param_regex = re.compile(
            r"<parameter=([^>\s]+)>(.*?)</parameter>", re.DOTALL
        )

    _INVOKE_START = "<function="
    _INVOKE_END = "</function>"
    _PARAMETER_START = "<parameter="
    _PARAMETER_TAG = re.compile(r"<parameter=[^>\s]+>")
    _NEXT_INVOKE_PATTERN = re.compile(r"\s*<function=[^>\s]+>\s*<parameter=[^>\s]+>")
    _NEXT_BLOCK_PATTERN = re.compile(
        r"\s*<seed:tool_call>\s*<function=[^>\s]+>\s*<parameter=[^>\s]+>"
    )
    _INVOKE_OPEN = re.compile(r"\s*<function=([^>\s]+)>")
    _PARAMETER_OPEN = re.compile(r"\s*<parameter=(?P<key>[^>\s]+)>")
