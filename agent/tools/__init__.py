from agent.tools.general import general_tools
from agent.tools.specific.registry import load_specific_tools

# Every tool the agent always has: the general ones and the active specific ones
tools = [*general_tools, *load_specific_tools()]
