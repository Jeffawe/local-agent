"""Basic tools that are useful for any request."""
from agent.tools.general.clock import get_current_time
from agent.tools.general.page import read_page
from agent.tools.general.save import save_file, save_items
from agent.tools.general.search import web_search

general_tools = [get_current_time, web_search, read_page, save_items, save_file]
