"""Finds every specific tool, so that adding one only means adding a file."""
import importlib
import inspect
import pkgutil
from pathlib import Path

from agent.tools.specific.base import SpecificTool


def _subclasses(cls):
    for child in cls.__subclasses__():
        yield child
        yield from _subclasses(child)


def load_specific_tools() -> list:
    # A class only exists once its file is imported, so import them all
    for module in pkgutil.iter_modules([str(Path(__file__).parent)]):
        importlib.import_module(f"agent.tools.specific.{module.name}")

    # Abstract classes such as FinderTool are templates, not tools
    return [
        cls().as_tool()
        for cls in _subclasses(SpecificTool)
        if not inspect.isabstract(cls) and cls.active
    ]
