"""The base class for every tool built for one job."""
from abc import ABC, abstractmethod

from langchain_core.tools import StructuredTool
from pydantic import BaseModel


class SpecificTool(ABC):
    # What the model sees
    name: str
    description: str
    args_schema: type[BaseModel]

    # Set to False to leave the tool out, so the model never sees it
    active: bool = True

    # "content_and_artifact" if run returns two things:
    # text for the model, and data that only the code sees
    response_format: str = "content"

    @abstractmethod
    def run(self, **kwargs) -> str:
        """Do the job. The arguments are the fields of args_schema."""

    def as_tool(self) -> StructuredTool:
        """Turn this class into a tool that the graph can use."""
        return StructuredTool.from_function(
            func=self.run,
            name=self.name,
            description=self.description,
            args_schema=self.args_schema,
            response_format=self.response_format,
        )
