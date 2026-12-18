"""Saving ONNX models the site serves, without build details.

PyTorch's exporter writes each node's Python stack trace into the file, which holds the absolute
paths of the exporting code (the user name and folder). The site serves these files publicly, and
the paths also make the same weights hash differently depending on which folder built them.
"""

from pathlib import Path

import onnx


def _strip_graph(graph: onnx.GraphProto) -> None:
    graph.doc_string = ""
    del graph.metadata_props[:]
    for node in graph.node:
        node.doc_string = ""
        del node.metadata_props[:]
        for attribute in node.attribute:
            if attribute.HasField("g"):
                _strip_graph(attribute.g)
            for subgraph in attribute.graphs:
                _strip_graph(subgraph)


def strip_build_info(model: onnx.ModelProto) -> None:
    """Removes doc strings and metadata from the model, its graphs, nodes and functions. Weights stay."""
    model.doc_string = ""
    del model.metadata_props[:]
    _strip_graph(model.graph)
    for function in model.functions:
        function.doc_string = ""
        del function.metadata_props[:]
        for node in function.node:
            node.doc_string = ""
            del node.metadata_props[:]


def clean_file(path: Path) -> None:
    """Rewrites a saved, self-contained ONNX file without its build details."""
    model = onnx.load(str(path))
    strip_build_info(model)
    onnx.save(model, str(path))
