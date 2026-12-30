"""Capture model structure, then explicitly propagate shapes using an example."""
import torch
from torch.fx import symbolic_trace
from torch.fx.passes.shape_prop import ShapeProp

def capture(model, batch):
    graph_module = symbolic_trace(model)
    ShapeProp(graph_module).propagate(torch.zeros(batch, 32, dtype=torch.float32))
    return graph_module

def describe(graph_module):
    rows = []
    for node in graph_module.graph.nodes:
        meta = node.meta.get("tensor_meta")
        rows.append({"name": node.name, "kind": node.op, "target": str(node.target),
                     "inputs": [n.name for n in node.all_input_nodes],
                     "shape": list(meta.shape) if meta else None,
                     "dtype": str(meta.dtype) if meta else None})
    return rows
