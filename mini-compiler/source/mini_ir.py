"""A small project IR, not MLIR. Only a linear FP32 chain is supported."""
from dataclasses import dataclass, field, asdict
from copy import deepcopy
import numpy as np
import torch
from torch import nn

@dataclass
class IRNode:
    name: str
    op: str
    inputs: list[str]
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    params_key: str | None = None
    matmul_flops: int = 0
    bias_adds: int = 0
    relu_comparisons: int = 0
    activation_bytes: int = 0
    attrs: dict = field(default_factory=dict)

@dataclass
class MiniGraph:
    input_name: str
    input_shape: tuple[int, ...]
    nodes: list[IRNode]
    output_name: str
    def to_dict(self):
        return asdict(self)

def from_fx(graph_module):
    modules = dict(graph_module.named_modules())
    nodes = []; input_name = None; input_shape = None; output_name = None
    for node in graph_module.graph.nodes:
        if node.op == "placeholder":
            if input_name is not None:
                raise ValueError("Only one input is supported")
            meta = node.meta["tensor_meta"]
            if meta.dtype != torch.float32 or len(meta.shape) != 2:
                raise ValueError("Only rank-2 FP32 inputs are supported")
            input_name, input_shape = node.name, tuple(meta.shape)
        elif node.op == "call_module":
            module = modules[str(node.target)]
            if len(node.all_input_nodes) != 1:
                raise ValueError("Only unary tensor dependencies are supported")
            source = node.all_input_nodes[0]
            in_shape = tuple(source.meta["tensor_meta"].shape)
            out_shape = tuple(node.meta["tensor_meta"].shape)
            batch = in_shape[0]
            io_bytes = (int(np.prod(in_shape)) + int(np.prod(out_shape))) * 4
            if isinstance(module, nn.Linear):
                if module.bias is None:
                    raise ValueError("This prototype requires Linear bias")
                ir = IRNode(node.name, "Linear", [source.name], in_shape, out_shape,
                            str(node.target), 2 * batch * module.in_features * module.out_features,
                            batch * module.out_features, 0, io_bytes,
                            {"in_features": module.in_features, "out_features": module.out_features})
            elif isinstance(module, nn.ReLU) and not module.inplace:
                ir = IRNode(node.name, "ReLU", [source.name], in_shape, out_shape,
                            relu_comparisons=int(np.prod(out_shape)), activation_bytes=io_bytes)
            else:
                raise ValueError(f"Unsupported module: {type(module).__name__}")
            nodes.append(ir)
        elif node.op == "output":
            if len(node.all_input_nodes) != 1:
                raise ValueError("Only one tensor output is supported")
            output_name = node.all_input_nodes[0].name
        else:
            raise ValueError(f"Unsupported FX node: {node.op}/{node.target}")
    if not input_name or not output_name:
        raise ValueError("Missing graph input/output")
    # Explicitly reject general DAGs here. The optimizer separately tests multi-use safety.
    previous = input_name
    for n in nodes:
        if n.inputs != [previous]:
            raise ValueError("Frontend currently supports only a single linear chain")
        previous = n.name
    return MiniGraph(input_name, input_shape, nodes, output_name)

def extract_params(model):
    return {name: value.detach().cpu().numpy().copy()
            for name, value in model.state_dict().items()}

def execute(graph, params, x):
    """Reference interpreter. Fused epilogue stores no pre-ReLU tensor."""
    values = {graph.input_name: np.asarray(x, dtype=np.float32)}
    for node in graph.nodes:
        a = values[node.inputs[0]]
        if node.op == "ReLU":
            y = np.maximum(a, np.float32(0))
        elif node.op == "Linear":
            y = a @ params[node.params_key + ".weight"].T + params[node.params_key + ".bias"]
        elif node.op == "LinearReLU":
            w, b = params[node.params_key + ".weight"], params[node.params_key + ".bias"]
            y = np.empty(node.output_shape, dtype=np.float32)
            for row in range(a.shape[0]):
                for out in range(w.shape[0]):
                    acc = np.float32(b[out])
                    for k in range(w.shape[1]):
                        acc = np.float32(acc + np.float32(a[row, k] * w[out, k]))
                    y[row, out] = acc if acc > 0 else np.float32(0)
        else:
            raise ValueError(node.op)
        values[node.name] = y.astype(np.float32, copy=False)
    return values[graph.output_name]
