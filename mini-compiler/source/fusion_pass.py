"""Pattern rewrite with a sole-consumer safety check."""
from copy import deepcopy
from collections import Counter
from dataclasses import replace

def fuse_linear_relu(graph):
    result = deepcopy(graph)
    uses = Counter(source for n in graph.nodes for source in n.inputs)
    uses[graph.output_name] += 1  # A visible graph output is also a consumer.
    fused = []; i = 0
    while i < len(graph.nodes):
        linear = graph.nodes[i]
        relu = graph.nodes[i + 1] if i + 1 < len(graph.nodes) else None
        legal = (relu is not None and linear.op == "Linear" and relu.op == "ReLU"
                 and relu.inputs == [linear.name] and uses[linear.name] == 1
                 and linear.output_shape == relu.input_shape)
        if legal:
            # Keep ReLU's result name so downstream dependencies remain valid.
            # Linear's input/output sizes remain unchanged; the ReLU node IO disappears.
            node = replace(linear, name=relu.name, op="LinearReLU",
                           relu_comparisons=relu.relu_comparisons)
            fused.append(node); i += 2
        else:
            fused.append(deepcopy(linear)); i += 1
    result.nodes = fused
    return result
