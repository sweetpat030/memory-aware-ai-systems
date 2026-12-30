"""Generate actual C++ from MiniIR. Clang, not this script, emits LLVM IR."""
from pathlib import Path
import re

def ident(name):
    return "v_" + re.sub(r"[^a-zA-Z0-9_]", "_", name)

def float_literal(v):
    s = format(float(v), ".9g")
    return s + ("f" if "." in s or "e" in s.lower() else ".0f")

def generate_cpp(graphs, params, output):
    lines = ["// Generated from MiniIR. Static FP32 shapes; no external ML runtime.",
             "#include <cstddef>", "#include <cmath>",
             "#if defined(__clang__) || defined(__GNUC__)",
             "#define NOINLINE __attribute__((noinline))", "#else", "#define NOINLINE", "#endif"]
    keys = sorted({n.params_key for g in graphs.values() for n in g.nodes if n.params_key is not None})
    for key in keys:
        for suffix, short in [(".weight", "w"), (".bias", "b")]:
            arr = params[key + suffix].ravel()
            vals = ", ".join(float_literal(v) for v in arr)
            lines.append(f"static const float {short}{ident(key)}[{len(arr)}] = {{{vals}}};")
    for name, graph in graphs.items():
        for index, node in enumerate(graph.nodes):
            stage = f"stage_{name}_{index}"
            lines += [f"static NOINLINE void {stage}(const float* x, float* y) {{"]
            batch = graph.input_shape[0]
            if node.op == "ReLU":
                count = batch * node.output_shape[1]
                lines += [f"  for (int i = 0; i < {count}; ++i)",
                          "    y[i] = x[i] > 0.0f ? x[i] : 0.0f;"]
            elif node.op in ["Linear", "LinearReLU"]:
                inp, out = node.input_shape[1], node.output_shape[1]
                w, b = "w" + ident(node.params_key), "b" + ident(node.params_key)
                lines += [f"  for (int row = 0; row < {batch}; ++row) {{",
                          f"    for (int o = 0; o < {out}; ++o) {{",
                          f"      float acc = {b}[o];",
                          f"      for (int k = 0; k < {inp}; ++k)",
                          f"        acc += x[row * {inp} + k] * {w}[o * {inp} + k];"]
                if node.op == "LinearReLU":
                    lines.append("      acc = acc > 0.0f ? acc : 0.0f;")
                lines += [f"      y[row * {out} + o] = acc;", "    }", "  }"]
            else:
                raise ValueError(f"Unsupported codegen op {node.op}")
            lines += ["}"]
        lines += [f'extern "C" NOINLINE void {name}(const float* x, float* y) {{']
        for node in graph.nodes[:-1]:
            lines.append(f"  float {ident(node.name)}[{batch * node.output_shape[1]}];")
        for index, node in enumerate(graph.nodes):
            src = "x" if node.inputs[0] == graph.input_name else ident(node.inputs[0])
            dst = "y" if node.name == graph.output_name else ident(node.name)
            lines.append(f"  stage_{name}_{index}({src}, {dst});")
        lines += ["}"]
    Path(output).write_text("\n".join(lines) + "\n")
    return "\n".join(lines)
