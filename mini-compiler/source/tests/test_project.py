"""Meaningful gates: values, rewrite legality, explicit arithmetic and generated code."""
import ctypes, json, math
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from model import make_model, input_cases
from capture_fx import capture
from mini_ir import from_fx, extract_params, execute
from fusion_pass import fuse_linear_relu
from cost_model import graph_cost, PROFILES

RTOL = 1e-5
ATOL = 1e-6

def run_tests(root, library_path, edge_library_path):
    logs=[]
    def record(name, expected, actual, ok):
        logs.append({"name":name,"expected":expected,"actual":actual,"status":"PASS" if ok else "FAIL"})
        if not ok:
            raise AssertionError(f"{name}: {actual}")
    native = ctypes.CDLL(str(library_path)); edge_native = ctypes.CDLL(str(edge_library_path))
    def native_call(lib, name, x, batch):
        fn=getattr(lib,name); ptr=ctypes.POINTER(ctypes.c_float); fn.argtypes=[ptr,ptr];fn.restype=None
        arr=np.ascontiguousarray(x,dtype=np.float32);out=np.empty((batch,16),dtype=np.float32)
        fn(arr.ctypes.data_as(ptr),out.ctypes.data_as(ptr));return out
    for force_zero in [False, True]:
        model=make_model(force_zero); params=extract_params(model)
        for batch in [1,8]:
            graph=from_fx(capture(model,batch));fused=fuse_linear_relu(graph)
            ops=[n.op for n in fused.nodes]
            record(f"fusion_structure_b{batch}_edge{force_zero}","[LinearReLU,Linear]",ops,ops==["LinearReLU","Linear"])
            for case,x in input_cases(batch).items():
                with torch.no_grad():reference=model(x).numpy()
                lib=edge_native if force_zero else native
                outputs={"python_baseline":execute(graph,params,x.numpy()),
                         "python_fused":execute(fused,params,x.numpy()),
                         "cpp_baseline":native_call(lib,f"baseline_b{batch}",x.numpy(),batch),
                         "cpp_fused":native_call(lib,f"fused_b{batch}",x.numpy(),batch)}
                for impl,actual in outputs.items():
                    err=float(np.max(np.abs(actual-reference)))
                    record(f"{impl}_b{batch}_{case}_zero_relu{force_zero}",
                           f"allclose(rtol={RTOL},atol={ATOL})",{"max_abs_error":err},
                           bool(np.allclose(actual,reference,rtol=RTOL,atol=ATOL)))
                if force_zero:
                    hidden=torch.relu(model[0](x))
                    record(f"relu_all_zero_b{batch}_{case}",0,int(torch.count_nonzero(hidden)),bool(torch.count_nonzero(hidden)==0))
                    expect=model[2].bias.detach().numpy()[None,:].repeat(batch,axis=0)
                    record(f"zero_relu_output_is_bias2_b{batch}_{case}","output=bias2",
                           float(np.max(np.abs(reference-expect))),bool(np.array_equal(reference,expect)))
            if not force_zero:
                multi=deepcopy(graph);multi.output_name=graph.nodes[0].name
                record(f"multi_use_fusion_guard_b{batch}",3,len(fuse_linear_relu(multi).nodes),len(fuse_linear_relu(multi).nodes)==3)
                for profile in PROFILES:
                    a=graph_cost(graph,params,profile);b=graph_cost(fused,params,profile)
                    # Independent hand formulas, not calls to implementation helpers.
                    expected={"flops":6144*batch,"bias":80*batch,"relu":64*batch,
                              "params":12608,"before":12608+1216*batch,
                              "after":12608+704*batch,"saved":512*batch,
                              "sram_before":12608+512*batch,"sram_after":12608+384*batch}
                    checks=[("matmul_flops",a["matmul_flops"],expected["flops"]),
                            ("bias_adds",a["bias_adds"],expected["bias"]),
                            ("relu_compares",a["relu_comparisons"],expected["relu"]),
                            ("parameter_bytes",a["parameter_bytes"],expected["params"]),
                            ("bytes_before",a["total_bytes"],expected["before"]),
                            ("bytes_after",b["total_bytes"],expected["after"]),
                            ("bytes_saved",a["total_bytes"]-b["total_bytes"],expected["saved"]),
                            ("sram_before",a["peak_resident_bytes"],expected["sram_before"]),
                            ("sram_after",b["peak_resident_bytes"],expected["sram_after"])]
                    for label,actual,wanted in checks:
                        record(f"cost_{label}_b{batch}_{profile.name}",wanted,actual,actual==wanted)
                    for label,c in [("base",a),("fused",b)]:
                        wanted=max(expected["flops"]/profile.peak_flops_s,
                                   expected["before" if label=="base" else "after"]/profile.bandwidth_bytes_s)*1e6
                        record(f"time_bound_b{batch}_{profile.name}_{label}",wanted,
                               c["estimated_lower_bound_us"],math.isclose(wanted,c["estimated_lower_bound_us"],rel_tol=1e-12))
    bad=nn.Sequential(nn.Linear(32,64),nn.Sigmoid(),nn.Linear(64,16)).eval()
    try:from_fx(capture(bad,1));rejected=False
    except ValueError:rejected=True
    record("unsupported_sigmoid_rejected","ValueError",rejected,rejected)
    ll=(root/"generated/generated.ll").read_text()
    for token in ["define", "load float", "store float", "fmul", "fadd", "br label", "ret void"]:
        record("llvm_contains_"+token,"present",token in ll,token in ll)
    return logs
