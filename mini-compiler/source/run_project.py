"""One entry point for generation, compilation, numerical gates and measurement."""
import sys, os, csv, json, shutil, subprocess, platform, re
from datetime import datetime, timezone
from pathlib import Path
import torch, numpy as np
from model import make_model, SEED
from capture_fx import capture, describe
from mini_ir import from_fx, extract_params
from fusion_pass import fuse_linear_relu
from cost_model import graph_cost, PROFILES
from lower_cpp import generate_cpp
from benchmark import run_benchmark
from tests.test_project import run_tests

ROOT = Path(__file__).resolve().parents[1]

def dump(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")

def main():
    torch.set_num_threads(1)
    for folder in ["generated","results","diagrams","docs","presentation"]:
        (ROOT/folder).mkdir(parents=True,exist_ok=True)
    compiler=os.environ.get("CXX") or shutil.which("clang++") or shutil.which("clang++-18")
    if not compiler:
        raise RuntimeError("Clang required for true LLVM IR output. Set CXX=/path/to/clang++")
    compile_log=[]
    def command(args):
        r=subprocess.run(args,text=True,capture_output=True)
        compile_log.append({"command":args,"exit_code":r.returncode,"stdout":r.stdout,"stderr":r.stderr})
        if r.returncode:raise RuntimeError(r.stderr)
        return r.stdout
    graph_sets=[]; costs=[]
    for edge in [False,True]:
        model=make_model(edge);params=extract_params(model);graphs={}
        for batch in [1,8]:
            fx=capture(model,batch);baseline=from_fx(fx);fused=fuse_linear_relu(baseline)
            graphs[f"baseline_b{batch}"]=baseline;graphs[f"fused_b{batch}"]=fused
            if not edge:
                (ROOT/f"results/fx_graph_b{batch}.txt").write_text(str(fx.graph))
                dump(ROOT/f"results/fx_nodes_b{batch}.json",describe(fx))
                dump(ROOT/f"results/mini_ir_baseline_b{batch}.json",baseline.to_dict())
                dump(ROOT/f"results/mini_ir_fused_b{batch}.json",fused.to_dict())
                for profile in PROFILES:
                    for variant,g in [("baseline",baseline),("fused",fused)]:
                        costs.append({"variant":variant,**graph_cost(g,params,profile)})
        filename="generated_edge" if edge else "generated"
        generate_cpp(graphs,params,ROOT/f"generated/{filename}.cpp")
        command([compiler,"-std=c++17","-O2","-ffp-contract=off","-fPIC","-shared",
                 str(ROOT/f"generated/{filename}.cpp"),"-o",str(ROOT/f"generated/lib{filename}.so")])
        if not edge:
            for opt,out in [("-O0","generated.ll"),("-O2","generated_O2.ll")]:
                command([compiler,"-std=c++17",opt,"-ffp-contract=off","-S","-emit-llvm",
                         str(ROOT/f"generated/{filename}.cpp"),"-o",str(ROOT/f"generated/{out}")])
            # Compile the emitted LLVM IR itself into a library to check the artifact path.
            command([compiler,"-O2","-fPIC","-shared",str(ROOT/"generated/generated.ll"),
                     "-o",str(ROOT/"generated/libfrom_ir.so")])
    dump(ROOT/"results/cost_model.json",costs)
    with (ROOT/"results/cost_model.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(costs[0]));w.writeheader();w.writerows(costs)
    tests=run_tests(ROOT,ROOT/"generated/libgenerated.so",ROOT/"generated/libgenerated_edge.so")
    # Independently execute the library compiled back from .ll for both batches.
    import ctypes
    lib=ctypes.CDLL(str(ROOT/"generated/libfrom_ir.so"));model=make_model()
    for batch in [1,8]:
        x=torch.linspace(-1,1,batch*32).reshape(batch,32);y=np.empty((batch,16),np.float32)
        fn=getattr(lib,f"fused_b{batch}");ptr=ctypes.POINTER(ctypes.c_float);fn.argtypes=[ptr,ptr];fn.restype=None
        fn(x.numpy().ctypes.data_as(ptr),y.ctypes.data_as(ptr))
        with torch.no_grad():ref=model(x).numpy()
        err=float(np.max(np.abs(ref-y)));ok=bool(np.allclose(y,ref,rtol=1e-5,atol=1e-6))
        tests.append({"name":f"execute_recompiled_LLVM_IR_b{batch}","expected":"matches PyTorch",
                      "actual":{"max_abs_error":err},"status":"PASS" if ok else "FAIL"})
        if not ok:raise AssertionError(tests[-1])
    summary=run_benchmark(ROOT,compiler)
    dump(ROOT/"results/tests.json",tests)
    passed=sum(t["status"]=="PASS" for t in tests)
    max_error=max((t["actual"].get("max_abs_error",0) if isinstance(t["actual"],dict) else 0) for t in tests)
    lines=["Hardware-Aware Mini AI Compiler — actual execution log",
           f"UTC: {datetime.now(timezone.utc).isoformat()}",f"seed={SEED}; FP32; batch=1,8; rtol=1e-5; atol=1e-6"]
    for t in tests:lines.append(f"{t['status']} | {t['name']} | expected={t['expected']} | actual={t['actual']}")
    lines += [f"SUMMARY: {passed}/{len(tests)} PASS",f"MAX ABS ERROR vs PyTorch: {max_error:.9g}",
              "CPU benchmark: results/cpu_benchmark_summary.json (separate from model estimates)"]
    (ROOT/"results/verification_log.txt").write_text("\n".join(lines)+"\n")
    dump(ROOT/"results/verification_summary.json",{"passed":passed,"total":len(tests),"max_abs_error":max_error,
        "seed":SEED,"rtol":1e-5,"atol":1e-6,"dtype":"FP32","batches":[1,8]})
    compiler_version=command([compiler,"--version"])
    cpu="unknown"
    if Path('/proc/cpuinfo').exists():
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):cpu=line.split(':',1)[1].strip();break
    dump(ROOT/"results/environment.json",{"python":sys.version,"torch":torch.__version__,"numpy":np.__version__,
        "compiler":compiler_version,"platform":platform.platform(),"cpu":cpu,"torch_threads":1,
        "compile_flags":"-O2 -ffp-contract=off; noinline stage boundaries; no fast-math",
        "host_measurement":"CPU only, shared execution environment",
        "timestamp_utc":datetime.now(timezone.utc).isoformat()})
    dump(ROOT/"generated/compiler_commands.json",compile_log)
    (ROOT/"generated/compiler_output.txt").write_text("\n\n".join(
        "$ "+" ".join(r['command'])+f"\nexit={r['exit_code']}\n"+r['stdout']+r['stderr'] for r in compile_log))
    # Save representative excerpts from the actual generated artifacts on every run.
    cpp = (ROOT/"generated/generated.cpp").read_text()
    cpp_stage = re.search(r'static NOINLINE void stage_fused_b1_0\(.*?^}', cpp, re.M | re.S).group()
    (ROOT/"generated/cpp_stage_excerpt.cpp").write_text(cpp_stage + "\n")
    llvm = (ROOT/"generated/generated.ll").read_text()
    functions = re.findall(r'^define [^\n]*\{.*?^}', llvm, re.M | re.S)
    stage = next(f for f in functions if "stage_fused_b1_0" in f.splitlines()[0])
    (ROOT/"generated/llvm_stage_excerpt.ll").write_text(stage + "\n")
    stage_lines = stage.splitlines()
    multiply = next(i for i, line in enumerate(stage_lines) if "fmul float" in line)
    (ROOT/"generated/llvm_slide_excerpt.ll").write_text("\n".join(stage_lines[multiply-2:multiply+6]) + "\n")
    print(f"{passed}/{len(tests)} PASS; max abs error={max_error:.9g}")
    print(json.dumps(summary,indent=2))

if __name__ == "__main__":main()
