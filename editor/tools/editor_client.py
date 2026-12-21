"""Pod-side entry point for the editor's helper.   python editor_client.py <run_dir> py|forward|wait|status [id]
py: runs the code on stdin in the persistent session and prints its output.
forward: submits the JSON request on stdin, prints the pass id.   wait <id>: prints the result, or 'still running'."""
import glob, json, os, subprocess, sys, time
RUN, cmd = os.path.abspath(sys.argv[1]), sys.argv[2]
CFG = json.load(open(f"{RUN}/config.json"))
nxt = lambda pat: 1 + max([int(os.path.basename(p).split("_")[1].split(".")[0]) for p in glob.glob(pat)] + [0])
if cmd == "py":
    k = nxt(f"{RUN}/queue/cmd_*.py"); code = sys.stdin.read()
    open(f"{RUN}/queue/cmd_{k:04d}.py.tmp", "w").write(code); os.replace(f"{RUN}/queue/cmd_{k:04d}.py.tmp", f"{RUN}/queue/cmd_{k:04d}.py")
    out = f"{RUN}/queue/out_{k:04d}.txt"
    while not os.path.exists(out): time.sleep(0.3)
    print(open(out).read())
elif cmd == "forward":
    os.makedirs(f"{RUN}/passes", exist_ok=True)
    try: req = json.loads(sys.stdin.read())
    except Exception as e: sys.exit(f"the request is not valid JSON: {e}")
    k = nxt(f"{RUN}/passes/req_*.json")
    json.dump(req, open(f"{RUN}/passes/req_{k}.json", "w"), indent=1)
    subprocess.Popen(["setsid", "nohup", "/root/vllm-env/bin/python", "/workspace/wsp/editor_tools/forward_tool.py", RUN, str(k)],
                     stdout=open(f"{RUN}/passes/out_{k}.txt", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    print(f"submitted as pass {k}; get the result with: wait {k}")
elif cmd == "wait":
    res, t0 = f"{RUN}/passes/res_{sys.argv[3]}.json", time.time()
    while not os.path.exists(res) and time.time() - t0 < 500: time.sleep(2)
    print(open(res).read() if os.path.exists(res) else f"pass {sys.argv[3]} is still running; call wait {sys.argv[3]} again")
else:
    s = json.load(open(f"{RUN}/state.json")) if os.path.exists(f"{RUN}/state.json") else {}
    print(json.dumps({"python_runs_used": s.get("python_runs", 0), "python_runs_total": CFG["max_runs"],
                      "forward_passes_used": s.get("forward_passes", 0), "forward_passes_total": CFG["max_passes"]}))
