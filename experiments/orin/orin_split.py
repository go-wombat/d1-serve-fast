"""One box request on a frame split into the vision encoder with its projector and the rest of the forward (language
layers), each timed with the GPU synchronized, the server in-process; the Orin recipe's switches are environment
variables (docs/orin-recipe.md):

    BIG_GPU=1        inductor's matmul templates on the 8-SM Orin, the INT8 matmuls' scaling fused into them
    INT8_WHOLE=1     the MLP's gate/up INT8 weights as one matmul, not two halves joined by a cat
    TRT_VISION=...   TensorRT engines of the vision tower with its projector, by grid: "32,40=a.plan;24,24=b.plan"
    SCORE_BOXES=DIR SCORE_OUT=FILE   then bench/score.py --boxes on DIR, for bench/compare_boxes.py

python3 orin_split.py FRAME.jpg -- SERVER ARGS"""
import base64, http.client, http.server, json, os, statistics, sys, threading, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

FRAME = sys.argv[1]
server_args = sys.argv[sys.argv.index('--') + 1:]
BODY = json.dumps({"images": ["data:image/jpeg;base64," + base64.b64encode(open(FRAME, "rb").read()).decode()],
                   "questions": {"where": {"type": "box", "instructions": "Where is the aircraft or drone?"}}})


def run(self, poll_interval=0.5):
    import torch
    threading.Thread(target=original, args=(self, poll_interval), daemon=True).start()
    model = model_box["model"]
    engine = model.engine
    rows = {"vision": [], "forward": []}

    def timed(obj, attr, label):
        inner = getattr(obj, attr)

        def wrapper(*a, **kw):
            torch.cuda.synchronize()
            t = time.perf_counter()
            out = inner(*a, **kw)
            torch.cuda.synchronize()
            rows[label].append((time.perf_counter() - t) * 1000)
            return out
        setattr(obj, attr, wrapper)
    if os.environ.get("TRT_VISION"):  # TensorRT engines of the vision tower and projector: "H,W=engine.plan;..." by grid
        import mmap
        import tensorrt as trt
        from transformers.modeling_outputs import BaseModelOutputWithPooling
        torch.cuda.empty_cache()
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        engines = {}
        for item in os.environ["TRT_VISION"].split(";"):
            grid, path = item.split("=")
            with open(path, "rb") as f:
                plan = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                engine_trt = runtime.deserialize_cuda_engine(plan)
                plan.close()
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            dtypes = {trt.float32: torch.float32, trt.float16: torch.float16}
            x_dtype = dtypes[engine_trt.get_tensor_dtype("x")]
            out = torch.empty(tuple(engine_trt.get_tensor_shape("y")), dtype=dtypes[engine_trt.get_tensor_dtype("y")],
                              device="cuda")
            engines[(1, *map(int, grid.split(",")))] = (engine_trt, engine_trt.create_execution_context(), out, x_dtype)
        stock = model.model.get_image_features

        def trt_features(pixel_values, image_grid_thw, **kwargs):
            found = engines.get(tuple(image_grid_thw[0].tolist())) if image_grid_thw.shape[0] == 1 else None
            if found is None:
                return stock(pixel_values, image_grid_thw, **kwargs)
            _, context, out, x_dtype = found
            x = pixel_values.to(x_dtype).contiguous()
            context.set_tensor_address("x", x.data_ptr())
            context.set_tensor_address("y", out.data_ptr())
            context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
            return BaseModelOutputWithPooling(pooler_output=(out.to(torch.bfloat16),))
        model.model.get_image_features = trt_features
    timed(model.model, "get_image_features", "vision")
    timed(engine, "_slot_logits", "forward")

    def post():
        c = http.client.HTTPConnection("127.0.0.1", self.server_address[1], timeout=900)
        c.request("POST", "/v1/systemone", BODY, {"Content-Type": "application/json"})
        return json.loads(c.getresponse().read())["runtime_ms"]
    for _ in range(4):
        post()
    for v in rows.values():
        v.clear()
    runtimes = [post() for _ in range(15)]
    vision, forward = statistics.median(rows["vision"]), statistics.median(rows["forward"])
    print(f"server {statistics.median(runtimes)} ms; forward {forward:.1f} ms = vision with projector {vision:.1f} ms "
          f"+ language layers and the rest {forward - vision:.1f} ms", flush=True)
    if os.environ.get("SCORE_BOXES"):  # the box answers on a set, for bench/compare_boxes.py
        import subprocess
        subprocess.run([sys.executable, str(REPO / "bench/score.py"), "--url", f"http://127.0.0.1:{self.server_address[1]}",
                        "--boxes", os.environ["SCORE_BOXES"], "--out", os.environ["SCORE_OUT"]], check=False)
    os._exit(0)


if os.environ.get("BIG_GPU"):  # inductor's GEMM templates on the 8-SM Orin, the INT8 matmuls' scaling fused into them
    import torch._inductor.config as inductor_config
    import torch._inductor.utils as inductor_utils
    inductor_utils.is_big_gpu = lambda *a, **k: True
    inductor_config.force_fuse_int_mm_with_mul = True
model_box = {}
import transformers
_load = transformers.AutoModel.from_pretrained
def _capture(*a, **kw):
    model_box["model"] = _load(*a, **kw)
    return model_box["model"]
transformers.AutoModel.from_pretrained = _capture
original = http.server.ThreadingHTTPServer.serve_forever
http.server.ThreadingHTTPServer.serve_forever = run
sys.argv = ["d1_serve_fast", *server_args]
sys.path.insert(0, str(REPO))
from d1_serve_fast import server  # noqa: E402
if os.environ.get("INT8_WHOLE"):  # the MLP's gate/up INT8 weights as one matmul, not two halves joined by a cat
    split_linears = server.int8_linears

    def whole_linears(torch, backbone, names):
        split_linears(torch, backbone, names)
        for module in backbone.modules():
            parts = getattr(module, "int8_parts", None)
            if parts is not None and len(parts) > 1:
                module.int8_parts = [torch.cat(parts)]
                del parts
                torch.cuda.empty_cache()
    server.int8_linears = whole_linears
server.main()
