"""Gemma 3 diagnostic for an isolated GPU worker. Never writes candidate rows."""
import gc
import math
from pathlib import Path

MODEL = "gemma3_1b"
WINDOW = 512
# Frozen in Shard 37 before the original failed evaluation.
TOKEN_SHA = "bbeb59a89e50f478d94e7895b3dff9a066df057ea721da82ea3ccfbf077bf89c"


def _baseline(m, b):
    """Run the unmodified B1.2 evaluator. Remove only the hooks owned here."""
    calls = 0

    def count(module, args):
        nonlocal calls
        calls += 1

    handles = []
    try:
        handles.append(m.model.register_forward_pre_hook(count))
        handles.append(m.model.register_forward_hook(b.finite_hook))
        metrics = b.evaluate(m)
        return dict(status="ok" if metrics["score"] > 0 else "invalid_baseline",
                    windows=calls, metrics=metrics)
    except (b.NumericFailure, b.large.NumericalFailure) as exc:
        # The reference evaluator visits disjoint windows in order, one call each.
        return dict(status="numeric_failure", error=type(exc).__name__,
                    offset=(calls-1)*WINDOW if calls else None, windows=calls)
    finally:
        for h in reversed(handles):
            h.remove()


def _ops(net, x):
    """Trace arithmetic kernels separately from the reference run.

    Avoid interpreting initializers, masked-fill and causal -inf sentinels
    as arithmetic overflow. Keep negative-only infinities as separate evidence.
    """
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from nice_plan_b_v12_precision_shard35 import stats, bad, tensors

    scope, handles, found = [], [], {}
    watch = {"mm", "bmm", "addmm", "matmul", "linear", "mv", "add", "sub", "mul",
             "div", "pow", "exp", "rsqrt", "sqrt", "sum", "mean", "tanh", "gelu",
             "silu", "_softmax", "_to_copy", "native_layer_norm", "rms_norm"}

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kw = kwargs or {}
            tag = str(func)
            op = tag.split(".")[1] if "." in tag else tag
            out = func(*args, **kw)
            if "first_nonfinite" in found or (
                    op not in watch and "scaled_dot_product" not in op):
                return out
            # Auxiliary outputs from fused attention may contain workspaces.
            y = out[0] if isinstance(out, (tuple, list)) and out else out
            for t in tensors(y):
                peak = float(t.detach().abs().amax())
                if math.isfinite(peak):
                    if peak <= 65504 or "first_above_half_range" in found:
                        continue
                    key = "first_above_half_range"
                elif not bool((t.isnan() | t.isposinf()).any()):
                    key = "first_negative_inf_only"
                else:
                    key = "first_nonfinite"
                if key not in found:
                    inputs = stats((args, kw))
                    found[key] = dict(op=tag, path=scope[-1] if scope else None,
                                      inputs_finite=not bad(inputs), inputs=inputs,
                                      output=stats(t))
            return out

    def leave(mod, args, result):
        scope.pop()

    try:
        for path, mod in net.named_modules():
            handles.append(mod.register_forward_pre_hook(
                lambda mod, args, p=path: scope.append(p)))
            handles.append(mod.register_forward_hook(leave))
        with Observe():
            result = net(x)
        found["output_nonfinite"] = not bool(torch.isfinite(result).all())
        return found
    finally:
        for h in reversed(handles):
            h.remove()


def _trace(m, offset, b):
    """A fresh forward without the fail-fast hook, using the same token window."""
    import torch
    from nice_plan_b_v12_precision_shard35 import layers

    class Text(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, ids):
            return self.model(input_ids=ids, use_cache=False).logits

    x = m.sub[offset:offset+WINDOW].to(m.dev).unsqueeze(0)
    if x.shape[1] < 2:
        raise ValueError("invalid window")
    net = Text(m.model).eval()
    result = dict(offset=offset, length=x.shape[1], window_sha256=b.digest(x[0].tolist()))
    with torch.inference_mode():
        b.old.check()
        for name, probe in (("layers", layers), ("operators", _ops)):
            try:
                info = probe(net, x)
                if name == "layers":
                    events = info.pop("events")
                    info["event_count"] = len(events)
                    info["first_bad_output"] = next(
                        (e for e in events if e["side"] == "out" and any(
                            t["nan"] or t["posinf"] or t["neginf"] for t in e["tensors"])), None)
                result[name] = info
            except (RuntimeError, TypeError, ValueError, AttributeError, IndexError, ImportError) as err:
                result[name] = dict(instrument_error=type(err).__name__)
    return result


def _one(meta, dev, mode, identity, reference_offset, worker):
    import torch
    b = worker.b
    # FP16 follows the original load, cast, tied-weight and restore path.
    # Each comparison starts from native CPU weights, never widened FP16.
    m = worker.language(MODEL, meta, dev if mode == "fp16" else torch.device("cpu"))
    if mode == "fp16":
        m.pert.restore()
    else:
        dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[mode]
        m.model.to(device=dev, dtype=dtype).eval()
        if hasattr(m.model, "tie_weights"):
            m.model.tie_weights()
        m.dev = dev
    sig = dict(model_state_sha256=m.pert.model_hash, manifest_sha256=m.manifest,
               mask_sha256=m.pert.mask_hash, tokens=len(m.sub))
    if m.manifest != TOKEN_SHA or len(m.sub) != 8020:
        raise ValueError("Shard 37 token manifest changed")
    if identity and sig != identity:
        raise ValueError("precision comparison input drift")
    identity.update(sig)
    lengths = []
    with torch.inference_mode():
        for length in (16, 64, 128, WINDOW):
            b.old.check()
            x = m.sub[:length].to(dev).unsqueeze(0)
            output = m.model(input_ids=x, use_cache=False).logits
            lengths.append(dict(length=x.shape[1], finite=bool(torch.isfinite(output).all())))
            del output
    base = _baseline(m, b)
    result = dict(mode=mode, input=sig, length_scan=lengths, baseline=base)
    if mode == "fp16" and base["status"] == "ok":
        result["repeat"] = _baseline(m, b)
    # Preserve the baseline even if an optional instrumentation pass fails.
    b.emit(MODEL, "baseline_" + mode, result)
    offset = base.get("offset")
    target = offset if offset is not None else reference_offset
    if target is not None:
        result["trace"] = _trace(m, target, b)
    if offset is not None and reference_offset is not None and offset != reference_offset:
        result["fp16_window_trace"] = _trace(m, reference_offset, b)
    return result


def diagnose(meta, dev):
    """Return diagnostic evidence. fp16_ok only enables normal admission checks."""
    import torch
    import nice_et36_worker as worker
    b = worker.b
    worker.require(dev.type == "cuda" and meta["revision"] == worker.old.PINS[MODEL]
                   and meta["repo"] == b.REG[MODEL]["checkpoint"], "Gemma identity mismatch")
    worker.require(meta["files"] and all(
        b.sha(Path(meta["path"])/f) == sha for f, sha in meta["files"].items()),
        "snapshot changed")
    result = dict(model=MODEL, revision=meta["revision"], window=WINDOW,
                  fp16_ok=False, formal_rows_added=0, candidate_rows_added=0,
                  precision={}, identity={})
    reference = None
    for mode in ("fp16", "bf16", "fp32"):
        b.old.check()
        try:
            r = _one(meta, dev, mode, result["identity"], reference, worker)
        except TimeoutError:
            raise
        except (RuntimeError, ValueError, ImportError, TypeError, AttributeError, IndexError) as err:
            r = dict(mode=mode, error=type(err).__name__, status="diagnostic_error")
        finally:
            gc.collect()
            torch.cuda.empty_cache()
        result["precision"][mode] = r
        if mode == "fp16" and "baseline" in r:
            base = r["baseline"]
            reference = base.get("offset")
            result["fp16_ok"] = (base["status"] == "ok" and base == r.get("repeat")
                                 and r["length_scan"][-1]["finite"])
        b.emit(MODEL, "diagnostic_" + mode, r)
    b.emit(MODEL, "precision_diagnosis", result)
    return result
