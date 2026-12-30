"""WavLM repair for B1.2. Operate only on the newly loaded inference model."""
import hashlib
from types import SimpleNamespace

POSITION = "wavlm.encoder.pos_conv_embed.conv"


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _materialize(net, report):
    """Replace only WavLM's weight-normalized positional Conv1d, before casting."""
    import torch
    from torch import nn
    from torch.nn.utils import parametrize

    conv = net.get_submodule(POSITION)
    _check(isinstance(conv, nn.Conv1d), "unexpected WavLM positional convolution")
    report.update(layer=POSITION, layer_type=type(conv).__name__,
                  effective_type=type(conv.weight).__name__)
    if parametrize.is_parametrized(conv, "weight"):
        chain = conv.parametrizations.weight
        report["transforms"] = [type(t).__name__ for t in chain]
        _check(len(chain) == 1 and report["transforms"] == ["_WeightNorm"]
               and type(chain[0]).__module__ == "torch.nn.utils.parametrizations",
               "unrecognized positional parametrization")
        form = "parametrizations"
        effective = conv.weight.detach().clone()
    elif isinstance(conv.weight, nn.Parameter):
        form = "already_materialized"
        effective = conv.weight.detach().clone()
    else:
        hooks = [h for h in conv._forward_pre_hooks.values()
                 if getattr(h, "name", None) == "weight"]
        report["transforms"] = [type(h).__name__ for h in hooks]
        _check(len(hooks) == 1 and report["transforms"] == ["WeightNorm"]
               and type(hooks[0]).__module__ == "torch.nn.utils.weight_norm",
               "unrecognized legacy positional weight")
        form = "legacy"
        effective = hooks[0].compute_weight(conv).detach().clone()

    report.update(form=form, shape=list(effective.shape), dtype=str(effective.dtype))
    _check(effective.device.type == "cpu" and torch.isfinite(effective).all().item(),
           "invalid native positional kernel")
    if form == "parametrizations":
        parametrize.remove_parametrizations(conv, "weight", leave_parametrized=True)
    elif form == "legacy":
        nn.utils.remove_weight_norm(conv, name="weight")
    _check(isinstance(conv.weight, nn.Parameter) and
           torch.equal(conv.weight.detach(), effective) and
           set(dict(conv.named_parameters())) == ({"weight", "bias"} if conv.bias is not None else {"weight"}),
           "positional kernel or parameter coverage changed")
    report["exact_native_kernel"] = True
    return effective


def _lengths(net, lengths):
    # Different transformers versions expose the same method on the head or backbone.
    for obj in (net, net.wavlm):
        fn = getattr(obj, "_get_feat_extract_output_lengths", None)
        if callable(fn):
            return fn(lengths)
    cfg = net.config
    _check(not getattr(cfg, "add_adapter", False) and
           len(cfg.conv_kernel) == len(cfg.conv_stride) > 0, "unknown CTC time reduction")
    for k, stride in zip(cfg.conv_kernel, cfg.conv_stride):
        lengths = (lengths - k) // stride + 1
    return lengths


def audio(meta, dev):
    import torch
    from transformers import AutoProcessor, WavLMForCTC
    import nice_plan_b_v12 as b
    import nice_et_campaign_extra_v01 as extra
    from nice_et36_worker import strict_load

    data, xs = extra.audio_manifest(False)
    proc = AutoProcessor.from_pretrained(meta["path"], local_files_only=True, trust_remote_code=False)
    net = strict_load(WavLMForCTC, meta, "wavlm")
    _check(net.config.hidden_size == 768 and net.config.num_hidden_layers == 12 and
           net.lm_head.out_features == len(proc.tokenizer) and len(xs) == 100,
           "WavLM CTC head or cohort mismatch")

    def prepare(rows):
        return proc(rows, sampling_rate=16000, return_tensors="pt",
                    padding="longest", return_attention_mask=True)

    batches = [prepare(xs[i:i+8]) for i in range(0, 100, 8)]
    references = [extra.words(r["text"]) for r in data["rows"]]
    denominator = sum(map(len, references))
    report = dict(stage="native_control", manifest_sha256=b.digest(data))

    @torch.inference_mode()
    def evaluate(full=False, audit=False):
        errs = total = seen = 0
        fingerprint = hashlib.sha256() if audit else None
        for batch in batches:
            b.old.check()
            x = {k: v.to(dev, torch.float16 if v.is_floating_point() else v.dtype)
                 for k, v in batch.items()}
            logits = net(**x).logits
            if not torch.isfinite(logits).all():
                raise b.NumericFailure("nonfinite WavLM CTC logits")
            sizes = _lengths(net, x["attention_mask"].sum(-1)).tolist()
            _check(len(sizes) == len(logits) and all(0 < s <= logits.shape[1] for s in sizes),
                   "invalid CTC lengths")
            ids = [seq[:size].tolist() for seq, size in zip(logits.argmax(-1), sizes)]
            hyps = proc.batch_decode(ids, skip_special_tokens=True)
            _check(len(hyps) == len(ids), "CTC decode count")
            if audit:
                fingerprint.update(logits.contiguous().view(torch.uint8).cpu().numpy().tobytes())
                fingerprint.update(b.digest([ids, hyps]).encode())
            for hyp in hyps:
                ref = references[seen]
                errs += extra.edit_distance(ref, extra.words(hyp))
                total += len(ref)
                seen += 1
        _check(seen == 100 and total == denominator > 0, "ASR denominator")
        wer = errs / total
        _check(not full or wer <= .40, "WER above admission floor")
        result = dict(score=max(0., 1-wer), wer=wer, word_errors=errs, reference_words=total)
        return (result, fingerprint.hexdigest()) if audit else result

    try:
        # One unpadded clean native control isolates the reparametrization from FP16 casting.
        sample = prepare([min(xs, key=len)])
        dtype = next(net.parameters()).dtype
        native = {k: v.to(dtype) if v.is_floating_point() else v for k, v in sample.items()}
        with torch.inference_mode():
            before = net(**native).logits
        report["stage"] = "materialize"
        effective = _materialize(net, report)
        with torch.inference_mode():
            after = net(**native).logits
            _check(torch.isfinite(before).all() and torch.equal(before, after),
                   "native WavLM logits changed")
            _check(proc.batch_decode(before.argmax(-1), skip_special_tokens=True) ==
                   proc.batch_decode(after.argmax(-1), skip_special_tokens=True),
                   "native WavLM decode changed")
        report.update(exact_native_logits=True, exact_native_decode=True, stage="mask")
        entries, _, excluded, unknown = b.masks(net)
        report.update(unmapped=unknown[:30], excluded_count=len(excluded))
        _check(not unknown, "unmapped WavLM parameters")
        pt = b.Noise(net, dev)
        names = [row["name"] for row in pt.mask]
        _check(len(names) == len(set(names)) == len(entries) and
               names.count(POSITION + ".weight") == 1 and
               pt.count + sum(row["numel"] for row in pt.excluded) == pt.total,
               "invalid WavLM mask coverage")
        kernel = net.get_submodule(POSITION).weight
        _check(torch.equal(kernel, effective.to(kernel)), "cast positional kernel changed")
        report.update(mask_sha256=pt.mask_hash, total=pt.total, perturbed=pt.count,
                      stage="restore", control_utterances=100)
        clean_hash = b.model_digest(net)
        clean = evaluate(audit=True)
        try:
            pt.apply(.10, b.seed("wavlm", 10, 0, "w"), b.seed("wavlm", 10, 0, "b"))
            _check(not torch.equal(kernel, effective.to(kernel)), "positional kernel not perturbed")
        finally:
            pt.restore()
        _check(b.model_digest(net) == clean_hash and evaluate(audit=True) == clean,
               "WavLM restoration changed state, logits or decode")
        report.update(stage="verified", exact_fp16_restore=True, clean_wer=clean[0]["wer"],
                      clean_output_sha256=clean[1], formal_rows_added=0)
    finally:
        b.emit("wavlm", "weight_norm", report)
    return SimpleNamespace(model=net, pert=pt, eval=evaluate, manifest=b.digest(data))
