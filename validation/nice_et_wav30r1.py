"""Isolated serial retry for the zero-row Wav2Vec2 candidate only."""
from pathlib import Path
import runpy
import sys
from nice_et_adapters30r1 import _ctc_conv as _original

LAYER = "wav2vec2.encoder.pos_conv_embed.conv"
NAME = "wav2vec2"
SERIAL = "nice-error-tolerance-plan-b-20261225-v12-adaptive-shard30r1"


def materialize(model, b):
    """Register the exact effective kernel as a Parameter, never the two norm factors."""
    import torch
    from torch.nn.utils import parametrize
    conv = model.get_submodule(LAYER)
    if model.config.model_type != NAME or not isinstance(conv, torch.nn.Conv1d):
        raise RuntimeError("unexpected Wav2Vec2 positional layer")
    if not parametrize.is_parametrized(conv, "weight"):
        # Retain the original gate for legacy weight_norm and plain Conv1d.
        return _original(model,b)
    norm = conv.parametrizations.weight
    if len(norm)!=1 or type(norm[0]).__name__!="_WeightNorm":
        raise RuntimeError("unexpected positional kernel parametrization")
    with torch.no_grad():
        w=conv.weight.detach().clone()
        bias=None if conv.bias is None else conv.bias.detach().clone()
        x=torch.linspace(-1,1,steps=conv.in_channels*16,device=w.device,dtype=w.dtype).reshape(1,conv.in_channels,16)
        ref=conv(x)
    # A multi-input parametrization removed under no_grad may be registered as a
    # buffer. Enable grad only for registration. No backward call or optimizer.
    with torch.enable_grad():
        parametrize.remove_parametrizations(conv,"weight",leave_parametrized=True)
    with torch.no_grad():
        checks=dict(
            registered_parameter=isinstance(conv.weight,torch.nn.Parameter)
                and dict(conv.named_parameters(recurse=False)).get("weight") is conv.weight
                and "weight" not in dict(conv.named_buffers(recurse=False)),
            exact_effective_weight=(conv.weight.dtype==w.dtype and conv.weight.device==w.device
                                    and torch.equal(conv.weight,w)),
            exact_bias=(conv.bias is None if bias is None else
                        conv.bias is not None and torch.equal(conv.bias,bias)),
            exact_test_output=torch.equal(ref,conv(x)),
            finite=bool(torch.isfinite(ref).all() and torch.isfinite(w).all()),
            no_norm_factors=not parametrize.is_parametrized(conv,"weight"))
        b.emit(NAME,"positional_conv",dict(layer=LAYER,source="weight_norm",shape=list(w.shape),
               retry_sha256=b.sha(__file__),**checks))
        failures=[k for k,v in checks.items() if not v]
        if failures:raise RuntimeError("Wav2Vec2 positional convolution failed: "+", ".join(failures))


def main():
    import nice_plan_b_v12 as b
    import nice_plan_b_shard20_retry_worker_v01 as old
    import nice_et_adapters30r1 as adapters
    if b.JOB.name!=SERIAL or sys.argv[1:3] not in (["prepare",NAME],["compute",NAME]):
        raise RuntimeError("Wav2Vec2 retry outside serial 30R1")
    adapters._ctc_conv = materialize
    # The existing identity check binds this source hash at both preparation and compute.
    old.POLICIES[NAME]+="; exact positional kernel parameter registration sha256="+b.sha(__file__)
    runpy.run_path(str(Path(__file__).with_name("nice_et_worker3031.py")),run_name="__main__")


if __name__=="__main__":
    main()
