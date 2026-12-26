"""CPU-only smoke test with a randomly initialized one-block Wav2Vec2, no downloads."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os


def test_registration():
    import torch
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC
    import nice_et_wav30r1 as retry
    import nice_plan_b_v12 as engine
    torch.set_num_threads(2)
    torch.manual_seed(30)
    model=Wav2Vec2ForCTC(Wav2Vec2Config(num_hidden_layers=1)).eval()
    audio=torch.randn(1,16000)
    conv=model.get_submodule(retry.LAYER)
    with torch.inference_mode():
        before=model(audio).logits.clone()
    with torch.no_grad():
        retry.materialize(model,engine)
    with torch.inference_mode():
        after=model(audio).logits
    assert torch.equal(before,after)
    entries,_,_,unknown=engine.masks(model)
    assert not unknown
    params={name:v for name,v,*_ in entries}
    assert params[retry.LAYER+".weight"] is conv.weight
    assert params[retry.LAYER+".bias"] is conv.bias
    assert isinstance(conv.weight,torch.nn.Parameter)
    print("PASS: equal logits, exact positional kernel, both affine parameters covered")


if __name__=="__main__":
    with TemporaryDirectory() as root:
        job=Path(root)/"synthetic"
        job.mkdir()
        os.environ.update(COTS_JOB_DIR=str(job),COTS_JOB_ARTIFACT_DIR=str(job/"artifacts"),
                          CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        test_registration()
