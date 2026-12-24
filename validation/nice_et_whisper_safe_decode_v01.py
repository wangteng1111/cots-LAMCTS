"""Bounded recovery for Whisper short-form calls. No padding, scoring or token changes."""
class StalledSegment(Exception):
    pass

def decode_window(model, features, options, events, context):
    # These cohorts consist of individual utterances fitting one encoder window.
    x=features["input_features"]
    enc=model.model.encoder
    window=model.config.max_source_positions*enc.conv1.stride[0]*enc.conv2.stride[0]
    if not 0<x.shape[-1]<=window or options.get("return_timestamps") or options.get("force_unique_generate_call"):
        raise ValueError("single-window transcription required")
    prev=model._retrieve_segment
    local="_retrieve_segment" in vars(model)
    calls={}
    def checked(**kw):
        segments,offset=prev(**kw)
        item=int(kw["prev_idx"])
        calls[item]=calls.get(item,0)+1
        if int(offset)<=0 or calls[item]>256:
            events.append({**context,"item_in_call":item,"batch_size":int(x.shape[0]),
                           "reason":"zero_or_negative_seek" if int(offset)<=0 else "segment_budget",
                           "offset_frames":int(offset),"segment_calls":calls[item]})
            raise StalledSegment()
        return segments,offset
    model._retrieve_segment=checked
    try:
        try:
            return model.generate(**features,**options)
        except StalledSegment:
            pass
    finally:
        if local:model._retrieve_segment=prev
        else:del model._retrieve_segment
    # Drop all partial transcripts and leave the exception handler before retry:
    # the traceback can otherwise retain the attention buffers for every segment.
    # Use the native single-call option with the exact same full input and settings.
    return model.generate(**features,**options,force_unique_generate_call=True)
