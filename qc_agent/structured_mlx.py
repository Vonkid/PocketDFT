"""Frozen MLX adapter inference for Qwen3.5."""
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx.utils import tree_flatten

def base(path):
    model,tok=load(str(path))
    assert len(model.layers)==32
    nn.quantize(model,bits=4,group_size=64)
    mx.eval(model.parameters())
    model.freeze()
    return model,tok

def adapt(m):
    layers=m.layers
    keys=sorted({k for l in layers for k,v in l.named_modules() if isinstance(v,(nn.Linear,nn.QuantizedLinear))})
    config=dict(rank=16,scale=2.,dropout=0.,keys=keys)
    linear_to_lora_layers(m,len(layers),config)
    flat=tree_flatten(m.trainable_parameters())
    assert all(k.endswith(('lora_a','lora_b')) for k,v in flat)
    assert all(not any(isinstance(v,(nn.Linear,nn.QuantizedLinear)) and not k.endswith('.linear') for k,v in l.named_modules()) for l in layers)
    return config

def load_structured(model_dir,adapter):
    """Recreate the training quantization before applying any adapter."""
    from pathlib import Path
    import json
    adapter=Path(adapter)
    metadata=json.loads((adapter/'adapter_config.json').read_text())
    if metadata['quantization']!={'bits':4,'group_size':64} or metadata['num_layers']!=32:
        raise ValueError('Unexpected base quantization or layer count')
    model,tok=base(model_dir)
    if adapt(model)!=metadata['lora_parameters']:
        raise ValueError('LoRA layer mismatch')
    weights=mx.load(str(adapter/'adapters.safetensors'))
    expected={k:v.shape for k,v in tree_flatten(model.trainable_parameters())}
    if {k:v.shape for k,v in weights.items()}!=expected:
        raise ValueError('Adapter tensor mismatch')
    model.load_weights(list(weights.items()),strict=False)
    model.eval()
    mx.eval(model.parameters())
    return model,tok
