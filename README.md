# Quantization memory demo

FP16 vs INT8 vs INT4 weight storage on 4096 seeded pseudo weights, with per-group scales counted, plus weights-only model size math.

![Demo output](screenshot.png)

## Run

```bash
python3 demo.py
python3 -m unittest -v
```

Python standard library only. No installs.

## Real output

```text
Demo: 4096 pseudo weights, group size 64 (sizes include scales)
format  bytes  B/param  vs fp16        MSE    max err
fp16     8192  2.00000    1.00x  1.706e-11  2.622e-05
int8     4224  1.03125    1.94x  1.304e-08  2.801e-04
int4     2176  0.53125    3.76x  4.307e-06  5.029e-03

Model size, weights only (decimal GB, ideal bytes/param, no scales)
params    fp16   int8   int4
1B         2.0    1.0    0.5
3B         6.0    3.0    1.5
7B        14.0    7.0    3.5

Note: int4 with per-group fp16 scales is 0.53125 bytes/param here, not 0.5 (7B: 3.72 GB).
A 4 GB card also needs room for the KV cache, activations and runtime overhead,
so weights must be well under 4 GB. 7B at int4 is very tight and may not fit.
```

## Sources

- https://arxiv.org/abs/2210.17323 (GPTQ), https://arxiv.org/abs/2306.00978 (AWQ), https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize (llama.cpp quantize)

## Limits

Pseudo weights, not a real model, so MSE says nothing about output quality. Symmetric quantization only, no zero-points, no activation or KV cache quantization. Real formats differ in group size and metadata.
