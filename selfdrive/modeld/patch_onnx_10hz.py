#!/usr/bin/env python3
"""Patch driving_supercombo.onnx temporal queues from 20Hz (50ms) to 10Hz (100ms)
while preserving the 200ms context spacing the model was trained with.

Usage: python3 selfdrive/modeld/patch_onnx_10hz.py <src.onnx> <dst.onnx>
"""
import copy, sys
import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
g = m.graph

def set_dim(v, axis, val):
  d = v.type.tensor_type.shape.dim[axis]
  d.ClearField('dim_param')
  d.dim_value = val

ins = {v.name: v for v in g.input}
outs = {v.name: v for v in g.output}
# image rolling buffer: 5 frames @ 50ms -> 3 frames @ 100ms, stride 4 -> 2
set_dim(ins['state_img_q'], 1, 3)
set_dim(outs['next_state_img_q'], 1, 3)
# hidden_state queue: 128 runs @ 50ms -> 64 runs @ 100ms, stride 4 -> 2
set_dim(ins['state_feat_q'], 0, 64)
set_dim(outs['next_state_feat_q'], 0, 64)
# desire queue: 132 runs @ 50ms -> 66 runs @ 100ms, group 4 -> 2
set_dim(ins['state_desire_q'], 0, 66)
set_dim(outs['next_state_desire_q'], 0, 66)

for i, t in enumerate(g.initializer):
  if t.name == 'val_41':
    a = numpy_helper.to_array(t)
    g.initializer[i].CopyFrom(numpy_helper.from_array(np.array([2], dtype=a.dtype), t.name))
  elif t.name == 'val_71':
    a = numpy_helper.to_array(t)
    g.initializer[i].CopyFrom(numpy_helper.from_array(np.array([-1, 2, 1, 8], dtype=a.dtype), t.name))

# refresh intermediate value_info shapes without dropping weight entries
m_ref = copy.deepcopy(m)
del m_ref.graph.value_info[:]
inf = {v.name: v for v in shape_inference.infer_shapes(m_ref, strict_mode=False).graph.value_info}
for v in g.value_info:
  if v.name in inf:
    v.CopyFrom(inf[v.name])
missing = set(inf) - {v.name for v in g.value_info}
if missing:
  print('warning: inferred names missing from original value_info:', sorted(missing)[:10])

onnx.checker.check_model(m)
onnx.save(m, dst)
print('saved', dst, 'inputs:', {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in g.input})
print('outputs:', {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in g.output})
