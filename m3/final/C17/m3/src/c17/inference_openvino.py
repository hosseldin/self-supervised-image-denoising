"""Optional FP32 Intel GPU forward pass for DND's fixed 512-pixel crops.

This is an inference backend for the same frozen checkpoint, not a new model.
Mask construction and phase assembly stay in inference_cpu.py. No quantization
or half-precision weight conversion is used.
"""
import numpy as np
import torch


class IntelGPUForward:
    def __init__(self, model):
        import openvino as ov
        self.core = ov.Core()
        if 'GPU' not in self.core.available_devices:
            raise RuntimeError('No OpenVINO Intel GPU is available; use --backend torch_cpu.')
        converted = ov.convert_model(model, example_input=torch.zeros(1, 3, 64, 64),
                                     input=[1, 3, 512, 512])
        self.compiled = self.core.compile_model(converted, 'GPU', {
            'INFERENCE_PRECISION_HINT': 'f32',
            'PERFORMANCE_HINT': 'LATENCY',
            'NUM_STREAMS': '1',
        })
        precision = self.compiled.get_property('INFERENCE_PRECISION_HINT')
        if precision != ov.Type.f32:
            raise RuntimeError(f'Expected float32 inference, got {precision}')
        self.metadata = {
            'openvino': ov.__version__,
            'device': self.core.get_property('GPU', 'FULL_DEVICE_NAME'),
            'precision': str(precision),
            'input_shape': [1, 3, 512, 512],
            'weight_quantization': False,
        }

    def __call__(self, image):
        if list(image.shape) != [1, 3, 512, 512]:
            raise ValueError('This backend is restricted to one 512x512 RGB DND crop.')
        array = np.ascontiguousarray(image.detach().cpu().numpy())
        # Copy the result because OpenVINO can reuse its internal output buffer.
        return torch.from_numpy(self.compiled(array)[0].copy())
