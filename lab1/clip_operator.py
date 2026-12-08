import numpy as np

from monai.deploy.core import Fragment, Operator, OperatorSpec


class ClipOperator(Operator):
    """Intensity clipping: clip to [low, high], then rescale to 0~1."""

    def __init__(self, fragment: Fragment, *args, low=0.02, high=0.3, **kwargs):
        self.low, self.high = low, high
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("in1")
        spec.output("out1")

    def compute(self, op_input, op_output, context):
        x = op_input.receive("in1")
        y = (np.clip(x, self.low, self.high) - self.low) / (self.high - self.low)
        print(f"ClipOperator: in max={x.max():.3f}, out max={y.max():.3f}")
        op_output.emit(y, "out1")
