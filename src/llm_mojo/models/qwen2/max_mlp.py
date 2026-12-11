"""Qwen BF16 graph MLP shared by the decoder study and compiled chat model."""
from pathlib import Path

from max.dtype import DType
from max.graph import ops
from max.nn import MLP


def silu(value):
    fp = value.cast(DType.float32)
    return (fp / (1 + ops.exp(-fp))).cast(DType.bfloat16)


def gated_activation(gate, up):
    return silu(gate) * up


def gated_mlp_stages(normalized, gate, up, down, activation=gated_activation):
    """The feed-forward branch, with BF16 [out, in] projection weights."""
    g, u = normalized @ gate.T, normalized @ up.T
    s = activation(g, u)
    return g, u, s, s @ down.T


class GraphMLP(MLP):
    """Keep the stock projection weight names and substitute our BF16 graph."""

    activation = staticmethod(gated_activation)

    def __call__(self, normalized):
        *_, output = gated_mlp_stages(
            normalized, self.gate_proj.weight.to(normalized.device),
            self.up_proj.weight.to(normalized.device), self.down_proj.weight.to(normalized.device),
            activation=self.activation,
        )
        return output


CUSTOM_OPS = Path(__file__).with_name('max_ops')


class CustomActivationMLP(GraphMLP):
    @staticmethod
    def activation(gate, up):
        return ops.custom('llm_mojo_bf16_swiglu', device=gate.device, values=[gate, up],
                          out_types=[gate.type])[0].tensor
