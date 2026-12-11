"""Single-device graph construction hook for the pinned MAX Qwen2 architecture."""
from max.graph import Graph
from max.pipelines.architectures.llama3.llama3 import Llama3
from max.pipelines.architectures.qwen2.model import Qwen2Model

from llm_mojo.models.qwen2.max_mlp import CUSTOM_OPS, CustomActivationMLP, GraphMLP


class GraphMLPQwen(Qwen2Model):
    mlp_type = GraphMLP
    extensions = ()

    def _build_single_device_graph_for_compile(self, state_dict, model_config):
        model = Llama3(model_config)
        for block in model.layers:
            block.mlp = self.mlp_type(model_config.dtype, model_config.model_quantization_encoding,
                                      model_config.hidden_size, model_config.intermediate_size,
                                      devices=model_config.devices, activation_function='silu')
        # The pinned Qwen adapter provides the same named weights as the stock builder.
        model.load_state_dict(state_dict, override_quantization_encoding=True, weight_alignment=1, strict=False)
        with Graph(type(self).__name__, input_types=model.input_types(self.kv_params),
                   custom_extensions=list(self.extensions)) as graph:
            tokens, offsets, return_n_logits, *rest = graph.inputs
            cache = self._unflatten_kv_inputs(rest)[0]
            graph.output(*model(tokens.tensor, cache, return_n_logits.tensor, offsets.tensor))
        return graph, model.state_dict()


class MojoActivationQwen(GraphMLPQwen):
    mlp_type = CustomActivationMLP
    extensions = (CUSTOM_OPS,)
