from typing import Any
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType

class ProtoSoftmaxLayer(nn.Module):
    def __init__(self, config: Any,  num_classes: int):
        super(ProtoSoftmaxLayer, self).__init__()
        self.prototypes = None
        self.config = config
        self.num_classes = num_classes
        self.hidden_size = 4096
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_size, 1024, bias=True, dtype=torch.bfloat16),
            nn.GELU(),
            nn.Linear(1024, self.num_classes, bias=True, dtype=torch.bfloat16)
        )

    @staticmethod
    def __calculate_distance__(representation: torch.Tensor, prototypes: torch.Tensor,
                               alpha: float = 0.5) -> torch.Tensor:
        dot_product = torch.matmul(representation, prototypes.T)
        norm_rep = torch.norm(representation, p=2, dim=-1, keepdim=True)
        norm_proto = torch.norm(prototypes, p=2, dim=-1)
        cosine_sim = dot_product / (norm_rep * norm_proto + 1e-8)
        return (1 - alpha) * dot_product + alpha * cosine_sim

    def memory_forward(self, representation: torch.Tensor) -> torch.Tensor:
        distance_memory = self.__calculate_distance__(representation, self.prototypes)
        return distance_memory

    def set_memorized_prototypes(self, prototypes: torch.Tensor) -> None:
        self.prototypes = prototypes.detach().to(self.config.device)



    def get_feature(self, sentences: torch.Tensor) -> torch.Tensor:
        representation = self.sentence_encoder(sentences)
        return representation.cpu().data.numpy()

    def get_mem_feature(self, representation: torch.Tensor) -> torch.Tensor:
        distance = self.memory_forward(representation)
        return distance

    @staticmethod
    def _init_weights(module: nn.Module):
        nn.init.xavier_normal_(module.weight)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)



    def forward(self, representation: torch.Tensor) -> tuple[Any, Any]:
        logits = self.classifier(representation)
        return logits, representation

class Encoder(nn.Module):
    def __init__(self, config: Any, tokenizer: Any):
        super(Encoder, self).__init__()
        self.encoder_config = AutoConfig.from_pretrained(config.model_path, mean_resizing=False)
        self.tokenizer = tokenizer
        self.peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["k_proj", "q_proj", "v_proj", "o_proj"]
        )
        self.base_encoder = AutoModelForCausalLM.from_pretrained(
            config.model_path,
            config=self.encoder_config,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        self.encoder = get_peft_model(self.base_encoder, self.peft_config)
        self.encoder.print_trainable_parameters()
        self._setup_encoding_pattern(config)


    def _setup_encoding_pattern(self, config: Any) -> None:
        self.pattern = config.encoding_mode
        self.output_size = config.encoder_output_size
        if self.pattern == 'entity_marker':
            self.encoder.resize_token_embeddings(config.vocab_size + 5)
            self.linear_transform = nn.Sequential(
                nn.Linear(self.output_size*2, self.output_size, bias=True).to(dtype=self.encoder.dtype),
                nn.GELU(),
                nn.LayerNorm([self.output_size]).to(dtype=self.encoder.dtype)
            )
            self.gate_e12 = nn.Sequential(
                nn.Linear(self.output_size*2, self.output_size, bias=True).to(dtype=self.encoder.dtype),
                nn.Sigmoid()
            )
            self.gate_e22 = nn.Sequential(
                nn.Linear(self.output_size * 2, self.output_size, bias=True).to(dtype=self.encoder.dtype),
                nn.Sigmoid()
            )
        else:
            raise ValueError(f"Invalid pattern: {config.encoding_mode}")
        self._init_weights()
        self.drop = nn.Dropout(config.dropout_rate)

    def _init_weights(self) -> None:
        for module in self.linear_transform.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.constant_(module.bias, 0)
        for module in self.gate_e12.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.constant_(module.bias, 0)
        for module in self.gate_e22.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.constant_(module.bias, 0)


    def _entity_marker_forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

        attention_mask = (input_ids != 128009).float()
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=True
        )
        sequence_output = outputs.hidden_states[-1]
        rel_pos = (input_ids == 128260).int().argmax(dim=1)
        e12 = (input_ids == 128257).int().argmax(dim=1)
        e22 = (input_ids == 128259).int().argmax(dim=1)
        batch_indices = torch.arange(input_ids.size(0), device=input_ids.device)
        rel_e12 = sequence_output[batch_indices, e12]
        rel_e22 = sequence_output[batch_indices, e22]
        rel = sequence_output[batch_indices, rel_pos]
        gate_e12 = self.gate_e12(torch.cat((rel_e12, rel), dim=1))
        rel_vectors_1 = gate_e12*rel_e12 + (1-gate_e12)*rel
        gate_e22 = self.gate_e22(torch.cat([rel_e22, rel], dim=1))
        rel_vectors_2 = gate_e22*rel_e22 + (1-gate_e22)*rel
        rel_vectors = torch.cat([rel_vectors_1, rel_vectors_2], dim=1)
        hidden = self.linear_transform(self.drop(rel_vectors))
        return hidden

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output = self._entity_marker_forward(input_ids)
        return output