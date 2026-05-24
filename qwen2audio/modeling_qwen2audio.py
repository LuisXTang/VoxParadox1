# coding=utf-8
# Copyright 2024 the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""PyTorch Qwen2Audio model."""

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Union

import torch
from torch import nn

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache
from transformers.generation import GenerationMixin
try:
    from transformers.modeling_layers import GradientCheckpointingLayer
except ImportError:
    # transformers < 4.47 compatibility
    from torch import nn as _nn
    class GradientCheckpointingLayer(_nn.Module):
        pass
from transformers.modeling_outputs import BaseModelOutput, ModelOutput
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import logging

try:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
except ImportError:
    # transformers < 4.47 — only eager attention is supported via this path
    ALL_ATTENTION_FUNCTIONS: dict = {}

try:
    from transformers.utils import auto_docstring
except ImportError:
    # transformers < 4.47 — replace with a no-op decorator
    def auto_docstring(*args, **kwargs):
        def decorator(fn):
            return fn
        # handles both @auto_docstring and @auto_docstring(custom_intro=...)
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator
import re

from transformers.models.auto import AutoModel, AutoModelForCausalLM, AutoTokenizer
from .configuration_qwen2audio import Qwen2AudioConfig, Qwen2AudioEncoderConfig


logger = logging.get_logger(__name__)


def _strip_mcq_options(text: str) -> str:
    """Return the prompt stem by cutting at the first MCQ option marker.

    Every MCQ dataset in this pipeline writes the first option as ``(A)``, so
    splitting at that marker cleanly separates stem from options. Open-ended
    prompts (no ``(A)``) pass through unchanged. Used by the PCLM gate so the
    mixer conditions on the question only — the shuffled option order is a
    per-sample label-position signal that shouldn't drive gating.
    """
    head, sep, _ = text.partition("(A)")
    return head.rstrip() if sep else text


# Boilerplate that AudioSkillsCustom-AQA appends to MCQ items (33,720 hits in
# training, 0 in eval). Carries no task-specific signal — the question stem
# already names the audio aspect to attend to. Strip so all MCQ items in this
# dataset collapse to their stem and the gate doesn't burn capacity on this
# constant phrase.
_BOILERPLATE_PATTERNS = (
    (re.compile(r"\s*Choose\s+the\s+correct\s+option\s+from\s+the\s+following\s+options\s*[:.]?\s*", re.IGNORECASE), " "),
)

# Per-sample identifiers that vary across samples but don't tell the gate
# anything useful about the task type. Most importantly, ``speaker clip <N>``
# appears in speaker_identity_recognition (N=1..5 in train+eval) — without
# masking the gate would see 5 distinct stems for what is one task. We
# replace the digit with a literal "X" placeholder so the gate input is
# task-shaped but doesn't depend on the per-sample identifier. Defensive
# coverage of bare ``clip <N>`` / ``sample <N>`` in case future datasets add
# them; no current task uses those forms.
_SAMPLE_ID_PATTERNS = (
    (re.compile(r"\bspeaker\s+clip\s+(?:number\s+)?\d+\b", re.IGNORECASE), "speaker clip X"),
    (re.compile(r"\bclip\s+(?:number\s+)?\d+\b", re.IGNORECASE), "clip X"),
    (re.compile(r"\bsample\s+(?:number\s+)?\d+\b", re.IGNORECASE), "sample X"),
)


def _normalize_gate_text(text: str) -> str:
    """Apply boilerplate strip + sample-id mask + MCQ option strip to gate text.

    Order matters: boilerplate comes before the ``(A)`` cut so a long
    ``"Choose the correct option..."`` suffix doesn't survive in the head.
    Sample-id masks run last on what's left of the stem.
    """
    for pat, repl in _BOILERPLATE_PATTERNS:
        text = pat.sub(repl, text)
    text = _strip_mcq_options(text)
    for pat, repl in _SAMPLE_ID_PATTERNS:
        text = pat.sub(repl, text)
    return text.strip()


class Qwen2AudioPCLM(nn.Module):
    """
    Prompt-Conditioned Layer Mixer for Qwen2Audio.

    Encodes the prompt text (tokens before the first audio token) with a frozen BERT-small
    encoder, then passes the [CLS] embedding through a small MLP to produce softmax gates
    over n_streams encoder representations.

    The BERT encoder is always frozen; only the gate_mlp is trained.

    Args:
        text_model_name: HF model ID for the BERT prompt encoder (default: prajjwal1/bert-small)
        n_streams: number of encoder streams to mix (len(expose_layers) [+ 1 if not exclude_final])
        hidden_dim: hidden size of the gating MLP
    """

    def __init__(self, text_model_name: str, n_streams: int, hidden_dim: int = 512):
        super().__init__()
        self.n_streams = n_streams

        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        self.bert_tokenizer = AutoTokenizer.from_pretrained(text_model_name)

        # Freeze BERT — only gate_mlp is trainable
        self.text_encoder.eval()
        for p in self.text_encoder.parameters():
            p.requires_grad = False

        d_text = self.text_encoder.config.hidden_size
        self.gate_mlp = nn.Sequential(
            nn.Linear(d_text, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, n_streams),
        )

    def get_gates(
        self,
        input_ids: torch.Tensor,   # [B, T]
        audio_token_id: int,
        llm_tokenizer,             # tokenizer used to decode input_ids back to text
    ) -> torch.Tensor:
        """
        Returns softmax gates of shape [B, n_streams].

        For each sample, extracts the user-turn text (between the audio token and
        the closing ``<|im_end|>``), decodes it with llm_tokenizer, re-encodes
        with BERT, and feeds [CLS] into gate_mlp.

        IMPORTANT: at training time, ``input_ids`` is the full ``prompt + answer``
        sequence (see ``train/data.py::_format_conversation``), so we must stop
        at the user turn's ``<|im_end|>`` — otherwise the gate would condition on
        the ground-truth response during training but only on the question at
        inference, creating a train/infer mismatch and a data leak.
        """
        B = input_ids.shape[0]
        device = input_ids.device

        # Cache the <|im_end|> id from the LLM tokenizer on first use.
        if not hasattr(self, "_cached_im_end_id"):
            try:
                im_end_id = llm_tokenizer.convert_tokens_to_ids("<|im_end|>")
                if im_end_id is None or im_end_id == llm_tokenizer.unk_token_id:
                    im_end_id = None
            except Exception:
                im_end_id = None
            self._cached_im_end_id = im_end_id

        im_end_id = self._cached_im_end_id
        pad_id = getattr(llm_tokenizer, "pad_token_id", None)

        prompt_texts: List[str] = []
        for b in range(B):
            ids_b = input_ids[b]
            audio_pos = (ids_b == audio_token_id).nonzero(as_tuple=False)

            # Take tokens AFTER the last audio token — that's where the
            # question starts. Audio is prepended before the question in the
            # chat template, so tokens before the audio are just the
            # (identical-across-samples) system prompt.
            if audio_pos.numel() > 0:
                last_audio = int(audio_pos[-1].item())
                seg_ids = ids_b[last_audio + 1:]
            else:
                seg_ids = ids_b

            # Cut at the first <|im_end|> after the audio to exclude any
            # assistant response present during training / DPO.
            if im_end_id is not None:
                im_end_pos = (seg_ids == im_end_id).nonzero(as_tuple=False)
                if im_end_pos.numel() > 0:
                    seg_ids = seg_ids[:int(im_end_pos[0].item())]

            if pad_id is not None:
                seg_ids = seg_ids[seg_ids != pad_id]

            if seg_ids.numel() == 0:
                prompt_texts.append("")
            else:
                decoded = llm_tokenizer.decode(seg_ids, skip_special_tokens=True)
                # Strip MCQ options + AudioSkills boilerplate, and mask
                # per-sample identifiers (e.g. ``speaker clip 5``), so the
                # gate conditions on the task-shaped question stem and not
                # on shuffled options or sample-specific tokens.
                prompt_texts.append(_normalize_gate_text(decoded))

        bert_inputs = self.bert_tokenizer(
            prompt_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        )
        bert_inputs = {k: v.to(device) for k, v in bert_inputs.items()}

        # Run BERT in eval mode — it is a frozen feature extractor and should not
        # have dropout active regardless of whether the parent model is in train mode.
        was_training = self.text_encoder.training
        self.text_encoder.eval()
        with torch.no_grad():
            bert_out = self.text_encoder(**bert_inputs)
        if was_training:
            self.text_encoder.train()

        cls = bert_out.last_hidden_state[:, 0, :]   # [B, D_bert]
        logits = self.gate_mlp(cls)                  # [B, n_streams]
        return torch.softmax(logits, dim=-1)


@dataclass
@auto_docstring(
    custom_intro="""
    Base class for Qwen2Audio causal language model (or autoregressive) outputs.
    """
)
class Qwen2AudioCausalLMOutputWithPast(ModelOutput):
    r"""
    loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `labels` is provided):
        Language modeling loss (for next-token prediction).
    logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, config.vocab_size)`):
        Prediction scores of the language modeling head (scores for each vocabulary token before SoftMax).
    past_key_values (`Cache`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
        Pre-computed hidden-states that can be used to speed up auto-regressive (sequential) decoding. There are
        two sets of pre-computed hidden-states: key and values states in the self-attention blocks.
        The `past_key_values` are returned when `use_cache=True` is passed or when `config.use_cache=True`.
        It is a [`~cache_utils.Cache`] instance.

        If `past_key_values` are used, the user can optionally input only the last `input_ids` (those
        that don't have their past key value states given to this model) of shape `(batch_size, 1)` instead of
        all `input_ids` of shape `(batch_size, sequence_length)`.
    attention_mask (`torch.FloatTensor`, *optional*):
        Attentions mask, used to update attention mask and position_ids.
    """

    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    past_key_values: Optional[Cache] = None
    hidden_states: Optional[tuple[torch.FloatTensor]] = None
    attentions: Optional[tuple[torch.FloatTensor]] = None
    attention_mask: Optional[torch.FloatTensor] = None


# Copied from transformers.models.whisper.modeling_whisper.eager_attention_forward
def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: Optional[float] = None,
    dropout: float = 0.0,
    head_mask: Optional[torch.Tensor] = None,
    **kwargs,
):
    if scaling is None:
        scaling = query.size(-1) ** -0.5

    attn_weights = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None and attention_mask.ndim == 4:
        attn_weights = attn_weights + attention_mask[:, :, :, : key.shape[-2]]

    attn_weights = nn.functional.softmax(attn_weights, dim=-1)

    if head_mask is not None:
        attn_weights = attn_weights * head_mask.view(1, -1, 1, 1)

    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


class Qwen2AudioAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    # Copied from transformers.models.whisper.modeling_whisper.WhisperAttention.__init__ with Whisper->Qwen2Audio
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        is_decoder: bool = False,
        bias: bool = True,
        is_causal: bool = False,
        layer_idx: Optional[int] = None,
        config: Optional[Qwen2AudioConfig] = None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.head_dim = embed_dim // num_heads
        self.config = config

        if (self.head_dim * num_heads) != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim}"
                f" and `num_heads`: {num_heads})."
            )
        self.scaling = self.head_dim**-0.5
        self.is_decoder = is_decoder
        self.is_causal = is_causal

        if layer_idx is None and is_decoder:
            logger.warning_once(
                f"Instantiating a decoder {self.__class__.__name__} without passing `layer_idx` is not recommended and "
                "will to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )
        self.layer_idx = layer_idx

        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        layer_head_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[tuple[torch.Tensor]]]:
        """Input shape: Batch x Time x Channel"""

        bsz, tgt_len, _ = hidden_states.size()

        # Scaling is susceptible to floating point arithmetics' inprecisions
        # which can lead to different results (this is dependent from model
        # to model, e.g. whisper is one such case). We therefore keep the
        # original order of scaling to follow the original implementation
        # and enforce no scaling (1.0) in the attention call below.
        query_states = self._shape(self.q_proj(hidden_states) * self.scaling, tgt_len, bsz)
        key_states = self._shape(self.k_proj(hidden_states), -1, bsz)
        value_states = self._shape(self.v_proj(hidden_states), -1, bsz)

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.dropout,
            scaling=1.0,
            output_attentions=output_attentions,
            head_mask=layer_head_mask,
            **kwargs,
        )

        attn_output = attn_output.reshape(bsz, tgt_len, -1).contiguous()
        attn_output = self.out_proj(attn_output)

        return attn_output, attn_weights


# Copied from transformers.models.whisper.modeling_whisper.WhisperEncoderLayer with Whisper->Qwen2Audio, WHISPER->QWEN2AUDIO
class Qwen2AudioEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen2AudioConfig):
        super().__init__()
        self.embed_dim = config.d_model

        self.self_attn = Qwen2AudioAttention(
            embed_dim=self.embed_dim,
            num_heads=config.encoder_attention_heads,
            dropout=config.attention_dropout,
            config=config,
        )
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.dropout = config.dropout
        self.activation_fn = ACT2FN[config.activation_function]
        self.activation_dropout = config.activation_dropout
        self.fc1 = nn.Linear(self.embed_dim, config.encoder_ffn_dim)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, self.embed_dim)
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        layer_head_mask: torch.Tensor,
        output_attentions: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`): attention mask of size
                `(batch, 1, tgt_len, src_len)` where padding elements are indicated by very large negative values.
            layer_head_mask (`torch.FloatTensor`): mask for attention heads in a given layer of size
                `(encoder_attention_heads,)`.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
        """
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states, attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            layer_head_mask=layer_head_mask,
            output_attentions=output_attentions,
        )
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.activation_fn(self.fc1(hidden_states))
        hidden_states = nn.functional.dropout(hidden_states, p=self.activation_dropout, training=self.training)
        hidden_states = self.fc2(hidden_states)
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = residual + hidden_states

        if hidden_states.dtype == torch.float16:
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(hidden_states, min=-clamp_value, max=clamp_value)

        return hidden_states, attn_weights


@auto_docstring
class Qwen2AudioPreTrainedModel(PreTrainedModel):
    config_class = Qwen2AudioConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen2AudioAttention"]
    _skip_keys_device_placement = "past_key_values"
    _supports_flash_attn = True
    _supports_sdpa = True

    def _init_weights(self, module):
        # important: this ported version of Qwen2Audio isn't meant for training from scratch - only
        # inference and fine-tuning - so the proper init weights code has been removed
        std = (
            self.config.initializer_range
            if hasattr(self.config, "initializer_range")
            else self.config.audio_config.initializer_range
        )

        if isinstance(module, (nn.Linear, nn.Conv1d)):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.weight.data.fill_(1.0)
            module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


@auto_docstring(
    custom_intro="""
    The audio model from Qwen2Audio without any head or projection on top.
    """
)
# Copied from transformers.models.whisper.modeling_whisper.WhisperEncoder with Whisper->Qwen2Audio
class Qwen2AudioEncoder(Qwen2AudioPreTrainedModel):
    """
    Transformer encoder consisting of *config.encoder_layers* self attention layers. Each layer is a
    [`Qwen2AudioEncoderLayer`].

    Args:
        config: Qwen2AudioEncoderConfig
    """

    # Ignore copy
    config: Qwen2AudioEncoderConfig
    main_input_name = "input_features"
    _no_split_modules = ["Qwen2AudioEncoderLayer"]

    def __init__(self, config: Qwen2AudioEncoderConfig):
        super().__init__(config)
        self.dropout = config.dropout
        self.layerdrop = config.encoder_layerdrop

        embed_dim = config.d_model
        self.num_mel_bins = config.num_mel_bins
        self.padding_idx = config.pad_token_id
        self.max_source_positions = config.max_source_positions
        self.embed_scale = math.sqrt(embed_dim) if config.scale_embedding else 1.0

        self.conv1 = nn.Conv1d(self.num_mel_bins, embed_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, stride=2, padding=1)

        self.embed_positions = nn.Embedding(self.max_source_positions, embed_dim)
        self.embed_positions.requires_grad_(False)

        self.layers = nn.ModuleList([Qwen2AudioEncoderLayer(config) for _ in range(config.encoder_layers)])
        self.layer_norm = nn.LayerNorm(config.d_model)
        # Ignore copy
        self.avg_pooler = nn.AvgPool1d(2, stride=2)

        self.gradient_checkpointing = False
        # Initialize weights and apply final processing
        self.post_init()

    def _freeze_parameters(self):
        for param in self.parameters():
            param.requires_grad = False
        self._requires_grad = False

    def get_input_embeddings(self) -> nn.Module:
        return self.conv1

    def set_input_embeddings(self, value: nn.Module):
        self.conv1 = value

    def forward(
        self,
        input_features,
        attention_mask=None,
        head_mask=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        r"""
        Args:
            attention_mask (`torch.Tensor`)`, *optional*):
                Qwen2Audio does not support masking of the `input_features`, this argument is preserved for compatibility,
                but it is not used. By default the silence in the input log mel spectrogram are ignored.
            head_mask (`torch.Tensor` of shape `(encoder_layers, encoder_attention_heads)`, *optional*):
                Mask to nullify selected heads of the attention modules. Mask values selected in `[0, 1]`:

                - 1 indicates the head is **not masked**,
                - 0 indicates the head is **masked**.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            output_hidden_states (`bool`, *optional*):
                Whether or not to return the hidden states of all layers. See `hidden_states` under returned tensors
                for more detail.
            return_dict (`bool`, *optional*):
                Whether or not to return a [`~utils.ModelOutput`] instead of a plain tuple.
        """

        expected_seq_length = self.config.max_source_positions * self.conv1.stride[0] * self.conv2.stride[0]
        if input_features.shape[-1] != expected_seq_length:
            raise ValueError(
                f"Qwen2Audio expects the mel input features to be of length {expected_seq_length}, but found {input_features.shape[-1]}. Make sure to pad the input mel features to {expected_seq_length}."
            )

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # Ignore copy
        input_features = input_features.to(dtype=self.conv1.weight.dtype, device=self.conv1.weight.device)

        inputs_embeds = nn.functional.gelu(self.conv1(input_features))
        inputs_embeds = nn.functional.gelu(self.conv2(inputs_embeds))

        inputs_embeds = inputs_embeds.permute(0, 2, 1)
        embed_pos = self.embed_positions.weight

        hidden_states = inputs_embeds + embed_pos
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)

        encoder_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None

        # check if head_mask has a correct number of layers specified if desired
        if head_mask is not None:
            assert head_mask.size()[0] == (len(self.layers)), (
                f"The head_mask should be specified for {len(self.layers)} layers, but it is for {head_mask.size()[0]}."
            )

        for idx, encoder_layer in enumerate(self.layers):
            if output_hidden_states:
                encoder_states = encoder_states + (hidden_states,)
            # add LayerDrop (see https://huggingface.co/papers/1909.11556 for description)
            to_drop = False
            if self.training:
                dropout_probability = torch.rand([])
                if dropout_probability < self.layerdrop:  # skip the layer
                    to_drop = True

            # Ignore copy
            if to_drop:
                layer_outputs = (None, None)
            else:
                layer_outputs = encoder_layer(
                    hidden_states,
                    attention_mask,
                    layer_head_mask=(head_mask[idx] if head_mask is not None else None),
                    output_attentions=output_attentions,
                )

                hidden_states = layer_outputs[0]

            if output_attentions:
                all_attentions = all_attentions + (layer_outputs[1],)

        # Ignore copy
        hidden_states = hidden_states.permute(0, 2, 1)
        hidden_states = self.avg_pooler(hidden_states)
        hidden_states = hidden_states.permute(0, 2, 1)

        hidden_states = self.layer_norm(hidden_states)
        if output_hidden_states:
            encoder_states = encoder_states + (hidden_states,)

        if not return_dict:
            return tuple(v for v in [hidden_states, encoder_states, all_attentions] if v is not None)
        return BaseModelOutput(
            last_hidden_state=hidden_states, hidden_states=encoder_states, attentions=all_attentions
        )

    # Ignore copy
    def _get_feat_extract_output_lengths(self, input_lengths: torch.LongTensor):
        """
        Computes the output length of the convolutional layers and the output length of the audio encoder
        """
        input_lengths = (input_lengths - 1) // 2 + 1
        output_lengths = (input_lengths - 2) // 2 + 1
        return input_lengths, output_lengths


class Qwen2AudioMultiModalProjector(nn.Module):
    def __init__(self, config: Qwen2AudioConfig):
        super().__init__()
        self.linear = nn.Linear(config.audio_config.d_model, config.text_config.hidden_size, bias=True)

    def forward(self, audio_features):
        hidden_states = self.linear(audio_features)
        return hidden_states


@auto_docstring(
    custom_intro="""
    The QWEN2AUDIO model which consists of a audio backbone and a language model.
    """
)
class Qwen2AudioForConditionalGeneration(Qwen2AudioPreTrainedModel, GenerationMixin):
    def __init__(self, config: Qwen2AudioConfig):
        super().__init__(config)
        self.audio_tower = AutoModel.from_config(config.audio_config)  # Usually a `Qwen2AudioEncoder` instance

        self.multi_modal_projector = Qwen2AudioMultiModalProjector(config)
        self.vocab_size = config.text_config.vocab_size
        self.language_model = AutoModelForCausalLM.from_config(config.text_config)
        # Do NOT propagate _tied_weights_keys from the LLM: Qwen2Audio stores separate
        # lm_head and embed_tokens weights in the checkpoint.  Tying them causes
        # from_pretrained to discard the lm_head weights and use embed_tokens instead,
        # producing completely wrong output logits.
        self._tied_weights_keys = []

        self.pad_token_id = self.config.pad_token_id if self.config.pad_token_id is not None else -1
        self._padding_side = "left"  # set it to left by default, user can use setter to change padding_sides

        # PCLM: initialized lazily via _init_pclm() or on first call if config has it.
        # sound_mid_mm_projectors: nn.ModuleDict keyed by str(layer_idx), cloned from
        # multi_modal_projector at init so each stream starts from the same weights.
        self.pclm: Optional[Qwen2AudioPCLM] = None
        self.sound_mid_mm_projectors: Optional[nn.ModuleDict] = None
        self._llm_tokenizer = None
        self._init_pclm()

        self.post_init()

    def _init_pclm(self):
        """Initialize PCLM from config if use_pclm=True and expose_layers is non-empty.

        Per-layer projectors are cloned from ``multi_modal_projector`` so every
        stream starts from the same (pretrained) weights that the final stream
        uses. Mixing happens after projection, in H_llm space (matches AF3).

        DeepSpeed notes:
          - Under ZeRO-3 inside ``deepspeed.zero.Init`` (HF ``from_pretrained``
            runs ``__init__`` in that context), params of
            ``self.multi_modal_projector`` are ``[0]``-shaped placeholders, so a
            plain ``copy.deepcopy`` would produce empty weights. We materialise
            via ``GatheredParameters`` + explicit ``load_state_dict`` so mids
            start from the *actual* pretrained values of the final projector.
          - Under ZeRO-2 / no DeepSpeed, plain ``copy.deepcopy`` works.
        """
        expose_layers = [int(x) for x in (getattr(self.config, "expose_layers", []) or [])]
        use_pclm = bool(getattr(self.config, "use_pclm", False))
        if not use_pclm or len(expose_layers) == 0:
            return

        pclm_exclude_final = bool(getattr(self.config, "pclm_exclude_final", False))
        n_streams = len(expose_layers) + (0 if pclm_exclude_final else 1)
        text_model = getattr(self.config, "pclm_text_model", "prajjwal1/bert-small")

        try:
            from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
        except ImportError:
            try:
                from transformers.deepspeed import is_deepspeed_zero3_enabled
            except ImportError:
                is_deepspeed_zero3_enabled = lambda: False

        import copy
        if is_deepspeed_zero3_enabled():
            import deepspeed
            # Gather the sharded main projector to read real values, snapshot a
            # CPU state_dict, then build fresh projectors and load the snapshot
            # into each. New projectors built inside this __init__ are also
            # partitioned by zero.Init, so we must GatheredParameters the
            # destination before load_state_dict — otherwise the per-rank view
            # is a [0]-shape placeholder and load fails with size mismatch.
            main_params = list(self.multi_modal_projector.parameters())
            with deepspeed.zero.GatheredParameters(main_params, modifier_rank=None):
                source_state = {
                    k: v.detach().cpu().clone()
                    for k, v in self.multi_modal_projector.state_dict().items()
                }

            projectors = {}
            for layer_idx in expose_layers:
                p = Qwen2AudioMultiModalProjector(self.config)
                with deepspeed.zero.GatheredParameters(list(p.parameters()), modifier_rank=0):
                    p.load_state_dict(source_state)
                projectors[str(layer_idx)] = p
            self.sound_mid_mm_projectors = nn.ModuleDict(projectors)
        else:
            self.sound_mid_mm_projectors = nn.ModuleDict({
                str(layer_idx): copy.deepcopy(self.multi_modal_projector)
                for layer_idx in expose_layers
            })

        print(f"[PCLM] Initializing: expose_layers={expose_layers}, n_streams={n_streams}, text_model={text_model}")
        self.pclm = Qwen2AudioPCLM(
            text_model_name=text_model,
            n_streams=n_streams,
        )

    def tie_weights(self):
        # Delegate to the LLM so that the outer model's tie_word_embeddings=True
        # doesn't incorrectly tie lm_head to embed_tokens.  The LLM's text_config
        # has tie_word_embeddings=False, so this is effectively a no-op — preserving
        # the separate lm_head weights from the checkpoint.
        return self.language_model.tie_weights()

    def validate_pclm_weights(self):
        """Check that PCLM weights loaded from a checkpoint are non-empty.

        A checkpoint saved under DeepSpeed ZeRO-3 without ``GatheredParameters``
        around the save can produce a state_dict where PCLM tensors are
        ``[0]``-shaped placeholders (one shard's view of the parameter, not
        the merged tensor). HF ``from_pretrained`` will load such a checkpoint
        without complaint, leaving the gate MLP / mid projectors essentially
        random — silent correctness bug. This method walks the PCLM submodules
        and raises if any parameter has ``numel() == 0``.

        Only meaningful at load time, before any DeepSpeed wrapping (during
        inference loads via ``load.py``). Do **not** call this inside the
        DeepSpeed engine — under live ZeRO-3 the per-rank view of a sharded
        param can legitimately have ``numel() == 0``.
        """
        bad: list[str] = []
        if self.pclm is not None:
            for n, p in self.pclm.named_parameters(prefix="pclm"):
                # The frozen BERT inside `pclm.text_encoder` is loaded fresh
                # from HF every run, so we only inspect the trainable gate.
                if not n.startswith("pclm.gate_mlp"):
                    continue
                if p.numel() == 0:
                    bad.append(n)
        if hasattr(self, "sound_mid_mm_projectors") and self.sound_mid_mm_projectors is not None:
            for n, p in self.sound_mid_mm_projectors.named_parameters(
                prefix="sound_mid_mm_projectors"
            ):
                if p.numel() == 0:
                    bad.append(n)
        if bad:
            raise RuntimeError(
                "PCLM weights have zero-sized tensors after load: "
                f"{bad}. The checkpoint was likely saved under DeepSpeed "
                "ZeRO-3 without GatheredParameters around save_pretrained. "
                "Retrain or re-save with the gather fix."
            )

    def set_llm_tokenizer(self, tokenizer):
        """Store the LLM tokenizer (needed by PCLM to decode input_ids to text)."""
        self._llm_tokenizer = tokenizer

    @property
    def padding_side(self):
        return self._padding_side

    @padding_side.setter
    def padding_side(self, padding_side: str):
        if padding_side not in ["left", "right"]:
            raise ValueError(f"{padding_side} is not `left` or `right`.")
        self._padding_side = padding_side

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.language_model.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings):
        self.language_model.set_output_embeddings(new_embeddings)

    def set_decoder(self, decoder):
        self.language_model.set_decoder(decoder)

    def get_decoder(self):
        return self.language_model.get_decoder()

    def _merge_input_ids_with_audio_features(
        self, audio_features, num_audio_tokens, inputs_embeds, input_ids, attention_mask, labels
    ):
        """
        Merge input_ids with with audio features into final embeddings

        Args:
            audio_features (`torch.Tensor` of shape `(num_audios, max_audio_tokens, embed_dim)`):
                All audio vectors of all audios in the batch
            num_audio_tokens (`torch.LongTensor` of shape `(num_audios)`):
                The length of audio embeddings of each audio as stacked in `audio_features`
            inputs_embeds (`torch.Tensor` of shape `(batch_size, sequence_length, embed_dim)`):
                Token embeddings before merging with audio embeddings
            input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
                Input_ids of tokens, possibly filled with audio token
            attention_mask (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
                Mask to avoid performing attention on padding token indices.
            labels (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*)
                labels need to be recalculated to support training (if provided)
        Returns:
            final_embedding, final_attention_mask, final_labels, position_ids, final_input_ids

        Explanation:
            each audio has variable length embeddings, with length specified by num_audio_tokens
            audio_features is concatenation of all audio embed vectors
            task: fill each <|AUDIO|> with the correct number of audio embeddings
            Example:
                X (5 tokens), Y (3 tokens), Z (8 tokens)
                X, Y are in the same sequence (in-context learning)
            if right padding
                input_ids: [
                    a b c d e f X g h i j k Y l m
                    o p q r Z s t u v _ _ _ _ _ _
                ]
                input_ids should be: [
                    a b c d e f X X X X X g h i j k Y Y Y l m
                    o p q r Z Z Z Z Z Z Z Z s t u v _ _ _ _ _
                ]
                labels should be: [
                    a b c d e f _ _ _ _ _ g h i j k _ _ _ l m
                    o p q r _ _ _ _ _ _ _ _ s t u v _ _ _ _ _
                ]
            elif left padding
                input_ids: [
                    a b c d e f X g h i j k Y l m
                    _ _ _ _ _ _ o p q r Z s t u v
                ]
                input_ids should be: [
                    a b c d e f X X X X X g h i j k Y Y Y l m
                    _ _ _ _ _ o p q r Z Z Z Z Z Z Z Z s t u v
                ]
                labels should be: [
                    a b c d e f _ _ _ _ _ g h i j k _ _ _ l m
                    _ _ _ _ _ o p q r _ _ _ _ _ _ _ _ s t u v
                ]
            Edge cases:
                * If tokens are same but audio token sizes are different, then cannot infer left or right padding
                ```python
                url1 = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen2-Audio/audio/glass-breaking-151256.mp3"
                audio1, _ = librosa.load(BytesIO(urlopen(url1).read()), sr=processor.feature_extractor.sampling_rate)
                url2 = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen2-Audio/audio/f2641_0_throatclearing.wav"
                audio2, _ = librosa.load(BytesIO(urlopen(url2).read()), sr=processor.feature_extractor.sampling_rate)
                prompts = [
                    "[INST] <|AUDIO|>\nWhat is that in this audio? [/INST]",
                    "[INST] <|AUDIO|>\nWhat is that in this audio? [/INST]",
                ]
                inputs = processor(text=prompts, audios=[audio1, audio2], return_tensors='pt', padding=True).to("cuda")
                    audio1 has 101 tokens, while audio2 has 72 tokens
                ```

                input_ids: [
                    a b c d X g h
                    i j Y k l m n
                ]
                where X is 3 tokens while Y is 5, this mean after merge
                if left-padding (batched generation)
                    input_ids should be: [
                        _ _ a b c d X X X g h
                        i j Y Y Y Y Y k l m n
                    ]
                elif (right padding) (training)
                    input_ids should be: [
                        a b c d X X X g h _ _
                        i j Y Y Y Y Y k l m n
                    ]
        """
        num_audios, max_audio_tokens, embed_dim = audio_features.shape
        audio_features_mask = torch.arange(max_audio_tokens).expand(num_audios, max_audio_tokens).to(
            num_audio_tokens.device
        ) < num_audio_tokens.unsqueeze(1)
        masked_audio_features = audio_features[audio_features_mask].view(-1, embed_dim)
        batch_size, sequence_length = input_ids.shape
        _left_padding = torch.any(attention_mask[:, 0] == 0)
        _right_padding = torch.any(attention_mask[:, -1] == 0)

        left_padding = True
        if batch_size > 1:
            if _left_padding and not _right_padding:
                left_padding = True
            elif not _left_padding and _right_padding:
                left_padding = False
            elif not _left_padding and not _right_padding:
                # both side is 1, so cannot tell
                left_padding = self.padding_side == "left"
            else:
                # invalid attention_mask
                raise ValueError(f"both side of attention_mask has zero, invalid. {attention_mask}")

        # 1. Create a mask to know where special audio tokens are
        special_audio_token_mask = input_ids == self.config.audio_token_id
        num_special_audio_tokens = torch.sum(special_audio_token_mask, dim=-1)

        # In case the Audio model or the Language model has been offloaded to CPU, we need to manually
        # set the corresponding tensors into their correct target device.
        target_device = inputs_embeds.device
        attention_mask = attention_mask.to(target_device)
        input_ids = input_ids.to(target_device)
        num_audio_tokens = num_audio_tokens.to(target_device)
        batch_indices, non_audio_indices = torch.where(
            (input_ids != self.config.audio_token_id) & (attention_mask == 1)
        )

        # 2. Compute the positions where text should be written
        # Calculate new positions for text tokens in merged audio-text sequence.
        # `special_audio_token_mask` identifies audio tokens. Each audio token will be replaced by `audio_feat_lengths - 1` text tokens.
        # `torch.cumsum` computes how each audio token shifts subsequent text token positions.
        token_placeholder_num = torch.zeros_like(input_ids)
        token_placeholder_num[special_audio_token_mask] = num_audio_tokens.long() - 1
        token_placeholder_num = token_placeholder_num + 1
        new_token_positions = torch.cumsum(token_placeholder_num, -1) - 1
        max_token_num = token_placeholder_num.sum(-1).max()
        nb_audio_pad = max_token_num - 1 - new_token_positions[:, -1]
        if left_padding:
            new_token_positions += nb_audio_pad[:, None]  # offset for left padding
        text_to_overwrite = new_token_positions[batch_indices, non_audio_indices]
        batch_indices, non_audio_indices, text_to_overwrite = (
            batch_indices.to(target_device),
            non_audio_indices.to(target_device),
            text_to_overwrite.to(target_device),
        )

        # 3. Create the full embedding, already padded to the maximum position
        final_embedding = torch.zeros(
            batch_size, max_token_num, embed_dim, dtype=inputs_embeds.dtype, device=inputs_embeds.device
        )
        final_attention_mask = torch.zeros(
            batch_size, max_token_num, dtype=attention_mask.dtype, device=inputs_embeds.device
        )
        final_input_ids = torch.full(
            (batch_size, max_token_num), self.pad_token_id, dtype=input_ids.dtype, device=inputs_embeds.device
        )

        # 4. Fill the embeddings based on the mask. If we have ["hey" "<audio>", "how", "are"]
        # we need to index copy on [0, 577, 578, 579] for the text and [1:576] for the audio features
        final_embedding[batch_indices, text_to_overwrite] = inputs_embeds[batch_indices, non_audio_indices]
        final_attention_mask[batch_indices, text_to_overwrite] = attention_mask[batch_indices, non_audio_indices]
        final_input_ids[batch_indices, text_to_overwrite] = input_ids[batch_indices, non_audio_indices]
        final_labels = None
        if labels is not None:
            labels = labels.to(target_device)
            final_labels = torch.full_like(final_attention_mask, self.config.ignore_index).to(torch.long)
            final_labels[batch_indices, text_to_overwrite] = labels[batch_indices, non_audio_indices]

        # 5. Fill the embeddings corresponding to the audios. Anything that is still zeros needs filling
        audio_to_overwrite = torch.full(
            (batch_size, max_token_num), True, dtype=torch.bool, device=inputs_embeds.device
        )
        audio_to_overwrite[batch_indices, text_to_overwrite] = False
        seq_indices = torch.arange(max_token_num).unsqueeze(0).to(target_device)
        seq_indices = seq_indices.expand(batch_size, max_token_num)

        if left_padding:
            # exclude padding on the left
            max_token_num = max_token_num.to(target_device)
            val = (max_token_num - seq_indices) <= (
                token_placeholder_num.sum(-1) - (attention_mask == 0).long().sum(-1)
            )[:, None]
        else:
            # exclude padding on the right
            val = seq_indices < (token_placeholder_num.sum(-1) - (attention_mask == 0).long().sum(-1))[:, None]

        audio_to_overwrite &= val

        if audio_to_overwrite.sum() != num_audio_tokens.sum():
            raise ValueError(
                f"The input provided to the model are wrong. The number of audio tokens is {num_special_audio_tokens} while"
                f" the number of audio given to the model is {num_audios}. This prevents correct indexing and breaks batch generation."
            )

        final_embedding[audio_to_overwrite] = (
            masked_audio_features.contiguous().reshape(-1, embed_dim)
            .to(device=target_device, dtype=final_embedding.dtype)
        )
        final_attention_mask |= audio_to_overwrite
        position_ids = (final_attention_mask.cumsum(-1) - 1).masked_fill_((final_attention_mask == 0), 1)

        return final_embedding, final_attention_mask, final_labels, position_ids, final_input_ids

    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        input_features: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        feature_attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
    ) -> Union[tuple, Qwen2AudioCausalLMOutputWithPast]:
        r"""
        feature_attention_mask (`torch.Tensor` of shape `(batch_size, feature_sequence_length)`):
            Mask to avoid performing attention on padding feature indices. Mask values selected in `[0, 1]`:

            - 1 for tokens that are **not masked**,
            - 0 for tokens that are **masked**.
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Example:

        ```python
        >>> from io import BytesIO
        >>> from urllib.request import urlopen
        >>> import librosa
        >>> from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

        >>> model = Qwen2AudioForConditionalGeneration.from_pretrained("Qwen/Qwen2-Audio-7B")
        >>> processor = AutoProcessor.from_pretrained("Qwen/Qwen2-Audio-7B")

        >>> prompt = "<|audio_bos|><|AUDIO|><|audio_eos|>Generate the caption in English:"
        >>> url = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen2-Audio/audio/glass-breaking-151256.mp3"
        >>> audio, _ = librosa.load(BytesIO(urlopen(url).read()), sr=self.processor.feature_extractor.sampling_rate)

        >>> inputs = processor(text=prompt, audios=audio, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(**inputs, max_length=30)
        >>> processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Generate the caption in English: Glass is breaking."
        ```"""

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        target_device = self.audio_tower.device

        if input_features is not None:
            input_features = input_features.to(target_device)
            feature_attention_mask = feature_attention_mask.to(target_device)

        if inputs_embeds is None:
            # 1. Extract the input embeddings
            inputs_embeds = self.get_input_embeddings()(input_ids)

            # 2. Merge text and audios
            if input_features is not None and input_ids.shape[1] != 1:
                audio_feat_lengths, audio_output_lengths = self.audio_tower._get_feat_extract_output_lengths(
                    feature_attention_mask.sum(-1)
                )
                batch_size, _, max_mel_seq_len = input_features.shape
                max_seq_len = (max_mel_seq_len - 2) // 2 + 1
                # Create a sequence tensor of shape (batch_size, max_seq_len)
                seq_range = (
                    torch.arange(0, max_seq_len, dtype=audio_feat_lengths.dtype, device=audio_feat_lengths.device)
                    .unsqueeze(0)
                    .expand(batch_size, max_seq_len)
                )
                lengths_expand = audio_feat_lengths.unsqueeze(1).expand(batch_size, max_seq_len)
                # Create mask
                padding_mask = seq_range >= lengths_expand

                audio_attention_mask_ = padding_mask.view(batch_size, 1, 1, max_seq_len).expand(
                    batch_size, 1, max_seq_len, max_seq_len
                )
                audio_attention_mask = audio_attention_mask_.to(
                    dtype=self.audio_tower.conv1.weight.dtype, device=self.audio_tower.conv1.weight.device
                )
                audio_attention_mask[audio_attention_mask_] = float("-inf")

                expose_layers = [int(x) for x in (getattr(self.config, "expose_layers", []) or [])]
                use_pclm = (
                    len(expose_layers) > 0
                    and bool(getattr(self.config, "use_pclm", False))
                    and self.pclm is not None
                )
                pclm_exclude_final = bool(getattr(self.config, "pclm_exclude_final", False))

                audio_outputs = self.audio_tower(
                    input_features,
                    attention_mask=audio_attention_mask,
                    output_hidden_states=use_pclm or len(expose_layers) > 0,
                )

                if use_pclm:
                    # --- PCLM: project each stream independently, then mix in H_llm space ---
                    # enc_states[i]  = input to encoder layer i (= output of layer i-1)
                    # enc_states[-1] = final output (post avg_pool + layer_norm)
                    enc_states = audio_outputs.hidden_states

                    # Project each mid-layer with its own projector (cloned from final projector).
                    # Apply the same avg_pool + layer_norm the encoder uses on the final layer
                    # so all streams share the same T_pooled time dimension before projection.
                    all_streams: List[torch.Tensor] = []
                    for layer_idx in expose_layers:
                        hs = enc_states[layer_idx + 1]              # [B, T_full, H_enc]
                        hs = self.audio_tower.avg_pooler(
                            hs.permute(0, 2, 1)
                        ).permute(0, 2, 1)                          # [B, T_pooled, H_enc]
                        hs = self.audio_tower.layer_norm(hs)
                        proj = self.sound_mid_mm_projectors[str(layer_idx)]
                        all_streams.append(proj(hs))                # [B, T_pooled, H_llm]

                    # Final layer projected with the standard projector
                    final_projected = self.multi_modal_projector(audio_outputs.last_hidden_state)
                    if not pclm_exclude_final:
                        all_streams.append(final_projected)         # [B, T_pooled, H_llm]

                    if self._llm_tokenizer is None:
                        raise RuntimeError(
                            "PCLM requires a tokenizer. Call model.set_llm_tokenizer(processor.tokenizer) after loading."
                        )
                    gates = self.pclm.get_gates(
                        input_ids, self.config.audio_token_id, self._llm_tokenizer
                    )  # [B, n_streams]

                    stacked = torch.stack(all_streams, dim=1)       # [B, n_streams, T_pooled, H_llm]
                    w = gates.to(stacked.dtype).unsqueeze(-1).unsqueeze(-1)
                    mixed = (stacked * w).sum(dim=1)                # [B, T_pooled, H_llm]

                    if pclm_exclude_final:
                        # Concatenate final (unweighted) with mixed mid-layers.
                        # NOTE: doubles audio token count — processor must insert 2x audio tokens.
                        audio_features = torch.cat([final_projected, mixed], dim=1)
                        audio_output_lengths = audio_output_lengths * 2
                    else:
                        audio_features = mixed
                else:
                    audio_features = self.multi_modal_projector(audio_outputs.last_hidden_state)

                # if we have consecutive audio tokens, then it means we expanded input_ids in processing
                audio_tokens = input_ids == self.config.audio_token_id
                legacy_processing = (audio_tokens[:, :-1] & audio_tokens[:, 1:]).sum() == 0

                if legacy_processing:
                    logger.warning_once(
                        "Expanding inputs for audio tokens in Qwen2Audio should be done in processing."
                    )
                    inputs_embeds, attention_mask, labels, position_ids, _ = self._merge_input_ids_with_audio_features(
                        audio_features, audio_output_lengths, inputs_embeds, input_ids, attention_mask, labels
                    )
                else:
                    num_audios, max_audio_tokens, embed_dim = audio_features.shape
                    audio_features_mask = torch.arange(max_audio_tokens, device=audio_output_lengths.device)[None, :]
                    audio_features_mask = audio_features_mask < audio_output_lengths[:, None]
                    audio_features = audio_features[audio_features_mask]

                    n_audio_tokens = (input_ids == self.config.audio_token_id).sum().item()
                    n_audio_features = audio_features.shape[0]

                    if n_audio_tokens != n_audio_features:
                        raise ValueError(
                            f"Audio features and audio tokens do not match: tokens: {n_audio_tokens}, features {n_audio_features}"
                        )
                    special_audio_mask = (input_ids == self.config.audio_token_id).to(inputs_embeds.device)
                    special_audio_mask = special_audio_mask.unsqueeze(-1).expand_as(inputs_embeds)
                    audio_features = audio_features.to(inputs_embeds.device, inputs_embeds.dtype)
                    inputs_embeds = inputs_embeds.masked_scatter(special_audio_mask, audio_features)

        outputs = self.language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        logits = outputs[0]

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            if attention_mask is not None:
                shift_attention_mask = attention_mask[..., 1:]
                shift_logits = logits[..., :-1, :][shift_attention_mask.to(logits.device) != 0].contiguous()
                shift_labels = labels[..., 1:][shift_attention_mask.to(labels.device) != 0].contiguous()
            else:
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1).to(shift_logits.device)
            )

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return Qwen2AudioCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            attention_mask=attention_mask,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        inputs_embeds=None,
        input_features=None,
        attention_mask=None,
        **kwargs,
    ):
        # Mirrors the official Qwen2AudioForConditionalGeneration to correctly handle the
        # legacy expansion path where _merge_input_ids_with_audio_features expands the
        # sequence length internally. Using super() from transformers>=4.46 computes a
        # cache_position based on the original (unexpanded) input_ids length, which
        # mismatches the expanded inputs_embeds and causes wrong positional encodings.

        if past_key_values is not None:
            if isinstance(past_key_values, Cache):
                cache_length = past_key_values.get_seq_length()
                past_length = past_key_values.seen_tokens
            else:
                cache_length = past_length = past_key_values[0][0].shape[2]

            # Extend attention_mask to cover the newly generated token.
            if input_features is not None and kwargs.get("attention_mask") is not None:
                attention_mask = kwargs["attention_mask"]
                attention_mask = torch.cat(
                    [attention_mask, attention_mask.new_ones((attention_mask.shape[0], 1))], dim=-1
                )

            # Keep only the unprocessed tokens.
            if attention_mask is not None and attention_mask.shape[1] > input_ids.shape[1]:
                input_ids = input_ids[:, -(attention_mask.shape[1] - past_length):]
            elif past_length < input_ids.shape[1]:
                input_ids = input_ids[:, past_length:]
            elif self.config.audio_token_index in input_ids:
                input_ids = input_ids[:, input_ids.shape[1] - 1:]
            if cache_length < past_length and attention_mask is not None:
                attention_mask = attention_mask[:, -(cache_length + input_ids.shape[1]):]

        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -input_ids.shape[1]:]

        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        feature_attention_mask = kwargs.get("feature_attention_mask", None)
        model_inputs.update(
            {
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
                "input_features": input_features,
                "feature_attention_mask": feature_attention_mask,
            }
        )
        return model_inputs


__all__ = ["Qwen2AudioForConditionalGeneration", "Qwen2AudioPreTrainedModel", "Qwen2AudioEncoder"]
