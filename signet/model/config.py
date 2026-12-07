"""The architecture every miner trains: fixed by the network, identified by ARCH_ID.

SHuBERT-style sign encoder feeding ByT5-Base (about 670M parameters):

    per frame, at FPS:   face crop   -> DINOv2-face  -> 384 ┐
                         left hand   -> DINOv2-hand  -> 384 │  signet.features
                         right hand  -> DINOv2-hand  -> 384 │  (fixed, not trained,
                         upper body  -> 7 points x 2 ->  14 ┘   not in the weights file)
        -> SignEncoder: per-stream LayerNorm + Linear to 256, concatenated (1024),
           Linear to 768, convolutional position embedding, 12 post-LN layers
        -> adapter: Linear 768 -> 1536
        -> ByT5-Base encoder (18 layers) and decoder (6 layers), bytes out

A miner's weights file holds the sign encoder, the adapter and ByT5. The
feature extractors are the network's and identical for everyone. The encoder
matches SHuBERT (Gueuwou et al., ACL 2025, MIT) tensor for tensor, so its
pretrained weights can seed a miner's model (`signet miner init`); ByT5-Base
(Apache-2.0) is Google's.

Changing anything here is a new architecture with a new id and a new spec.
"""

from __future__ import annotations

from dataclasses import dataclass

ARCH_ID = "signet-shubert-byt5-v1"
DESCRIPTION = ("SHuBERT-style sign encoder (DINOv2 face/hand crops + upper-body pose, "
               "12x768) -> linear adapter -> ByT5-Base; inputs from signet.features")

#: Frames per second the features are sampled at (SHuBERT used every second
#: frame of 30 fps video).
FPS = 15

#: Longest input, in frames (120 s at FPS). Longer clips are cut here. Not part
#: of the weights: the encoder's position embedding is convolutional and ByT5's
#: positions are relative, so no tensor's shape depends on it.
MAX_FRAMES = 1800

#: Input streams, in the order the encoder concatenates them, and their widths.
STREAMS: tuple[str, ...] = ("face", "left_hand", "right_hand", "body_posture")
STREAM_DIMS: dict[str, int] = {"face": 384, "left_hand": 384, "right_hand": 384,
                               "body_posture": 14}


@dataclass(frozen=True)
class EncoderConfig:
    dim: int = 768
    layers: int = 12
    heads: int = 12
    ffn_dim: int = 3072
    conv_pos: int = 32           # kernel of the convolutional position embedding
    conv_pos_groups: int = 16
    intermediate_dim: int = 1024  # 4 streams x 256, before the projection to dim
    layer_norm_eps: float = 1e-5
    dropout: float = 0.1
    attention_dropout: float = 0.1


ENCODER = EncoderConfig()

#: ByT5-Base, as google/byt5-base's config.json. Dropout only matters in training.
BYT5_BASE: dict = {
    "vocab_size": 384, "d_model": 1536, "d_kv": 64, "d_ff": 3968, "num_layers": 18,
    "num_decoder_layers": 6, "num_heads": 12, "relative_attention_num_buckets": 32,
    "relative_attention_max_distance": 128, "dropout_rate": 0.1, "layer_norm_epsilon": 1e-6,
    "feed_forward_proj": "gated-gelu", "tie_word_embeddings": False,
    "is_encoder_decoder": True, "pad_token_id": 0, "eos_token_id": 1,
    "decoder_start_token_id": 0,
}

#: ByT5 token ids: 0 pad (and decoder start), 1 end, 2 unknown, then byte b is b + 3.
PAD_ID, EOS_ID, UNK_ID, BYTE_OFFSET = 0, 1, 2, 3
