# ------------------------------------------------------------------------
# Copyright (c) 2022 Toyota Research Institute
# ------------------------------------------------------------------------
import math
import warnings
from typing import Sequence
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn.bricks.transformer import (BaseTransformerLayer,
                                         TransformerLayerSequence,
                                         build_transformer_layer_sequence)
from mmcv.cnn.bricks.drop import build_dropout
from mmdet.models.utils.builder import TRANSFORMER
from mmcv.cnn import (build_activation_layer, build_conv_layer,
                      build_norm_layer, xavier_init)
from mmcv.runner.base_module import BaseModule
from mmcv.cnn.bricks.registry import (ATTENTION,TRANSFORMER_LAYER,
                                      TRANSFORMER_LAYER_SEQUENCE)
from mmcv.utils import (ConfigDict, build_from_cfg, deprecated_api_warning,
                        to_2tuple)







@TRANSFORMER.register_module()
class TemporalTransformer(BaseModule):
    """Implement a DETR transformer.
    Adapting the input and output to the motion reasoning purpose.
    """
    def __init__(self, encoder=None, decoder=None, init_cfg=None, cross=False):
        super(TemporalTransformer, self).__init__(init_cfg=init_cfg)
        if encoder is not None:
            self.encoder = build_transformer_layer_sequence(encoder)
        else:
            self.encoder = None
        self.decoder = build_transformer_layer_sequence(decoder)
        self.embed_dims = self.decoder.embed_dims
        self.cross = cross
        

        
    def init_weights(self):
        for m in self.modules():
            if hasattr(m, 'weight') and m.weight.dim() > 1:
                xavier_init(m, distribution='uniform')
        self._is_init = True
        return
    
    def forward(self, target, x, query_embed, pos_embed, query_key_padding_mask=None, key_padding_mask=None):
        """ The general transformer interface for temporal/spatial cross attention
        Args:
            target: query feature [num_query, len, dim]  torch.Size([500, 8, 256])
            x: key/value features [num_query, len, dim]          torch.Size([500, 3, 256])
            query_embed: query positional embedding [num_query, len, dim]   torch.Size([500, 8, 256])
            pos_embed: key positional embedding [num_query, len, dim]
        """
        # suit the shape for transformer
        bs = 1
        memory = x.transpose(0, 1)   # torch.Size([3, 500, 256])
        pos_embed = pos_embed.transpose(0, 1)
        query_embed = query_embed.transpose(0, 1)  # [num_query, dim] -> [num_query, bs, dim]
        target = target.transpose(0, 1)  # [num_query, dim] -> [num_query, bs, dim]
        
        # if query_key_padding_mask is not None:
        #     query_key_padding_mask = query_key_padding_mask.transpose(0, 1)
        
        # if key_padding_mask is not None:
        #     key_padding_mask = key_padding_mask.transpose(0, 1)
        
        # out_dec: [num_layers, num_query, bs, dim]
        out_dec = self.decoder(    # torch.Size([1, 507, 256])
            query=target,
            key=memory,
            value=memory,
            key_pos=pos_embed,
            query_pos=query_embed,
            query_key_padding_mask=query_key_padding_mask,
            key_padding_mask=key_padding_mask)[-1]
        out_dec = out_dec.transpose(0, 1)  # torch.Size([507, 1, 256])
        return out_dec




@TRANSFORMER.register_module()
class VisionTrajectoryTransformer(nn.Module):
    def __init__(self, query_dim, key_value_dim, num_heads, num_layers, dropout_rate=0.1):
        super(VisionTrajectoryTransformer, self).__init__()
        
        self.query_embed = nn.Linear(query_dim, query_dim)
        self.key_value_embed = nn.Linear(key_value_dim, query_dim)

        # Transformer encoder layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=query_dim,
            nhead=num_heads,
            dropout=dropout_rate,
            batch_first=True
        )
        
        # 使用多个编码器层堆叠
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, track_queries, image_features):
        batch_size, num_cam, c, h, w = image_features.size()
        image_features = image_features.view(batch_size*num_cam, c, h*w).permute(0, 2, 1)  # [batch_size*num_cam, h*w, c]

        # 投影到适合Transformer的维度
        track_queries = self.query_embed(track_queries)  # [batch_size, seq_len, query_dim]
        image_features = self.key_value_embed(image_features)  # [batch_size*num_cam, h*w, query_dim]

        # 对image_features进行平均，以获得每个camera的全局特征
        image_features = image_features.mean(dim=1)  # [batch_size*num_cam, query_dim]
        image_features = image_features.view(batch_size, num_cam, -1).mean(dim=1)  # [batch_size, query_dim]

        # 由于Transformer只接受单个输入，将image_features扩展并与track_queries相加作为Transformer的输入
        expanded_image_features = image_features.unsqueeze(1).repeat(1, track_queries.size(1), 1)  # [batch_size, seq_len, query_dim]
        transformer_input = track_queries + expanded_image_features  # element-wise addition

        # 通过Transformer编码器
        output = self.transformer_encoder(transformer_input)

        return output
    
 
    
    
# @TRANSFORMER.register_module()
# class TemporalTransformer(BaseModule):
#     """Implement a DETR transformer.
#     Adapting the input and output to the motion reasoning purpose.
#     """
#     def __init__(self, encoder=None, decoder=None, init_cfg=None, cross=False):
#         super(TemporalTransformer, self).__init__(init_cfg=init_cfg)
#         if encoder is not None:
#             self.encoder = build_transformer_layer_sequence(encoder)
#         else:
#             self.encoder = None
#         self.decoder = build_transformer_layer_sequence(decoder)
#         self.embed_dims = self.decoder.embed_dims
#         self.cross = cross
        
#         # 新增的VTE模块
#         # 实例化模型
#         self.VTE = VisionTrajectoryTransformer(query_dim=256, key_value_dim=256, num_heads=8, num_layers=3, dropout_rate=0.1)
        
#         # # 转到和self.decoder一样的device
#         # device = next(self.decoder.parameters()).device
#         # self.VTE.to(device)
        
        
#     def init_weights(self):
#         for m in self.modules():
#             if hasattr(m, 'weight') and m.weight.dim() > 1:
#                 xavier_init(m, distribution='uniform')
#         self._is_init = True
#         return
    
#     def forward(self, target, x, query_embed, pos_embed, vision_features=None, query_key_padding_mask=None, key_padding_mask=None):
        """ The general transformer interface for temporal/spatial cross attention
        Args:
            target: query feature [num_query, len, dim]  torch.Size([500, 8, 256])
            x: key/value features [num_query, len, dim]          torch.Size([500, 3, 256])
            query_embed: query positional embedding [num_query, len, dim]   torch.Size([500, 8, 256])
            pos_embed: key positional embedding [num_query, len, dim]
        """
        # suit the shape for transformer
        bs = 1
        memory = x.transpose(0, 1)   # torch.Size([3, 500, 256])
        pos_embed = pos_embed.transpose(0, 1)
        query_embed = query_embed.transpose(0, 1)  # [num_query, dim] -> [num_query, bs, dim]
        target = target.transpose(0, 1)  # [num_query, dim] -> [num_query, bs, dim]
        
        # if query_key_padding_mask is not None:
        #     query_key_padding_mask = query_key_padding_mask.transpose(0, 1)
        
        # if key_padding_mask is not None:
        #     key_padding_mask = key_padding_mask.transpose(0, 1)
        
        # out_dec: [num_layers, num_query, bs, dim]
        out_dec = self.decoder(    # torch.Size([1, 507, 256])
            query=target,
            key=memory,
            value=memory,
            key_pos=pos_embed,
            query_pos=query_embed,
            query_key_padding_mask=query_key_padding_mask,
            key_padding_mask=key_padding_mask)[-1]
        out_dec = out_dec.transpose(0, 1)  # torch.Size([507, 1, 256])
        
        
        # VTE模块
        # print(out_dec.size())  # torch.Size([507, 1, 256])
        # print(vision_features.size())  # torch.Size([1, 6, 256, 20, 50])
        if vision_features is not None:
            out_dec = self.VTE(out_dec, vision_features)
        return out_dec