import torch
import torch.nn as nn
import sys
import os

class AttentionPooling(nn.Module):
    """
    注意力池化层 (Attention Pooling)
    核心思想是对序列中的元素分配不同的权重，并进行加权求和，从而将变长或等长序列聚合为单一特征向量。
    """
    def __init__(self, in_features, hidden_dim=256):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        # x 形状: [B, N, D]
        # B 是 Batch Size, N 是序列长度 (Patch数或骨头数), D 是特征维度
        
        attn_weights = self.attention(x)             # [B, N, 1]
        attn_weights = torch.softmax(attn_weights, dim=1) # 在 N 的维度上归一化
        
        # 按照拿到的权重进行加权求和
        # x * attn_weights 会利用广播机制把特征按照权重缩放
        pooled_features = torch.sum(x * attn_weights, dim=1) # [B, D]
        
        return pooled_features, attn_weights


class OsteoporosisMILModel(nn.Module):
    """
    骨质疏松多示例学习 (MIL) 架构模型
    层级架构:
    1. 【骨内级别 Intra-bone】: SimMIM Encoder -> Attention Pooling (聚合单块骨头的所有 Patch)
    2. 【骨间级别 Inter-bone】: Transformer Encoder (让四块骨头互相交流) -> Final Attention Pooling -> 分类
    """
    def __init__(self, config=None, ckpt_path=None, feature_dim=1024, num_classes=4, freeze_encoder=False, offline_features=False):
        # 注意: Swin Base 最后的特征维度通常是 1024, Base 以下可能是 768.
        super().__init__()

        import torch
        
        self.offline_features = offline_features
        if not self.offline_features:
            # ==========================================
            # 0. 自动在内部根据 config 构建 SimMIM 编码器
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if project_root not in sys.path:
                sys.path.append(project_root)
                
            from SimMIM.models import build_model as build_simmim_model
            self.encoder = build_simmim_model(config, is_pretrain=False)
            
            # 自动加载去除 encoder. 前缀的真实权重，免去在外部手动调用的烦恼
            if ckpt_path is not None:
                import torch
                checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
                checkpoint_model = checkpoint['model']
                if any([True if 'encoder.' in k else False for k in checkpoint_model.keys()]):
                    checkpoint_model = {k.replace('encoder.', ''): v for k, v in checkpoint_model.items() if k.startswith('encoder.')}
                self.encoder.load_state_dict(checkpoint_model, strict=False)
            
            # 可选：是否冻结预训练好的编码器参数，只训练后端的注意力聚合层
            if freeze_encoder:
                for param in self.encoder.parameters():
                    param.requires_grad = False
                
        # ==========================================
        # 1. 骨内注意力池化 (Intra-bone Pooling) 与位置编码
        # 为 4 类骨头分别构建独立的注意力网络，因为不同骨头的纹理关注点不同
        # ==========================================
        self.intra_poolings = nn.ModuleDict({
            "scapula": AttentionPooling(feature_dim),
            "clavicle": AttentionPooling(feature_dim),
            "ribs": AttentionPooling(feature_dim),
            "spine": AttentionPooling(feature_dim)
        })
        
        # 为各骨骼内部的每一个 Patch 添加专属的可学习位置编码（按照江门医院原图裁剪逻辑，数量是严格固定的）
        self.intra_pos_embeds = nn.ParameterDict({
            "scapula": nn.Parameter(torch.zeros(1, 80, feature_dim)),
            "clavicle": nn.Parameter(torch.zeros(1, 28, feature_dim)),
            "ribs": nn.Parameter(torch.zeros(1, 216, feature_dim)),
            "spine": nn.Parameter(torch.zeros(1, 51, feature_dim))
        })
        for k in self.intra_pos_embeds:
            nn.init.trunc_normal_(self.intra_pos_embeds[k], std=.02)
            
        # ==========================================
        # 2. 骨间交互层 (Inter-bone Interaction)
        # 增加容量：提升至 3 层 Transformer 以赋予网络足够深刻的非线性交流能力
        # ==========================================
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim, 
            nhead=8, 
            dim_feedforward=2048, 
            batch_first=True,
            dropout=0.2         
        )
        self.inter_transformer = nn.TransformerEncoder(encoder_layer, num_layers=3)
        
        # 因为序列固定为 [肩胛, 锁骨, 肋骨, 胸椎] 这 4 个骨头，我们给它们加上固定的可学习位置编码
        self.bone_pos_embed = nn.Parameter(torch.zeros(1, 4, feature_dim))
        nn.init.trunc_normal_(self.bone_pos_embed, std=.02)
        
        # ==========================================
        # 3. 全局骨骼注意力池化与分类器
        # ==========================================
        self.final_pooling = AttentionPooling(feature_dim)
        
        # Classifier MLP layers with LayerNorm, GELU, and Dropout
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.LayerNorm(512),   
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.LayerNorm(128),   
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
        
        # Ensure consistent ordering of bone features during processing
        self.bone_names = ["scapula", "clavicle", "ribs", "spine"]

    def forward(self, bones_dict):
        """
        前向传播
        :param bones_dict: key 是骨头名字，value 是形状为 [B, N_patches, 3, 192, 192] 的张量
        """
        bone_global_feats = []
        intra_attn_weights = {}
        
        # ---- 第一级：聚合每块骨头内部的切片特征 ----
        for bone_name in self.bone_names:
            x = bones_dict[bone_name]
            
            if not self.offline_features:
                # Online mode: extract features in real-time from images
                B, N, C, H, W = x.shape
                # (1) Flatten and pass through the model
                x_flat = x.view(B * N, C, H, W)
                
                # (2) Extract features from pretrained backbone model
                # Quiet context protection during feature extraction
                encoder_frozen = not next(self.encoder.parameters()).requires_grad
                if encoder_frozen:
                    with torch.no_grad():
                        feats_flat = self.encoder.forward_features(x_flat) 
                else:
                    feats_flat = self.encoder.forward_features(x_flat)
                
                # (3) Reshape features back to [Batch, N_patches, Feature_dim]
                feats = feats_flat.view(B, N, -1)
            else:
                # Offline mode: load pre-extracted features directly from disk
                # Features have shape [B, N, 1024]
                feats = x
                B, N, _ = x.shape
            
            # Add positional embedding for intra-bone patches
            # Add positional embeddings with truncation safety
            pos_embed = self.intra_pos_embeds[bone_name]
            feats = feats + pos_embed[:, :N, :]
            
            # (4) Intra-bone attention pooling to aggregate patch features
            bone_feat, attn = self.intra_poolings[bone_name](feats)
            
            bone_global_feats.append(bone_feat)      # Collect aggregated features
            intra_attn_weights[bone_name] = attn     # Store attention weights for downstream visualization
            
        # ---- 第二级：交流四块骨头之间的特征并决断 ----
        
        # (5) Stack bone features to shape [B, 4, D]
        inter_feats = torch.stack(bone_global_feats, dim=1)
        
        # (6) Add positional embeddings for bones
        inter_feats = inter_feats + self.bone_pos_embed
        
        # (7) Apply Transformer Encoder for inter-bone feature interaction
        inter_feats = self.inter_transformer(inter_feats)
        
        # (8) Inter-bone attention pooling to aggregate multi-bone features
        patient_feat, final_attn_weights = self.final_pooling(inter_feats)
        
        # (9) Classifier head to predict risk categories
        logits = self.classifier(patient_feat)
        
        # Return logits and hierarchical attention weights for interpretability
        return logits, (intra_attn_weights, final_attn_weights)

if __name__ == "__main__":
    pass