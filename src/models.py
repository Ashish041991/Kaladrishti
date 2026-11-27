"""Project KALADRISHTI Neural Architectures.

Includes:
1. Stage1MultiTaskNet: Multi-task dual-head model predicting Threat Actor attribution
   and MITRE ATT&CK technique activations with homoscedastic uncertainty loss.
2. Stage2ForecastEngine: Dual-engine horizon forecaster (Route A Strategic Asset
   Forecaster and Route B Opportunistic Vertical Exposure Forecaster).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Stage1MultiTaskNet(nn.Module):
    """Stage 1 Multi-Task Deep Neural Network.
    
    Transforms Strategy B variable-length CVE exploit sequences alongside
    victim contextual attributes (NAICS vertical, initial asset, incident action,
    and cyclical environmental features) into:
      1. Actor attribution logits (27 classes)
      2. Multi-label MITRE ATT&CK TTP logits (21 classes)
      3. Unified latent representation X1 in R^40
    """

    def __init__(
        self,
        num_cves: int = 9,
        num_verticals: int = 21,
        num_assets: int = 21,
        num_actions: int = 5,
        num_actors: int = 27,
        num_mitre: int = 21,
    ):
        super().__init__()
        # CVE Embedding and Dual Mean/Max Pooling Projection
        self.cve_emb = nn.Embedding(num_cves, 32, padding_idx=0)
        self.cve_pool_proj = nn.Linear(64, 32)

        # Context Embeddings & Projection
        self.vert_emb = nn.Embedding(num_verticals, 4)
        self.asset_emb = nn.Embedding(num_assets, 4)
        self.action_emb = nn.Embedding(num_actions, 4)
        # Context raw: 4 (vert) + 4 (asset) + 4 (action) + 3 (env_feats) = 15
        self.context_proj = nn.Linear(15, 8)

        # Shared Backbone Network: X1 in R^40 -> 256 -> 128
        self.shared_net = nn.Sequential(
            nn.Linear(40, 256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(p=0.2),
        )

        # Dual Prediction Heads
        self.head_actor = nn.Linear(128, num_actors)
        self.head_mitre = nn.Linear(128, num_mitre)

        # Homoscedastic Task Uncertainty Parameters
        self.log_var_actor = nn.Parameter(torch.zeros(1))
        self.log_var_mitre = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        cve_tokens: torch.Tensor,
        vertical: torch.Tensor,
        asset: torch.Tensor,
        action: torch.Tensor,
        env_feats: torch.Tensor,
    ):
        """Forward pass.
        
        Args:
            cve_tokens: LongTensor of shape [batch, max_cve_len]
            vertical: LongTensor of shape [batch]
            asset: LongTensor of shape [batch]
            action: LongTensor of shape [batch]
            env_feats: FloatTensor of shape [batch, 3] (sin_month, cos_month, cve_cnt)
            
        Returns:
            logits_actor: [batch, num_actors]
            logits_mitre: [batch, num_mitre]
            x1: [batch, 40]
        """
        # Mask out padding tokens (index 0)
        mask = (cve_tokens != 0).unsqueeze(-1).float()
        emb = self.cve_emb(cve_tokens) * mask
        lengths = mask.sum(dim=1).clamp(min=1.0)
        mean_pool = emb.sum(dim=1) / lengths

        # Masked max pooling
        max_pool = emb.masked_fill(mask == 0, -1e9).max(dim=1).values
        # Safe zero-fallback when all tokens are padding
        max_pool = torch.where(mask.sum(dim=1) > 0, max_pool, torch.zeros_like(max_pool))

        cve_vec = F.relu(self.cve_pool_proj(torch.cat([mean_pool, max_pool], dim=-1)))  # [batch, 32]

        # Context vector projection
        cat_raw = torch.cat([
            self.vert_emb(vertical),
            self.asset_emb(asset),
            self.action_emb(action),
            env_feats,
        ], dim=-1)  # [batch, 15]
        ctx_vec = F.relu(self.context_proj(cat_raw))  # [batch, 8]

        # Consolidated Stage 1 Feature Representation X1 in R^40
        x1 = torch.cat([cve_vec, ctx_vec], dim=-1)  # [batch, 40]
        h = self.shared_net(x1)  # [batch, 128]

        logits_actor = self.head_actor(h)
        logits_mitre = self.head_mitre(h)

        return logits_actor, logits_mitre, x1


class Stage2ForecastEngine(nn.Module):
    """Stage 2 Dual Forecasting Network Engine.
    
    Input: Enriched feature vector X2 in R^88:
      - X1 latent context: 40 dims
      - Actor posterior probability distribution: 27 dims
      - Predicted MITRE TTP multi-label probabilities: 21 dims
      Total = 40 + 27 + 21 = 88 dimensions.
      
    Outputs:
      - For Route A: Softmax distribution over 21 Strategic Destination Asset targets.
      - For Route B: Softmax distribution over 21 Adjacent Exposed Infrastructure Verticals.
    """

    def __init__(self, in_dim: int = 88, out_classes: int = 21, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.25),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_dim // 2, out_classes),
        )

    def forward(self, x2: torch.Tensor) -> torch.Tensor:
        """Forward pass through Stage 2 engine.
        
        Args:
            x2: FloatTensor of shape [batch, 88]
            
        Returns:
            logits: FloatTensor of shape [batch, out_classes]
        """
        return self.net(x2)
