# %% [markdown]
# # Vision Transformer for Multispectral Satellite Imagery
# 
# This module implements a Vision Transformer (ViT) specifically designed for
# multispectral satellite imagery classification. The model is adapted to handle
# 13-band Sentinel-2 data and can be used for land cover classification tasks.

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple
import timm
from transformers import ViTConfig, ViTModel, ViTForImageClassification


class MultispectralVisionTransformer(nn.Module):
    """
    Vision Transformer adapted for multispectral satellite imagery.
    
    This model is specifically designed for 13-band Sentinel-2 data and
    can be used for land cover classification tasks like EuroSAT.
    
    Args:
        num_bands: Number of spectral bands (default: 13 for Sentinel-2)
        image_size: Size of input images (default: 64)
        patch_size: Size of patches (default: 8)
        num_classes: Number of output classes (default: 10 for EuroSAT)
        embed_dim: Embedding dimension (default: 768)
        depth: Number of transformer layers (default: 12)
        num_heads: Number of attention heads (default: 12)
        mlp_ratio: Ratio of MLP hidden dim to embedding dim (default: 4.0)
        dropout: Dropout rate (default: 0.1)
        attention_dropout: Attention dropout rate (default: 0.0)
        use_pretrained: Whether to use ImageNet pretrained weights (default: False)
    """
    
    def __init__(self,
                 num_bands: int = 13,
                 image_size: int = 64,
                 patch_size: int = 8,
                 num_classes: int = 10,
                 embed_dim: int = 768,
                 depth: int = 12,
                 num_heads: int = 12,
                 mlp_ratio: float = 4.0,
                 dropout: float = 0.1,
                 attention_dropout: float = 0.0,
                 use_pretrained: bool = False):
        
        super().__init__()
        
        self.num_bands = num_bands
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        
        # Calculate number of patches
        self.num_patches = (image_size // patch_size) ** 2
        
        # Patch embedding layer
        self.patch_embed = PatchEmbed(
            num_bands=num_bands,
            patch_size=patch_size,
            embed_dim=embed_dim
        )
        
        # Position embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # Transformer encoder
        self.transformer = TransformerEncoder(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attention_dropout=attention_dropout
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
        
        # Load pretrained weights if requested
        if use_pretrained:
            self._load_pretrained_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        # Initialize patch embedding
        nn.init.normal_(self.patch_embed.proj.weight, std=0.02)
        if self.patch_embed.proj.bias is not None:
            nn.init.constant_(self.patch_embed.proj.bias, 0)
        
        # Initialize position embedding
        nn.init.normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)
        
        # Initialize transformer
        self.transformer._init_weights()
        
        # Initialize classifier
        nn.init.normal_(self.classifier[1].weight, std=0.02)
        nn.init.constant_(self.classifier[1].bias, 0)
    
    def _load_pretrained_weights(self):
        """Load pretrained weights from ImageNet-trained ViT."""
        try:
            # Load pretrained ViT from timm
            pretrained_model = timm.create_model(
                'vit_base_patch16_224',
                pretrained=True,
                num_classes=0  # Remove classification head
            )
            
            # Copy patch embedding weights (adapt for different input channels)
            if hasattr(pretrained_model, 'patch_embed'):
                # For RGB (3 channels) to multispectral (13 channels) adaptation
                if self.num_bands != 3:
                    # Initialize new conv layer for multispectral input
                    old_weight = pretrained_model.patch_embed.proj.weight
                    new_weight = torch.zeros(
                        old_weight.shape[0], self.num_bands, 
                        old_weight.shape[2], old_weight.shape[3]
                    )
                    
                    # Copy RGB weights and initialize additional bands
                    new_weight[:, :3] = old_weight
                    if self.num_bands > 3:
                        # Initialize additional bands with small random values
                        nn.init.normal_(new_weight[:, 3:], std=0.02)
                    
                    self.patch_embed.proj.weight.data = new_weight
                else:
                    self.patch_embed.proj.weight.data = pretrained_model.patch_embed.proj.weight.data
                
                if pretrained_model.patch_embed.proj.bias is not None:
                    self.patch_embed.proj.bias.data = pretrained_model.patch_embed.proj.bias.data
            
            # Copy position embedding (adapt for different number of patches)
            if hasattr(pretrained_model, 'pos_embed'):
                old_pos_embed = pretrained_model.pos_embed.data
                if old_pos_embed.shape[1] != self.num_patches + 1:
                    # Interpolate position embedding to match our patch count
                    old_pos_embed = old_pos_embed.permute(0, 2, 1).unsqueeze(3)
                    new_pos_embed = F.interpolate(
                        old_pos_embed, 
                        size=self.num_patches + 1, 
                        mode='linear'
                    ).squeeze(3).permute(0, 2, 1)
                    self.pos_embed.data = new_pos_embed
                else:
                    self.pos_embed.data = old_pos_embed
            
            # Copy transformer weights
            if hasattr(pretrained_model, 'blocks'):
                for i, (pretrained_block, block) in enumerate(
                    zip(pretrained_model.blocks, self.transformer.blocks)
                ):
                    block.load_state_dict(pretrained_block.state_dict())
            
            print("Successfully loaded pretrained ImageNet weights")
            
        except Exception as e:
            print(f"Warning: Could not load pretrained weights: {e}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, num_bands, height, width)
            
        Returns:
            Logits tensor of shape (batch_size, num_classes)
        """
        batch_size = x.shape[0]
        
        # Patch embedding
        x = self.patch_embed(x)  # (batch_size, num_patches, embed_dim)
        
        # Add class token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # (batch_size, num_patches + 1, embed_dim)
        
        # Add position embedding
        x = x + self.pos_embed
        
        # Transformer encoding
        x = self.transformer(x)
        
        # Classification (use class token)
        x = x[:, 0]  # (batch_size, embed_dim)
        x = self.classifier(x)  # (batch_size, num_classes)
        
        return x
    
    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get attention weights for visualization.
        
        Args:
            x: Input tensor of shape (batch_size, num_bands, height, width)
            
        Returns:
            Attention weights tensor
        """
        batch_size = x.shape[0]
        
        # Patch embedding
        x = self.patch_embed(x)
        
        # Add class token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        # Add position embedding
        x = x + self.pos_embed
        
        # Get attention weights from transformer
        attention_weights = self.transformer.get_attention_weights(x)
        
        return attention_weights


class PatchEmbed(nn.Module):
    """Patch embedding layer for multispectral images."""
    
    def __init__(self, num_bands: int, patch_size: int, embed_dim: int):
        super().__init__()
        self.num_bands = num_bands
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        
        # Convolutional layer to create patches
        self.proj = nn.Conv2d(
            num_bands, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, num_bands, height, width)
            
        Returns:
            Patched tensor of shape (batch_size, num_patches, embed_dim)
        """
        x = self.proj(x)  # (batch_size, embed_dim, h//patch_size, w//patch_size)
        x = x.flatten(2)  # (batch_size, embed_dim, num_patches)
        x = x.transpose(1, 2)  # (batch_size, num_patches, embed_dim)
        return x


class TransformerEncoder(nn.Module):
    """Transformer encoder with multiple layers."""
    
    def __init__(self, embed_dim: int, depth: int, num_heads: int, 
                 mlp_ratio: float, dropout: float, attention_dropout: float):
        super().__init__()
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                attention_dropout=attention_dropout
            ) for _ in range(depth)
        ])
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through all transformer blocks."""
        for block in self.blocks:
            x = block(x)
        return x
    
    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Get attention weights from all blocks."""
        attention_weights = []
        for block in self.blocks:
            x, attn_weights = block(x, return_attention=True)
            attention_weights.append(attn_weights)
        return torch.stack(attention_weights, dim=1)
    
    def _init_weights(self):
        """Initialize transformer weights."""
        for block in self.blocks:
            block._init_weights()


class TransformerBlock(nn.Module):
    """Single transformer block with self-attention and MLP."""
    
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float,
                 dropout: float, attention_dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(
            embed_dim, num_heads, attention_dropout
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, int(embed_dim * mlp_ratio), dropout)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, return_attention: bool = False) -> torch.Tensor:
        """Forward pass."""
        if return_attention:
            # Self-attention with residual connection
            attn_out, attn_weights = self.attn(self.norm1(x), return_attention=True)
            x = x + self.dropout(attn_out)
            
            # MLP with residual connection
            x = x + self.dropout(self.mlp(self.norm2(x)))
            
            return x, attn_weights
        else:
            # Self-attention with residual connection
            x = x + self.dropout(self.attn(self.norm1(x)))
            
            # MLP with residual connection
            x = x + self.dropout(self.mlp(self.norm2(x)))
            
            return x
    
    def _init_weights(self):
        """Initialize block weights."""
        self.attn._init_weights()
        self.mlp._init_weights()


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism."""
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5
    
    def forward(self, x: torch.Tensor, return_attention: bool = False) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, embed_dim)
            return_attention: Whether to return attention weights
            
        Returns:
            Output tensor and optionally attention weights
        """
        batch_size, seq_len, embed_dim = x.shape
        
        # Linear transformation for Q, K, V
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch_size, num_heads, seq_len, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Compute attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(batch_size, seq_len, embed_dim)
        x = self.proj(x)
        
        if return_attention:
            return x, attn
        return x
    
    def _init_weights(self):
        """Initialize attention weights."""
        nn.init.normal_(self.qkv.weight, std=0.02)
        nn.init.constant_(self.qkv.bias, 0)
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.constant_(self.proj.bias, 0)


class MLP(nn.Module):
    """Multi-layer perceptron with GELU activation."""
    
    def __init__(self, in_features: int, hidden_features: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x
    
    def _init_weights(self):
        """Initialize MLP weights."""
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.constant_(self.fc1.bias, 0)
        nn.init.normal_(self.fc2.weight, std=0.02)
        nn.init.constant_(self.fc2.bias, 0)


def create_eurosat_model(
    num_classes: int = 10,
    num_bands: int = 13,
    image_size: int = 64,
    patch_size: int = 8,
    embed_dim: int = 768,
    depth: int = 12,
    num_heads: int = 12,
    use_pretrained: bool = False,
    model_size: str = "base"
) -> MultispectralVisionTransformer:
    """
    Create a Vision Transformer model for EuroSAT classification.
    
    Args:
        num_classes: Number of output classes (default: 10 for EuroSAT)
        num_bands: Number of input spectral bands (default: 13 for Sentinel-2)
        image_size: Size of input images (default: 64)
        patch_size: Size of patches (default: 8)
        embed_dim: Embedding dimension
        depth: Number of transformer layers
        num_heads: Number of attention heads
        use_pretrained: Whether to use ImageNet pretrained weights
        model_size: Model size variant ("tiny", "small", "base", "large")
        
    Returns:
        Configured MultispectralVisionTransformer model
    """
    
    # Model size configurations
    configs = {
        "tiny": {"embed_dim": 192, "depth": 12, "num_heads": 3},
        "small": {"embed_dim": 384, "depth": 12, "num_heads": 6},
        "base": {"embed_dim": 768, "depth": 12, "num_heads": 12},
        "large": {"embed_dim": 1024, "depth": 24, "num_heads": 16}
    }
    
    if model_size in configs:
        config = configs[model_size]
        embed_dim = config["embed_dim"]
        depth = config["depth"]
        num_heads = config["num_heads"]
    
    model = MultispectralVisionTransformer(
        num_bands=num_bands,  # Use the specified number of bands
        image_size=image_size,
        patch_size=patch_size,
        num_classes=num_classes,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        use_pretrained=use_pretrained
    )
    
    return model


class OSCDChangeDetectionModel(nn.Module):
    """
    Vision Transformer for OSCD change detection.
    
    This model takes image pairs (before/after) and outputs change detection
    predictions. It uses a siamese-like architecture with shared weights.
    """
    
    def __init__(self,
                 num_bands: int = 13,
                 image_size: int = 64,
                 patch_size: int = 8,
                 embed_dim: int = 768,
                 depth: int = 12,
                 num_heads: int = 12,
                 mlp_ratio: float = 4.0,
                 dropout: float = 0.1,
                 attention_dropout: float = 0.0,
                 use_pretrained: bool = False):
        
        super().__init__()
        
        self.num_bands = num_bands
        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        
        # Calculate number of patches
        self.num_patches = (image_size // patch_size) ** 2
        
        # Shared feature extractor (same weights for both images)
        self.feature_extractor = MultispectralVisionTransformer(
            num_bands=num_bands,
            image_size=image_size,
            patch_size=patch_size,
            num_classes=embed_dim,  # Use embed_dim as output for features
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attention_dropout=attention_dropout,
            use_pretrained=use_pretrained
        )
        
        # Remove the classification head from feature extractor
        self.feature_extractor.classifier = nn.Identity()
        
        # Change detection head
        self.change_detector = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),  # Concatenated features
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 1)  # Binary change detection
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        for module in self.change_detector.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for change detection.
        
        Args:
            x: Input tensor of shape (batch_size, 2, num_bands, height, width)
               where the second dimension represents before/after images
        
        Returns:
            Change detection logits of shape (batch_size, 1)
        """
        batch_size = x.shape[0]
        
        # Extract before and after images
        before_img = x[:, 0]  # (batch_size, num_bands, height, width)
        after_img = x[:, 1]   # (batch_size, num_bands, height, width)
        
        # Extract features from both images using shared weights
        before_features = self.feature_extractor(before_img)  # (batch_size, embed_dim)
        after_features = self.feature_extractor(after_img)    # (batch_size, embed_dim)
        
        # Concatenate features
        combined_features = torch.cat([before_features, after_features], dim=1)
        
        # Predict change
        change_logits = self.change_detector(combined_features)
        
        return change_logits


def create_oscd_model(
    image_size: int = 64,
    patch_size: int = 8,
    embed_dim: int = 768,
    depth: int = 12,
    num_heads: int = 12,
    use_pretrained: bool = False,
    model_size: str = "base"
) -> OSCDChangeDetectionModel:
    """
    Create a Vision Transformer model for OSCD change detection.
    
    Args:
        image_size: Size of input images (default: 64)
        patch_size: Size of patches (default: 8)
        embed_dim: Embedding dimension
        depth: Number of transformer layers
        num_heads: Number of attention heads
        use_pretrained: Whether to use ImageNet pretrained weights
        model_size: Model size variant ("tiny", "small", "base", "large")
        
    Returns:
        Configured OSCDChangeDetectionModel
    """
    
    # Model size configurations
    configs = {
        "tiny": {"embed_dim": 192, "depth": 12, "num_heads": 3},
        "small": {"embed_dim": 384, "depth": 12, "num_heads": 6},
        "base": {"embed_dim": 768, "depth": 12, "num_heads": 12},
        "large": {"embed_dim": 1024, "depth": 24, "num_heads": 16}
    }
    
    if model_size in configs:
        config = configs[model_size]
        embed_dim = config["embed_dim"]
        depth = config["depth"]
        num_heads = config["num_heads"]
    
    model = OSCDChangeDetectionModel(
        num_bands=13,  # Sentinel-2 bands
        image_size=image_size,
        patch_size=patch_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        use_pretrained=use_pretrained
    )
    
    return model


# %% [markdown]
# # Model Testing and Example Usage

# %%
if __name__ == "__main__":
    # Test the models
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    print("=" * 50)
    print("TESTING EUROSAT MODEL")
    print("=" * 50)
    
    # Create EuroSAT model
    eurosat_model = create_eurosat_model(
        num_classes=10,
        model_size="base",
        use_pretrained=False
    )
    eurosat_model.to(device)
    
    # Create dummy input for EuroSAT
    batch_size = 4
    eurosat_input = torch.randn(batch_size, 13, 64, 64).to(device)
    
    # Forward pass
    with torch.no_grad():
        eurosat_output = eurosat_model(eurosat_input)
        print(f"EuroSAT Input shape: {eurosat_input.shape}")
        print(f"EuroSAT Output shape: {eurosat_output.shape}")
        print(f"EuroSAT Model parameters: {sum(p.numel() for p in eurosat_model.parameters()):,}")
    
    # Test attention weights
    with torch.no_grad():
        attention_weights = eurosat_model.get_attention_weights(eurosat_input)
        print(f"EuroSAT Attention weights shape: {attention_weights.shape}")
    
    print("\n" + "=" * 50)
    print("TESTING OSCD MODEL")
    print("=" * 50)
    
    # Create OSCD model
    oscd_model = create_oscd_model(
        model_size="base",
        use_pretrained=False
    )
    oscd_model.to(device)
    
    # Create dummy input for OSCD (image pairs)
    oscd_input = torch.randn(batch_size, 2, 13, 64, 64).to(device)
    
    # Forward pass
    with torch.no_grad():
        oscd_output = oscd_model(oscd_input)
        print(f"OSCD Input shape: {oscd_input.shape}")
        print(f"OSCD Output shape: {oscd_output.shape}")
        print(f"OSCD Model parameters: {sum(p.numel() for p in oscd_model.parameters()):,}")
    
    print("\n" + "=" * 50)
    print("ALL TESTS PASSED!")
    print("=" * 50) 