"""Frozen time-series foundation model encoders. Each backbone's heavy dependency is imported lazily,
so only the one you use needs to be installed."""

BACKBONES = ("moment", "mantis")


def load_backbone(model_name, n_classes, n_channels, device):
    """Returns (backbone, feature_dim)."""
    if model_name == "moment":
        from .moment import load_moment

        return load_moment(n_classes, n_channels), 768 * n_channels
    if model_name == "mantis":
        from .mantis import load_mantis

        model = load_mantis(device=device)
        return model, model.hidden_dim * n_channels
    raise ValueError(f"unknown backbone: {model_name}")


def extract_features(backbone, x):
    """x (B, C, T) -> pooled feature (B, feature_dim)."""
    if hasattr(backbone, "extract_features"):
        return backbone.extract_features(x)
    return backbone.classify(x_enc=x).embeddings.mean(dim=1)
