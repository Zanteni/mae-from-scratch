"""maevit: Masked Autoencoder pre-training of Vision Transformers, and a reusable encoder.

    from maevit import ViTEncoder
    encoder = ViTEncoder.from_pretrained("encoder.pt")
    features = encoder(images)  # (B, embed_dim)
"""

from maevit.models import Backbone, ViTEncoder

__version__ = "0.1.0"
__all__ = ["Backbone", "ViTEncoder", "__version__"]
