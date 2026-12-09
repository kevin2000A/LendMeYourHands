"""Public API for WAM's artifact cache manager."""

from .binding import (
    CacheBinding,
    CacheDataProjection,
    CacheDevicePlacement,
    CacheRuntimeBindings,
)
from .config import CacheConfig, CacheMode, CacheValidationMode, VaeCacheConfig
from .codec import (
    EncodedTensor,
    INT8_SYMMETRIC_CODEC,
    RAW_CODEC,
    materialize_cache_tensor,
    quantize_symmetric_int8,
)
from .contracts import (
    ArtifactContract,
    ArtifactSnapshot,
    ArtifactValidationReport,
    PreflightReport,
    PublishReport,
    TensorSpec,
    ValidatedCacheSnapshot,
    dtype_from_name,
    dtype_name,
)
from .errors import CacheError
from .fields import (
    ARTIFACT_CACHE_FIELDS,
    DEFAULT_VAE_CACHE_FIELDS,
    FIELD_ARTIFACT_IDS,
    FIELD_SAMPLE_KEYS,
    VLM_ARTIFACT_ID,
    VLM_CACHE_FIELD,
    CacheField,
    cache_key_for_sample,
    expected_vae_latent_shapes,
    normalize_cache_fields,
    normalize_cache_selection,
    vae_artifact_id,
    vlm_artifact_id,
)
from .manager import CacheManager


__all__ = [
    "ARTIFACT_CACHE_FIELDS",
    "DEFAULT_VAE_CACHE_FIELDS",
    "FIELD_ARTIFACT_IDS",
    "FIELD_SAMPLE_KEYS",
    "VLM_ARTIFACT_ID",
    "VLM_CACHE_FIELD",
    "ArtifactContract",
    "ArtifactSnapshot",
    "ArtifactValidationReport",
    "CacheBinding",
    "CacheDataProjection",
    "CacheConfig",
    "CacheDevicePlacement",
    "CacheError",
    "EncodedTensor",
    "CacheField",
    "CacheManager",
    "CacheMode",
    "CacheValidationMode",
    "CacheRuntimeBindings",
    "PreflightReport",
    "INT8_SYMMETRIC_CODEC",
    "PublishReport",
    "TensorSpec",
    "RAW_CODEC",
    "ValidatedCacheSnapshot",
    "VaeCacheConfig",
    "cache_key_for_sample",
    "dtype_from_name",
    "dtype_name",
    "expected_vae_latent_shapes",
    "materialize_cache_tensor",
    "normalize_cache_fields",
    "normalize_cache_selection",
    "quantize_symmetric_int8",
    "vae_artifact_id",
    "vlm_artifact_id",
]
