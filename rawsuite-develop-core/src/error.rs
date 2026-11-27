use thiserror::Error;

/// Errors originating in the pure domain/math core crate.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
    #[error("singular color matrix cannot be inverted")]
    SingularMatrix,
    #[error("invalid tile layout: tile_size must be > 0")]
    InvalidTileLayout,
}
