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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn core_error_display_messages_are_stable() {
        assert_eq!(
            CoreError::SingularMatrix.to_string(),
            "singular color matrix cannot be inverted"
        );
        assert_eq!(
            CoreError::InvalidTileLayout.to_string(),
            "invalid tile layout: tile_size must be > 0"
        );
        let serde_err = serde_json::from_str::<serde_json::Value>("{").unwrap_err();
        let wrapped = CoreError::Serialization(serde_err);
        let text = wrapped.to_string();
        assert!(text.starts_with("serialization error: "), "{text}");
        assert!(!text.is_empty());
    }

    #[test]
    fn core_error_from_serde_error_via_from_impl() {
        let inner = serde_json::Error::io(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "eof",
        ));
        let err: CoreError = inner.into();
        assert!(matches!(err, CoreError::Serialization(_)));
        assert!(err.to_string().contains("eof"));
    }
}
