use std::io;
use thiserror::Error;

/// Errors returned by RAW and image decoding backends.
#[derive(Debug, Error)]
pub enum DecodeError {
    #[error("I/O error opening image: {0}")]
    Io(#[from] io::Error),
    #[error("unsupported image or RAW format: {0}")]
    Unsupported(String),
    #[error("failed to decode image: {0}")]
    DecodeFailed(String),
}

/// Errors returned during image export.
#[derive(Debug, Error)]
pub enum ExportError {
    #[error("I/O error writing output: {0}")]
    Io(#[from] io::Error),
    #[error("image encoding error: {0}")]
    Image(#[from] image::ImageError),
    #[error("invalid buffer size: expected {expected} elements, got {actual}")]
    InvalidBufferSize { expected: usize, actual: usize },
}

/// Errors returned during sidecar or settings persistence.
#[derive(Debug, Error)]
pub enum SidecarError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("XML parse/write error: {0}")]
    Xml(String),
}
