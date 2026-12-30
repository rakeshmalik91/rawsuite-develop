//! Fast header/seek embedded JPEG extractor for RAW files.
//!
//! Reads only the container header and seeks directly to the smallest suitable
//! embedded JPEG preview (avoiding loading the full 40–120 MB RAW file or
//! invoking `rawler` when generating filmstrip thumbnails).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

const HEADER_PROBE_BYTES: usize = 512 * 1024;
const MIN_THUMB_JPEG_BYTES: usize = 2 * 1024;
const MAX_THUMB_JPEG_BYTES: usize = 8 * 1024 * 1024;

pub(crate) struct FastEmbeddedJpeg {
    pub bytes: Vec<u8>,
    pub orientation: u16,
}

/// Attempts to extract a compact embedded JPEG thumbnail/preview from a RAW file
/// using direct header/IFD seeks. Returns `None` if unsupported or malformed so
/// callers can fall back to `rawler`.
pub(crate) fn extract_fast_embedded_jpeg(path: &Path) -> Option<FastEmbeddedJpeg> {
    let mut file = File::open(path).ok()?;
    let file_len = file.metadata().ok()?.len() as usize;
    if file_len < 64 {
        return None;
    }
    let probe_len = file_len.min(HEADER_PROBE_BYTES);
    let mut header = vec![0u8; probe_len];
    file.read_exact(&mut header).ok()?;

    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    // 1. Fujifilm RAF: direct BE JPEG offset at bytes 84..88, length at 88..92.
    if ext == "raf" && header.starts_with(b"FUJIFILMCCD-RAW ") && header.len() >= 96 {
        let offset = u32::from_be_bytes([header[84], header[85], header[86], header[87]]) as usize;
        let len = u32::from_be_bytes([header[88], header[89], header[90], header[91]]) as usize;
        if let Some(bytes) = read_jpeg_at(&mut file, file_len, offset, len) {
            let orientation = read_orientation_from_bytes(&bytes).unwrap_or(1);
            return Some(FastEmbeddedJpeg { bytes, orientation });
        }
    }

    // 2. TIFF / TIFF-EP based RAWs (ARW, CR2, NEF, DNG, ORF, PEF, SRW, RW2, etc.).
    let le = if header.starts_with(b"II") {
        true
    } else if header.starts_with(b"MM") {
        false
    } else {
        return None;
    };

    let mut orientation: u16 = 1;
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    let ifd0_offset = read_u32(&header, 4, le)? as usize;
    let mut visited = Vec::with_capacity(8);
    let mut stack = vec![ifd0_offset];

    while let Some(ifd_off) = stack.pop() {
        if ifd_off == 0 || ifd_off + 2 > file_len || visited.contains(&ifd_off) || visited.len() >= 16
        {
            continue;
        }
        visited.push(ifd_off);
        let entry_count = read_file_u16(&mut file, &header, ifd_off, le)? as usize;
        if entry_count == 0 || entry_count > 512 {
            continue;
        }
        let table_bytes = entry_count.checked_mul(12)?;
        let table_start = ifd_off + 2;
        if table_start + table_bytes + 4 > file_len {
            continue;
        }

        let mut jpeg_off: Option<usize> = None;
        let mut jpeg_len: Option<usize> = None;
        let mut strip_off: Option<usize> = None;
        let mut strip_len: Option<usize> = None;
        let mut compression: Option<u32> = None;

        for i in 0..entry_count {
            let off = table_start + i * 12;
            let mut rec = [0u8; 12];
            if !read_file_exact(&mut file, &header, off, &mut rec) {
                break;
            }
            let tag = u16_at(&rec, 0, le);
            let field_type = u16_at(&rec, 2, le);
            let count = u32_at(&rec, 4, le);
            let value_u32 = u32_at(&rec, 8, le);
            let value_u16 = u16_at(&rec, 8, le);

            match tag {
                // Orientation (only take from IFD0 / first valid value).
                0x0112 if orientation == 1 && (1..=8).contains(&value_u16) => {
                    orientation = value_u16;
                }
                // Compression.
                0x0103 => {
                    compression = Some(if field_type == 3 {
                        value_u16 as u32
                    } else {
                        value_u32
                    });
                }
                // JPEGInterchangeFormat / length.
                0x0201 => jpeg_off = Some(value_u32 as usize),
                0x0202 => jpeg_len = Some(value_u32 as usize),
                // Single-strip JPEG (some DNG/NEF/CR2 previews).
                0x0111 if count == 1 => strip_off = Some(value_u32 as usize),
                0x0117 if count == 1 => strip_len = Some(value_u32 as usize),
                // SubIFDs.
                0x014A => {
                    if count == 1 {
                        if value_u32 != 0 {
                            stack.push(value_u32 as usize);
                        }
                    } else if count <= 16 && field_type == 4 {
                        let base = value_u32 as usize;
                        for j in 0..count as usize {
                            if let Some(sub) = read_file_u32(&mut file, &header, base + j * 4, le)
                                && sub != 0
                            {
                                stack.push(sub as usize);
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if let (Some(off), Some(len)) = (jpeg_off, jpeg_len)
            && (MIN_THUMB_JPEG_BYTES..=MAX_THUMB_JPEG_BYTES).contains(&len)
        {
            candidates.push((off, len));
        } else if let (Some(off), Some(len)) = (strip_off, strip_len)
            && (MIN_THUMB_JPEG_BYTES..=MAX_THUMB_JPEG_BYTES).contains(&len)
            && matches!(compression, Some(6 | 7))
        {
            candidates.push((off, len));
        }

        if let Some(next_ifd) = read_file_u32(&mut file, &header, table_start + table_bytes, le)
            && next_ifd != 0
        {
            stack.push(next_ifd as usize);
        }
    }

    if candidates.is_empty() {
        return None;
    }
    // Prefer the smallest candidate >= 8 KB (fast camera thumbnail without paying to decode
    // a 20 MP embedded JPEG when a compact 160–640 px preview is available).
    candidates.sort_by_key(|&(_, len)| len);
    let ordered: Vec<(usize, usize)> = candidates
        .iter()
        .copied()
        .filter(|&(_, len)| len >= 8 * 1024)
        .chain(candidates.iter().copied().filter(|&(_, len)| len < 8 * 1024))
        .collect();

    for (off, len) in ordered {
        if let Some(bytes) = read_jpeg_at(&mut file, file_len, off, len) {
            return Some(FastEmbeddedJpeg { bytes, orientation });
        }
    }
    None
}

fn read_jpeg_at(file: &mut File, file_len: usize, offset: usize, len: usize) -> Option<Vec<u8>> {
    if !(MIN_THUMB_JPEG_BYTES..=MAX_THUMB_JPEG_BYTES).contains(&len) {
        return None;
    }
    let end = offset.checked_add(len)?;
    if end > file_len {
        return None;
    }
    let mut magic = [0u8; 3];
    file.seek(SeekFrom::Start(offset as u64)).ok()?;
    file.read_exact(&mut magic).ok()?;
    if magic != [0xFF, 0xD8, 0xFF] {
        return None;
    }
    let mut buf = vec![0u8; len];
    buf[0..3].copy_from_slice(&magic);
    file.read_exact(&mut buf[3..]).ok()?;
    Some(buf)
}

fn read_orientation_from_bytes(bytes: &[u8]) -> Option<u16> {
    let mut cursor = std::io::Cursor::new(bytes);
    exif::Reader::new()
        .read_from_container(&mut cursor)
        .ok()
        .and_then(|ex| {
            ex.get_field(exif::Tag::Orientation, exif::In::PRIMARY)
                .and_then(|f| f.value.get_uint(0))
        })
        .map(|v| v as u16)
}

fn read_file_exact(file: &mut File, header: &[u8], offset: usize, out: &mut [u8]) -> bool {
    if let Some(end) = offset.checked_add(out.len())
        && end <= header.len()
    {
        out.copy_from_slice(&header[offset..end]);
        return true;
    }
    file.seek(SeekFrom::Start(offset as u64)).is_ok() && file.read_exact(out).is_ok()
}

fn read_file_u16(file: &mut File, header: &[u8], offset: usize, le: bool) -> Option<u16> {
    let mut b = [0u8; 2];
    read_file_exact(file, header, offset, &mut b).then(|| u16_at(&b, 0, le))
}

fn read_file_u32(file: &mut File, header: &[u8], offset: usize, le: bool) -> Option<u32> {
    let mut b = [0u8; 4];
    read_file_exact(file, header, offset, &mut b).then(|| u32_at(&b, 0, le))
}

fn read_u32(buf: &[u8], off: usize, le: bool) -> Option<u32> {
    let end = off.checked_add(4)?;
    (end <= buf.len()).then(|| u32_at(&buf[off..end], 0, le))
}

fn u16_at(buf: &[u8], off: usize, le: bool) -> u16 {
    let pair = [buf[off], buf[off + 1]];
    if le {
        u16::from_le_bytes(pair)
    } else {
        u16::from_be_bytes(pair)
    }
}

fn u32_at(buf: &[u8], off: usize, le: bool) -> u32 {
    let quad = [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]];
    if le {
        u32::from_le_bytes(quad)
    } else {
        u32::from_be_bytes(quad)
    }
}
