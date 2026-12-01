//! In-memory capture rows and completed immutable disk shards. Row numbers remain global
//! when independently harvested shards are appended in their canonical order.

use super::wire_err;
use memmap2::Mmap;
use portia_arch::error::V2CompilerError;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::ops::{Deref, Range};
use std::path::Path;
use std::sync::{Arc, Mutex};

#[derive(Debug)]
enum Segment {
    Owned(Vec<Vec<f64>>),
    Mapped {
        file: File,
        bytes: usize,
        cols: usize,
    },
}

/// A collection of row-major matrix segments. Active workers own their rows. Completed
/// workers can replace them with read-only mappings without changing any captured bits.
#[derive(Debug, Default)]
pub struct CaptureRows {
    /// Each pair stores the exclusive ending row followed by the segment.
    segments: Vec<(usize, Segment)>,
    // Bounded windows for random comparisons and sequential output. Row leases keep their own
    // window alive across a nested lookup. Eviction releases the virtual mapping and its RSS.
    windows: Mutex<VecDeque<ReadWindow>>,
}

const WINDOW_BYTES: usize = 1024 * 1024;
const WINDOW_COUNT: usize = 4;

#[derive(Debug)]
struct ReadWindow {
    segment: usize,
    offset: usize,
    mapping: Arc<Mmap>,
}

/// A direct row borrow for active data or a lease on one file window.
pub struct CaptureRow<'a>(RowData<'a>);

enum RowData<'a> {
    Owned(&'a [f64]),
    #[cfg(target_endian = "little")]
    Mapped(Arc<Mmap>, Range<usize>),
    #[cfg(target_endian = "big")]
    Decoded(Vec<f64>),
}

impl<'a> From<&'a [f64]> for CaptureRow<'a> {
    fn from(row: &'a [f64]) -> Self {
        Self(RowData::Owned(row))
    }
}

impl Deref for CaptureRow<'_> {
    type Target = [f64];
    fn deref(&self) -> &[f64] {
        match &self.0 {
            RowData::Owned(row) => row,
            #[cfg(target_endian = "big")]
            RowData::Decoded(data) => data,
            #[cfg(target_endian = "little")]
            RowData::Mapped(mapping, range) => native_row(mapping, range.clone()),
        }
    }
}

#[cfg(target_endian = "little")]
fn native_row(map: &Mmap, range: Range<usize>) -> &[f64] {
    // SAFETY: all maps contain immutable, validated little-endian F64 shards; window offsets
    // are multiples of eight. Slicing first bounds-checks every access. Maps used here exist
    // only on little-endian targets and all IEEE-754 bit patterns are valid.
    let bytes = &map[range];
    unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<f64>(), bytes.len() / 8) }
}

impl CaptureRows {
    pub fn len(&self) -> usize {
        self.segments.last().map_or(0, |(end, _)| *end)
    }

    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    pub fn push(&mut self, row: Vec<f64>) {
        if let Some((end, Segment::Owned(rows))) = self.segments.last_mut() {
            rows.push(row);
            *end += 1;
        } else {
            self.segments
                .push((self.len() + 1, Segment::Owned(vec![row])));
        }
    }

    fn locate(&self, index: usize) -> (usize, usize) {
        let segment = self.segments.partition_point(|(end, _)| *end <= index);
        let base = segment
            .checked_sub(1)
            .map_or(0, |prev| self.segments[prev].0);
        (segment, index - base)
    }

    /// Read a row while keeping at most four 1 MiB windows across all completed segments.
    /// A concurrent reader keeps its current window until the returned lease is dropped.
    pub fn row(&self, index: usize) -> Result<CaptureRow<'_>, V2CompilerError> {
        let (segment, local) = self.locate(index);
        let (_, source) = self
            .segments
            .get(segment)
            .ok_or_else(|| wire_err(format!("capture row {index} outside shard")))?;
        let (file, bytes, stride) = match source {
            Segment::Owned(rows) => return Ok(CaptureRow::from(rows[local].as_slice())),
            Segment::Mapped { file, bytes, cols } => (file, *bytes, cols * size_of::<f64>()),
        };
        let row_offset = local * stride;
        // Round down in bytes, independently of the row width. Keep enough overlap for one
        // straddling row. memmap2 also observes the platform's native allocation granularity.
        let offset = row_offset / WINDOW_BYTES * WINDOW_BYTES;
        let mut windows = self.windows.lock().unwrap_or_else(|err| err.into_inner());
        let mapping = if let Some(window) = windows
            .iter()
            .find(|w| w.segment == segment && w.offset == offset)
        {
            Arc::clone(&window.mapping)
        } else {
            let len = (bytes - offset).min(WINDOW_BYTES.saturating_add(stride - size_of::<f64>()));
            // SAFETY: each completed shard is immutable until every outstanding lease is dropped.
            let map = unsafe {
                memmap2::MmapOptions::new()
                    .offset(offset as u64)
                    .len(len)
                    .map(file)
            }
            .map_err(|err| {
                wire_err(format!(
                    "mapping capture row {index} at byte {offset}: {err}"
                ))
            })?;
            if windows.len() == WINDOW_COUNT {
                windows.pop_front();
            }
            let mapping = Arc::new(map);
            windows.push_back(ReadWindow {
                segment,
                offset,
                mapping: Arc::clone(&mapping),
            });
            mapping
        };
        let start = row_offset - offset;
        #[cfg(target_endian = "little")]
        {
            Ok(CaptureRow(RowData::Mapped(mapping, start..start + stride)))
        }
        #[cfg(target_endian = "big")]
        {
            Ok(CaptureRow(RowData::Decoded(
                mapping[start..start + stride]
                    .chunks_exact(8)
                    .map(|word| f64::from_le_bytes(word.try_into().expect("eight-byte chunk")))
                    .collect(),
            )))
        }
    }

    /// Give equal rows one class number, ordered lexicographically by canonical F64 bits.
    /// The compiler can subsequently compare integers without performing fallible I/O in Ord.
    pub fn lexical_row_classes(&self) -> Result<Vec<usize>, V2CompilerError> {
        use std::cmp::Ordering;
        let bits = |v: &f64| super::canonicalize_zero_f64(*v).to_bits();
        let first = (0..self.len())
            .map(|i| Ok(self.row(i)?.first().map(bits)))
            .collect::<Result<Vec<_>, V2CompilerError>>()?;
        let compare = |a: usize, b: usize| -> Result<Ordering, V2CompilerError> {
            match first[a].cmp(&first[b]) {
                Ordering::Equal => Ok(self
                    .row(a)?
                    .iter()
                    .map(bits)
                    .cmp(self.row(b)?.iter().map(bits))),
                order => Ok(order),
            }
        };
        // Fallible merge sort keeps only indices in memory, even when every first word is equal.
        let mut order: Vec<_> = (0..self.len()).collect();
        let mut merged = Vec::with_capacity(order.len());
        let mut width = 1;
        while width < order.len() {
            for pair in order.chunks(width.saturating_mul(2)) {
                let (mut left, mut right) = pair.split_at(width.min(pair.len()));
                while let (Some(&a), Some(&b)) = (left.first(), right.first()) {
                    if compare(a, b)?.is_le() {
                        merged.push(a);
                        left = &left[1..];
                    } else {
                        merged.push(b);
                        right = &right[1..];
                    }
                }
                merged.extend_from_slice(left);
                merged.extend_from_slice(right);
            }
            std::mem::swap(&mut order, &mut merged);
            merged.clear();
            width = width.saturating_mul(2);
        }
        let mut classes = vec![0; order.len()];
        for pair in order.windows(2) {
            classes[pair[1]] = classes[pair[0]] + usize::from(!compare(pair[0], pair[1])?.is_eq());
        }
        Ok(classes)
    }

    /// Transfer ownership of segments, rebasing their row numbers once.
    pub fn append(&mut self, other: Self) {
        let base = self.len();
        self.segments.extend(
            other
                .segments
                .into_iter()
                .map(|(end, segment)| (base + end, segment)),
        );
    }

    /// Write a new private shard file in row order. The caller owns its directory and publishes
    /// only completed shards. An unsuccessful spill leaves the source rows usable.
    pub fn spill(&mut self, path: &Path) -> Result<(), V2CompilerError> {
        let rows = self.len();
        let cols = if rows == 0 { 0 } else { self.row(0)?.len() };
        let file = File::create_new(path)
            .map_err(|e| wire_err(format!("creating capture shard {}: {e}", path.display())))?;
        let mut writer = BufWriter::with_capacity(256 * 1024, file);
        for idx in 0..rows {
            let row = self.row(idx)?;
            if row.len() != cols || cols == 0 {
                return Err(wire_err(format!(
                    "invalid capture shard {} row {idx} width {} (expected {cols})",
                    path.display(),
                    row.len()
                )));
            }
            for (col, &value) in row.iter().enumerate() {
                if !value.is_finite() {
                    return Err(super::non_finite_err(path, "capture shard", idx, col));
                }
                writer
                    .write_all(&super::canonicalize_zero_f64(value).to_le_bytes())
                    .map_err(|e| {
                        wire_err(format!("writing capture shard {}: {e}", path.display()))
                    })?;
            }
        }
        writer
            .flush()
            .map_err(|e| wire_err(format!("flushing capture shard {}: {e}", path.display())))?;
        drop(writer);
        *self = Self::open(path, rows, cols)?;
        Ok(())
    }

    /// Open a headerless little-endian F64 shard that its owner treats as immutable throughout
    /// the mapping's lifetime. An atomic rename of the path preserves existing mappings.
    pub fn open(path: &Path, rows: usize, cols: usize) -> Result<Self, V2CompilerError> {
        let file = File::open(path)
            .map_err(|e| wire_err(format!("opening capture shard {}: {e}", path.display())))?;
        let len = file
            .metadata()
            .map_err(|e| wire_err(format!("checking capture shard {}: {e}", path.display())))?
            .len();
        let bytes = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(size_of::<f64>()))
            .ok_or_else(|| wire_err("capture shard shape overflow"))?;
        if len != bytes as u64 || (rows > 0 && cols == 0) {
            return Err(wire_err(format!(
                "capture shard {} has {len} bytes for shape [{rows}, {cols}]",
                path.display()
            )));
        }
        if rows == 0 {
            return Ok(Self::default());
        }
        Ok(Self {
            segments: vec![(rows, Segment::Mapped { file, bytes, cols })],
            ..Self::default()
        })
    }
}

impl From<Vec<Vec<f64>>> for CaptureRows {
    fn from(rows: Vec<Vec<f64>>) -> Self {
        if rows.is_empty() {
            Self::default()
        } else {
            Self {
                segments: vec![(rows.len(), Segment::Owned(rows))],
                ..Self::default()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{write_f64_row_matrices_sidecar, write_f64_sidecar_views, SidecarRows};
    use std::collections::BTreeMap;

    #[test]
    fn mapped_shards_preserve_raw_rows_and_canonical_archive_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let original = vec![vec![-0.0, 1.125], vec![0.0, -3.25], vec![1e-130, 11.0]];
        let mut truncated = CaptureRows::from(original[..2].to_vec());
        let path = dir.path().join("one");
        truncated.spill(&path).unwrap();
        assert_eq!(truncated.row(0).unwrap()[0].to_bits(), 0.0_f64.to_bits());
        let mut merged = CaptureRows::default();
        merged.append(CaptureRows::open(&path, 2, 2).unwrap());
        let mut tail = CaptureRows::from(vec![original[2].clone()]);
        tail.spill(&dir.path().join("two")).unwrap();
        merged.append(tail);
        let empty = dir.path().join("empty");
        let mut absent = CaptureRows::default();
        absent.spill(&empty).unwrap();
        merged.append(CaptureRows::open(&empty, 0, 2).unwrap());
        assert_eq!(merged.len(), 3);
        assert_eq!(&*merged.row(2).unwrap(), &original[2]);
        let geometry = vec![vec![100.0]];
        let reference = dir.path().join("reference.safetensors");
        let output = dir.path().join("output.safetensors");
        write_f64_row_matrices_sidecar(
            &reference,
            &BTreeMap::from([
                ("geometry.x".into(), geometry.as_slice()),
                ("activations.22".into(), original.as_slice()),
            ]),
        )
        .unwrap();
        write_f64_sidecar_views(
            &output,
            &BTreeMap::from([
                ("geometry.x".into(), SidecarRows::Geometry(&geometry)),
                ("activations.22".into(), SidecarRows::Capture(&merged)),
            ]),
        )
        .unwrap();
        assert_eq!(
            std::fs::read(reference).unwrap(),
            std::fs::read(output).unwrap()
        );
        assert!(CaptureRows::open(&path, 2, 3).is_err());
        assert!(CaptureRows::open(&empty, usize::MAX, 2).is_err());
        assert!(truncated.spill(&path).is_err());
        assert_eq!(truncated.len(), 2);
    }

    #[test]
    fn reads_across_many_windows_keep_only_the_limit_and_the_outstanding_lease() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sparse");
        let count = WINDOW_COUNT * 3;
        let file = File::create_new(&path).unwrap();
        file.set_len((count * WINDOW_BYTES) as u64).unwrap();
        drop(file);
        let rows = CaptureRows::open(&path, count * WINDOW_BYTES / 8, 1).unwrap();
        let first = rows.row(0).unwrap();
        for window in 1..count {
            assert_eq!(&*rows.row(window * WINDOW_BYTES / 8).unwrap(), &[0.0]);
        }
        assert_eq!(rows.windows.lock().unwrap().len(), WINDOW_COUNT);
        assert_eq!(&*first, &[0.0]);
    }

    #[test]
    fn invalid_shard_rows_fail_without_losing_the_source() {
        let dir = tempfile::tempdir().unwrap();
        for (idx, owned) in [vec![vec![1.], vec![]], vec![vec![]], vec![vec![f64::NAN]]]
            .into_iter()
            .enumerate()
        {
            let mut rows = CaptureRows::from(owned);
            let len = rows.len();
            assert!(rows.spill(&dir.path().join(idx.to_string())).is_err());
            assert_eq!(rows.len(), len);
        }
    }

    #[test]
    fn straddling_rows_and_signed_zero_classes_survive_window_eviction() {
        use std::io::{Seek, SeekFrom};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("seven-cols");
        let stride = 7 * 8;
        let edge = WINDOW_BYTES / stride;
        let count = edge * 7;
        let mut file = File::create_new(&path).unwrap();
        file.set_len((count * stride) as u64).unwrap();
        file.seek(SeekFrom::Start((edge * stride) as u64)).unwrap();
        for v in 1..=7 {
            file.write_all(&(v as f64).to_le_bytes()).unwrap();
        }
        drop(file);
        let rows = CaptureRows::open(&path, count, 7).unwrap();
        let lease = rows.row(edge).unwrap();
        for i in 1..7 {
            rows.row(i * edge).unwrap();
        }
        assert_eq!(&*lease, &[1., 2., 3., 4., 5., 6., 7.]);
        assert!(rows
            .windows
            .lock()
            .unwrap()
            .iter()
            .all(|w| w.offset % WINDOW_BYTES == 0));
        assert!(rows.row(count).is_err());

        let mut small = CaptureRows::from(vec![
            vec![0., 2.],
            vec![-0., 1.],
            vec![0., 1.],
            vec![-3., 0.],
        ]);
        let ranks = small.lexical_row_classes().unwrap();
        assert_eq!(ranks, [1, 0, 0, 2]);
        small.spill(&dir.path().join("classes")).unwrap();
        assert_eq!(small.lexical_row_classes().unwrap(), ranks);
    }
}
