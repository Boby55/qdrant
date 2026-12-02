//! Temporary vectors a graph build scores in place of the segment's own, as
//! `HnswConfig::build_datatype` asks for: a Turbo8 copy or int8 scalar quantization of dense
//! float32 vectors. Both the main graph and the payload blocks are built from them; they are
//! deleted when the build ends, and searches score the segment's own vectors.

use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;

use common::generic_consts::{Random, Sequential};
use common::mmap::AdviceSetting;
use common::types::PointOffsetType;
use log::debug;
use quantization::turboquant::quantization::TurboQuantizer;
use rayon::prelude::*;
use tempfile::TempDir;

use crate::common::operation_error::{OperationError, OperationResult, check_process_stopped};
use crate::data_types::vectors::VectorRef;
use crate::types::{
    Distance, HnswBuildDatatype, QuantizationConfig, ScalarQuantization, ScalarQuantizationConfig,
    ScalarType, VectorStorageDatatype,
};
use crate::vector_storage::multi_dense::appendable_mmap_multi_dense_vector_storage::open_appendable_memmap_vector_storage;
use crate::vector_storage::quantized::quantized_vectors::{
    QuantizedVectors, QuantizedVectorsStorageType,
};
use crate::vector_storage::{
    TurboScoring as _, VectorStorage as _, VectorStorageEnum, VectorStorageRead as _,
};

/// Prefix of the temporary directory next to the index that holds the build vectors.
const DIR_PREFIX: &str = "build_vectors_";

/// Vectors a Turbo8 copy encodes per parallel step before writing them in order.
const COPY_BATCH: usize = 16_384;

/// Vectors a graph build scores in place of the segment's own. Each variant keeps its temporary
/// directory last, so that it is deleted after the vectors in it are closed.
pub(super) enum BuildVectors {
    /// A copy of the vectors in the Turbo8 storage datatype, without quantization.
    Turbo8 {
        storage: VectorStorageEnum,
        _dir: TempDir,
    },
    /// The segment's own vectors with temporary int8 scalar quantization.
    Int8 {
        quantized: Box<QuantizedVectors>,
        _dir: TempDir,
    },
}

impl BuildVectors {
    /// The vectors `build_datatype` asks for to build the graph of `storage`, prepared in a
    /// temporary directory next to `index_path`. `None` to build from the segment's own: unset or
    /// `float32`, a storage with `quantized` vectors, or one that isn't dense float32 or is empty.
    pub fn prepare(
        build_datatype: Option<HnswBuildDatatype>,
        index_path: &Path,
        storage: &VectorStorageEnum,
        quantized: Option<&QuantizedVectors>,
        max_threads: usize,
        stopped: &AtomicBool,
    ) -> OperationResult<Option<Self>> {
        let Some((build_datatype, dim)) = applicable(build_datatype, storage, quantized) else {
            return Ok(None);
        };

        let parent = index_path.parent().unwrap_or(index_path);
        let dir = TempDir::with_prefix_in(DIR_PREFIX, parent)?;
        let build_vectors = match build_datatype {
            HnswBuildDatatype::Float32 => return Ok(None),
            HnswBuildDatatype::Turbo8 => Self::Turbo8 {
                storage: copy_turbo8(storage, dim, dir.path(), max_threads, stopped)?,
                _dir: dir,
            },
            HnswBuildDatatype::Int8 => Self::Int8 {
                quantized: Box::new(QuantizedVectors::create(
                    storage,
                    &scalar_int8(),
                    QuantizedVectorsStorageType::Immutable,
                    dir.path(),
                    max_threads,
                    stopped,
                )?),
                _dir: dir,
            },
        };
        debug!(
            "building the graph of {} {dim}d vectors from build datatype {build_datatype:?}",
            storage.total_vector_count(),
        );
        Ok(Some(build_vectors))
    }

    /// The vector storage and quantized vectors a build scores: these in place of `storage`
    /// and `quantized`, or those if `build_vectors` is `None`. A Turbo8 copy replaces the
    /// quantized vectors too, so that its own vectors are scored.
    pub fn select<'a>(
        build_vectors: Option<&'a Self>,
        storage: &'a VectorStorageEnum,
        quantized: Option<&'a QuantizedVectors>,
    ) -> (&'a VectorStorageEnum, Option<&'a QuantizedVectors>) {
        match build_vectors {
            None => (storage, quantized),
            Some(Self::Turbo8 { storage, _dir: _ }) => (storage, None),
            Some(Self::Int8 { quantized, _dir: _ }) => (storage, Some(quantized.as_ref())),
        }
    }
}

/// What a remote build that falls back needs to build from the build vectors, as a local build
/// would have: it prepares them only then. They go to `slot`, which outlives the builders that
/// borrow them.
#[derive(Clone, Copy)]
#[cfg_attr(
    not(feature = "remote-indexing"),
    expect(dead_code, reason = "only remote builds fall back")
)]
pub(super) struct FallbackBuildVectors<'a> {
    pub slot: &'a OnceLock<BuildVectors>,
    pub build_datatype: Option<HnswBuildDatatype>,
    pub index_path: &'a Path,
    pub vector_storage: &'a VectorStorageEnum,
    pub quantized: Option<&'a QuantizedVectors>,
    pub max_threads: usize,
}

#[cfg_attr(
    not(feature = "remote-indexing"),
    expect(dead_code, reason = "only remote builds fall back")
)]
impl<'a> FallbackBuildVectors<'a> {
    /// The vector storage and quantized vectors to build from, see [`BuildVectors::select`],
    /// with the build vectors prepared in `slot`. `None` if the build datatype doesn't apply.
    pub fn prepare(
        self,
        stopped: &AtomicBool,
    ) -> OperationResult<Option<(&'a VectorStorageEnum, Option<&'a QuantizedVectors>)>> {
        let slot: &'a OnceLock<BuildVectors> = self.slot;
        let build_vectors = match slot.get() {
            Some(build_vectors) => build_vectors,
            None => {
                let Some(build_vectors) = BuildVectors::prepare(
                    self.build_datatype,
                    self.index_path,
                    self.vector_storage,
                    self.quantized,
                    self.max_threads,
                    stopped,
                )?
                else {
                    return Ok(None);
                };
                slot.get_or_init(|| build_vectors)
            }
        };
        Ok(Some(BuildVectors::select(
            Some(build_vectors),
            self.vector_storage,
            self.quantized,
        )))
    }
}

/// The datatype a build of `storage` scores for `build_datatype`, `Turbo8` or `Int8`, and the
/// dimension of the vectors. `None` (logged) to build from the segment's own vectors: see
/// [`BuildVectors::prepare`].
pub(super) fn applicable(
    build_datatype: Option<HnswBuildDatatype>,
    storage: &VectorStorageEnum,
    quantized: Option<&QuantizedVectors>,
) -> Option<(HnswBuildDatatype, usize)> {
    let build_datatype = match build_datatype.unwrap_or_default() {
        HnswBuildDatatype::Float32 => return None,
        build_datatype @ (HnswBuildDatatype::Turbo8 | HnswBuildDatatype::Int8) => build_datatype,
    };
    if quantized.is_some() {
        debug!("build datatype {build_datatype:?} ignored: the vectors are quantized");
        return None;
    }
    if build_datatype == HnswBuildDatatype::Turbo8 && turbo8_scores_slowly(storage.distance()) {
        debug!(
            "build datatype {build_datatype:?} ignored: Turbo8 scores {:?} distances slower \
             than float32",
            storage.distance(),
        );
        return None;
    }
    let Some(dim) = dense_float32_dim(storage) else {
        debug!(
            "build datatype {build_datatype:?} ignored: {:?} storage with {} vectors",
            storage.datatype(),
            storage.total_vector_count(),
        );
        return None;
    };
    Some((build_datatype, dim))
}

/// The dimension of the Turbo8 codes a remote build of `storage` sends for `build_datatype`.
/// Remote indexing encodes Turbo8 only: `int8` goes remote as `turbo8`, where a local `turbo8`
/// build would apply. `None` to send what the build sends without a build datatype.
#[cfg(feature = "remote-indexing")]
pub(super) fn remote_turbo8_dim(
    build_datatype: Option<HnswBuildDatatype>,
    storage: &VectorStorageEnum,
    quantized: Option<&QuantizedVectors>,
) -> Option<usize> {
    let remote = match build_datatype.unwrap_or_default() {
        HnswBuildDatatype::Float32 => return None,
        HnswBuildDatatype::Turbo8 | HnswBuildDatatype::Int8 => HnswBuildDatatype::Turbo8,
    };
    applicable(Some(remote), storage, quantized).map(|(_, dim)| dim)
}

/// Whether Turbo8 scores pairs of `distance` slower than float32 does: for Manhattan it
/// dequantizes both vectors and rotates them back for every score.
fn turbo8_scores_slowly(distance: Distance) -> bool {
    match distance {
        Distance::Manhattan => true,
        Distance::Cosine | Distance::Euclid | Distance::Dot => false,
    }
}

/// The dimension of `storage` if it holds dense float32 vectors, `None` otherwise or if empty.
fn dense_float32_dim(storage: &VectorStorageEnum) -> Option<usize> {
    if storage.total_vector_count() == 0 {
        return None;
    }
    match storage.datatype() {
        VectorStorageDatatype::Float32 => {}
        VectorStorageDatatype::Float16
        | VectorStorageDatatype::Uint8
        | VectorStorageDatatype::Turbo4
        | VectorStorageDatatype::Turbo8
        | VectorStorageDatatype::Turbo16 => return None,
    }
    match storage.get_vector::<Sequential>(0).as_vec_ref() {
        VectorRef::Dense(vector) => Some(vector.len()),
        VectorRef::Sparse(_) | VectorRef::MultiDense(_) => None,
    }
}

/// Scalar int8 quantization over the whole value range, placed as quantization is by default.
fn scalar_int8() -> QuantizationConfig {
    #[expect(deprecated, reason = "`always_ram` must be set, `memory` replaces it")]
    let scalar = ScalarQuantizationConfig {
        r#type: ScalarType::Int8,
        quantile: None,
        always_ram: None,
        memory: None,
    };
    QuantizationConfig::Scalar(ScalarQuantization { scalar })
}

/// Copy the vectors of `source` into a new appendable Turbo8 storage in `dir`. Deleted vectors
/// are copied and deleted too, although a build reads its deleted flags elsewhere. Vectors are
/// encoded on `max_threads` threads, in batches written in key order, with the same bytes as
/// inserting one vector at a time.
fn copy_turbo8(
    source: &VectorStorageEnum,
    dim: usize,
    dir: &Path,
    max_threads: usize,
    stopped: &AtomicBool,
) -> OperationResult<VectorStorageEnum> {
    let mut copy = open_appendable_memmap_vector_storage(
        VectorStorageDatatype::Turbo8,
        dir,
        dim,
        source.distance(),
        AdviceSetting::Global,
        true,
    )?;
    let pool = rayon::ThreadPoolBuilder::new()
        .thread_name(|idx| format!("build-vectors-{idx}"))
        .num_threads(max_threads.max(1))
        .build()?;
    let total = source.total_vector_count();
    for start in (0..total).step_by(COPY_BATCH) {
        check_process_stopped(stopped)?;
        let end = (start + COPY_BATCH).min(total);
        let encoded = {
            let quantizer = turbo_quantizer(&copy)?;
            pool.install(|| {
                (start..end)
                    .into_par_iter()
                    .map_init(
                        || vec![0.0; quantizer.get_padded_dim()],
                        |buffer, key| match source
                            .get_vector::<Random>(key as PointOffsetType)
                            .as_vec_ref()
                        {
                            VectorRef::Dense(dense) => Ok(quantizer.quantize(dense, buffer)),
                            VectorRef::Sparse(_) | VectorRef::MultiDense(_) => Err(
                                OperationError::service_error("Turbo8 copy of a non-dense vector"),
                            ),
                        },
                    )
                    .collect::<OperationResult<Vec<_>>>()
            })?
        };
        for (key, bytes) in (start..end).zip(&encoded) {
            let key = key as PointOffsetType;
            copy.insert_vector_bytes(key, bytes)?;
            if source.is_deleted_vector(key) {
                copy.delete_vector(key)?;
            }
        }
    }
    Ok(copy)
}

/// The quantizer of a dense Turbo appendable storage, which encodes its vectors.
fn turbo_quantizer(storage: &VectorStorageEnum) -> OperationResult<&TurboQuantizer> {
    let VectorStorageEnum::DenseTurboAppendableMemmap(storage) = storage else {
        return Err(OperationError::service_error(
            "Turbo8 copy is not a dense Turbo appendable storage",
        ));
    };
    Ok(storage.quantizer())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use common::mmap::AdviceSetting;
    use tempfile::Builder;

    use super::*;
    use crate::types::{Distance, VectorStorageDatatype};
    use crate::vector_storage::multi_dense::appendable_mmap_multi_dense_vector_storage::open_appendable_memmap_vector_storage;

    #[test]
    fn prepare_ignores_non_float32_storage() {
        let _scope = common::ambient::test_guard();
        let dir = Builder::new().prefix("float16").tempdir().unwrap();
        let mut storage = open_appendable_memmap_vector_storage(
            VectorStorageDatatype::Float16,
            dir.path(),
            4,
            Distance::Dot,
            AdviceSetting::Global,
            true,
        )
        .unwrap();
        for key in 0..3 {
            storage
                .insert_vector(key, VectorRef::from(&[1.0, 2.0, 3.0, 4.0][..]))
                .unwrap();
        }
        let index_path = dir.path().join("index");
        let prepared = BuildVectors::prepare(
            Some(HnswBuildDatatype::Turbo8),
            &index_path,
            &storage,
            None,
            1,
            &AtomicBool::new(false),
        )
        .unwrap();
        assert!(prepared.is_none());
    }

    /// Turbo8 scores Manhattan distances by dequantizing both vectors, far slower than float32:
    /// `turbo8` is ignored there, `int8` is not.
    #[test]
    fn prepare_ignores_turbo8_for_manhattan() {
        let _scope = common::ambient::test_guard();
        let dir = Builder::new().prefix("manhattan").tempdir().unwrap();
        let mut storage = open_appendable_memmap_vector_storage(
            VectorStorageDatatype::Float32,
            &dir.path().join("vectors"),
            4,
            Distance::Manhattan,
            AdviceSetting::Global,
            true,
        )
        .unwrap();
        for key in 0..3 {
            storage
                .insert_vector(key, VectorRef::from(&[1.0, 2.0, 3.0, 4.0][..]))
                .unwrap();
        }
        let index_path = dir.path().join("index");
        let prepare = |build_datatype| {
            BuildVectors::prepare(
                Some(build_datatype),
                &index_path,
                &storage,
                None,
                1,
                &AtomicBool::new(false),
            )
            .unwrap()
        };
        assert!(prepare(HnswBuildDatatype::Turbo8).is_none());
        assert!(prepare(HnswBuildDatatype::Int8).is_some());
    }

    /// Remote builds encode Turbo8 for `turbo8` and `int8`, and float32 is sent where a local
    /// `turbo8` build would not apply: Manhattan.
    #[test]
    #[cfg(feature = "remote-indexing")]
    fn remote_turbo8_skips_manhattan() {
        let _scope = common::ambient::test_guard();
        let dir = Builder::new().prefix("remote_turbo8").tempdir().unwrap();
        let storage = |distance| {
            let mut storage = open_appendable_memmap_vector_storage(
                VectorStorageDatatype::Float32,
                &dir.path().join(format!("{distance:?}")),
                4,
                distance,
                AdviceSetting::Global,
                true,
            )
            .unwrap();
            for key in 0..3 {
                storage
                    .insert_vector(key, VectorRef::from(&[1.0, 2.0, 3.0, 4.0][..]))
                    .unwrap();
            }
            storage
        };
        let (cosine, manhattan) = (storage(Distance::Cosine), storage(Distance::Manhattan));
        let remote =
            |build_datatype, storage| remote_turbo8_dim(Some(build_datatype), storage, None);
        assert_eq!(remote(HnswBuildDatatype::Turbo8, &cosine), Some(4));
        assert_eq!(remote(HnswBuildDatatype::Int8, &cosine), Some(4));
        assert_eq!(remote(HnswBuildDatatype::Float32, &cosine), None);
        assert_eq!(remote(HnswBuildDatatype::Int8, &manhattan), None);
    }
}
