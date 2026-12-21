//! Optional single-GPU backend. Geometry and the quadrature decision for
//! every image are fixed for a sweep. Only sparse CPU exceptions, rules and
//! RHS vectors cross the bus per frequency. The matrix stays on device.
use super::*;
use cudarc::cusolver::{sys::*, DnHandle, DnParams};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, DevicePtrMut, DeviceRepr, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions, Ptx};

fn gpu(e: impl std::fmt::Debug) -> BemError {
    BemError::Cuda(format!("{e:?}"))
}

fn compile() -> Result<Ptx, BemError> {
    compile_ptx_with_opts(
        include_str!("assemble.cu"),
        CompileOptions {
            fmad: Some(false),
            ..Default::default()
        },
    )
    .map_err(gpu)
}

/// One CUDA context, compiled kernels and cuSOLVER handle per worker.
/// Construct once and reuse for successive, possibly unrelated meshes.
pub struct CudaSolver {
    handle: DnHandle,
    params: DnParams,
    assemble: CudaFunction,
    patch: CudaFunction,
}

/// GPU resources bound to one prepared mesh, reused across frequencies.
pub struct CudaProblem<'a> {
    solver: &'a mut CudaSolver,
    prep: &'a PreparedProblem,
    panels: CudaSlice<[f64; 6]>,
    images: CudaSlice<V3>,
    rules: CudaSlice<u8>,
    indices: CudaSlice<u32>,
    near: Vec<Vec<usize>>,
}

impl CudaSolver {
    /// Model name reported by the driver, for recording benchmark conditions.
    pub fn device_name(&self) -> Result<String, BemError> {
        self.handle.stream().context().name().map_err(gpu)
    }

    /// Select a visible CUDA device by zero-based ordinal. Fails explicitly
    /// when CUDA is unavailable. Requires NVIDIA driver, NVRTC and cuSOLVER.
    pub fn new(device: usize) -> Result<Self, BemError> {
        // SAFETY: probe the same trusted CUDA libraries cudarc dynamically
        // loads. Its default loader panics if a library is absent.
        unsafe {
            if !cudarc::driver::sys::is_culib_present() {
                return Err(BemError::Cuda("NVIDIA driver library unavailable".into()));
            }
            if !cudarc::nvrtc::sys::is_culib_present() || !cudarc::cusolver::sys::is_culib_present()
            {
                return Err(BemError::Cuda("NVRTC and cuSOLVER are required".into()));
            }
        }
        let ctx = CudaContext::new(device).map_err(gpu)?;
        let module = ctx.load_module(compile()?).map_err(gpu)?;
        Ok(Self {
            handle: DnHandle::new(ctx.default_stream()).map_err(gpu)?,
            params: DnParams::new(
                cusolverDnFunction_t::CUSOLVERDN_GETRF,
                cusolverAlgMode_t::CUSOLVER_ALG_0,
            )
            .map_err(gpu)?,
            assemble: module.load_function("assemble").map_err(gpu)?,
            patch: module.load_function("patch").map_err(gpu)?,
        })
    }

    /// Upload one mesh and classify its pairs once. The explicit CPU
    /// even/odd block decomposition is unsupported on this backend.
    pub fn prepare<'a>(
        &'a mut self,
        prep: &'a PreparedProblem,
    ) -> Result<CudaProblem<'a>, BemError> {
        if prep.x_parity {
            return Err(BemError::Cuda("X parity blocks are unsupported".into()));
        }
        let n = prep.num_unknowns();
        // CUDA grid.y and the column-major u32 indices have this limit.
        if n > 65535 {
            return Err(BemError::Cuda("at most 65535 unknowns supported".into()));
        }
        let (rules, near) = classify(prep);
        let indices: Vec<u32> = near
            .iter()
            .enumerate()
            .flat_map(|(j, rows)| rows.iter().map(move |&i| (j * n + i) as u32))
            .collect();
        let panels: Vec<_> = prep.elements.iter().map(panel).collect();
        let s = self.handle.stream();
        let panels = s.clone_htod(&panels).map_err(gpu)?;
        let images = s.clone_htod(&prep.reflections).map_err(gpu)?;
        let rules = s.clone_htod(&rules).map_err(gpu)?;
        let indices = s.clone_htod(&indices).map_err(gpu)?;
        s.synchronize().map_err(gpu)?;
        Ok(CudaProblem {
            solver: self,
            prep,
            panels,
            images,
            rules,
            indices,
            near,
        })
    }
}

fn panel(e: &Element) -> [f64; 6] {
    [e.c[0], e.c[1], e.c[2], e.n[0], e.n[1], e.n[2]]
}

// Bits 0..3 select the far rule per image. Reserve 255 for entries
// containing a self or adaptive term. Evaluate those whole entries in
// Rust, preserving reflection order and rounding only once for f32.
fn classify(prep: &PreparedProblem) -> (Vec<u8>, Vec<Vec<usize>>) {
    let n = prep.num_unknowns();
    let q = &prep.options.quadrature;
    let mut rules = vec![0; n * n];
    let near = rules
        .par_chunks_mut(n)
        .enumerate()
        .map(|(j, col)| {
            let el = &prep.elements[j];
            let mut near = Vec::new();
            for (i, mask) in col.iter_mut().enumerate() {
                for (ri, &image) in prep.reflections.iter().enumerate() {
                    let ratio = dist(mul(prep.centroids[i], image), el.c) / el.h;
                    if (i == j && ri == 0) || ratio < q.near_ratio {
                        *mask = 255;
                        near.push(i);
                        break;
                    }
                    if ratio >= q.far_ratio {
                        *mask |= 1 << ri;
                    }
                }
            }
            near
        })
        .collect();
    (rules, near)
}

struct Rules {
    points: Vec<[f64; 4]>,
    spans: Vec<[u32; 3]>,
}

fn pack(prep: &PreparedProblem, k: f64, osc: &[Vec<(V3, f64)>]) -> Rules {
    let mut points = Vec::new();
    let mut spans = Vec::new();
    let point = |&([x, y, z], w): &(V3, f64)| [x, y, z, w];
    // At most 65535 * (48 * 48 + 3) points, fits u32 offsets.
    for (el, high) in prep.elements.iter().zip(osc) {
        let start = points.len() as u32;
        if high.is_empty() && k * el.h <= prep.options.quadrature.max_kh_far {
            points.extend(el.q3.iter().map(point));
        }
        let mid = points.len() as u32;
        let long = if high.is_empty() {
            &el.q7[..]
        } else {
            &high[..]
        };
        points.extend(long.iter().map(point));
        spans.push([start, mid, points.len() as u32]);
    }
    Rules { points, spans }
}

fn patches(
    prep: &PreparedProblem,
    near: &[Vec<usize>],
    k: f64,
    alpha: C,
    osc: &[Vec<(V3, f64)>],
) -> Vec<[f64; 2]> {
    near.par_iter()
        .enumerate()
        .flat_map_iter(|(j, rows)| {
            let entry = matrix_column(prep, k, alpha, osc, j);
            rows.iter().map(move |&i| <[f64; 2]>::encode(entry(i)))
        })
        .collect()
}

trait Pair: DeviceRepr + Copy {
    const TYPE: cudaDataType;
    fn encode(c: C) -> Self;
    fn decode(self) -> C;
}
impl Pair for [f64; 2] {
    const TYPE: cudaDataType = cudaDataType::CUDA_C_64F;
    fn encode(c: C) -> Self {
        [c.re, c.im]
    }
    fn decode(self) -> C {
        C::new(self[0], self[1])
    }
}
impl Pair for [f32; 2] {
    const TYPE: cudaDataType = cudaDataType::CUDA_C_32F;
    fn encode(c: C) -> Self {
        [c.re as f32, c.im as f32]
    }
    fn decode(self) -> C {
        C::new(self[0] as f64, self[1] as f64)
    }
}

impl CudaProblem<'_> {
    /// Solve one frequency with the prepared problem's default velocities.
    pub fn solve(&mut self, hz: f64) -> Result<FrequencyResult, BemError> {
        Ok(self
            .solve_multi(hz, &[self.prep.element_velocities()])?
            .remove(0))
    }

    /// Share one matrix and pivoted LU across all drives at this frequency.
    pub fn solve_multi(
        &mut self,
        hz: f64,
        drives: &[&[C]],
    ) -> Result<Vec<FrequencyResult>, BemError> {
        solve_with(
            self.prep,
            hz,
            drives,
            |k, alpha, qs, osc, timings| match self.prep.options.precision {
                Precision::F64 => self.solve_typed::<[f64; 2]>(k, alpha, qs, osc, timings),
                Precision::F32 => self.solve_typed::<[f32; 2]>(k, alpha, qs, osc, timings),
            },
        )
    }

    fn assemble<T: Pair>(
        &self,
        k: f64,
        alpha: C,
        osc: &[Vec<(V3, f64)>],
    ) -> Result<CudaSlice<T>, BemError> {
        let s = self.solver.handle.stream();
        let n = self.prep.num_unknowns() as u32;
        let copies = self.images.len() as u32;
        let single = i32::from(T::TYPE == cudaDataType::CUDA_C_32F);
        let packed = pack(self.prep, k, osc);
        let points = s.clone_htod(&packed.points).map_err(gpu)?;
        let spans = s.clone_htod(&packed.spans).map_err(gpu)?;
        let config = LaunchConfig {
            grid_dim: (n.div_ceil(128), n, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: n is bounded in prepare. Each regular entry is written
        // once here. The remaining entries are initialized by patch below
        // on the same stream before any matrix read. Pair matches float2
        // or double2, and all packed arrays use contiguous scalar layouts.
        let mut a = unsafe { s.alloc::<T>((n * n) as usize) }.map_err(gpu)?;
        let mut launch = s.launch_builder(&self.solver.assemble);
        launch
            .arg(&mut a)
            .arg(&self.panels)
            .arg(&self.rules)
            .arg(&points)
            .arg(&spans)
            .arg(&self.images)
            .arg(&n)
            .arg(&copies)
            .arg(&k)
            .arg(&alpha.im)
            .arg(&single);
        unsafe { launch.launch(config) }.map_err(gpu)?;
        // Overlap adaptive integration with the regular GPU launch.
        let values = patches(self.prep, &self.near, k, alpha, osc);
        let count = self.indices.len() as u32;
        assert_eq!(values.len(), self.indices.len());
        let values = s.clone_htod(&values).map_err(gpu)?;
        let mut patch = s.launch_builder(&self.solver.patch);
        patch
            .arg(&mut a)
            .arg(&self.indices)
            .arg(&values)
            .arg(&count)
            .arg(&single);
        // SAFETY: indices and values follow the same unique column/row order.
        unsafe { patch.launch(LaunchConfig::for_num_elems(count)) }.map_err(gpu)?;
        s.synchronize().map_err(gpu)?;
        Ok(a)
    }

    fn solve_typed<T: Pair>(
        &self,
        k: f64,
        alpha: C,
        qs: &[Vec<C>],
        osc: &[Vec<(V3, f64)>],
        timings: &mut Timings,
    ) -> Result<Solutions, BemError> {
        let t = Instant::now();
        let mut a = self.assemble::<T>(k, alpha, osc)?;
        timings.assembly_s = t.elapsed().as_secs_f64();
        let n = self.prep.num_unknowns();
        let mut rhs = Vec::with_capacity(qs.len() * n);
        let mut per = Vec::new();
        for q in qs {
            let t = Instant::now();
            rhs.extend(
                assemble_rhs(self.prep, k, alpha, q, osc)
                    .into_iter()
                    .map(T::encode),
            );
            per.push((t.elapsed().as_secs_f64(), 0.0));
        }
        let t = Instant::now();
        let s = self.solver.handle.stream();
        let mut b = s.clone_htod(&rhs).map_err(gpu)?;
        let mut piv = s.alloc_zeros::<i64>(n).map_err(gpu)?;
        let mut info = s.alloc_zeros::<i32>(1).map_err(gpu)?;
        let handle = self.solver.handle.cu();
        let params = self.solver.params.cu();
        let dim = n as i64;
        let ty = T::TYPE;
        let (a_ptr, _a) = a.device_ptr_mut(s);
        let (p_ptr, _p) = piv.device_ptr_mut(s);
        let (b_ptr, _b) = b.device_ptr_mut(s);
        let mut device_bytes = 0;
        let mut host_bytes = 0;
        // SAFETY: all pointers belong to this handle's stream. The matrix
        // is n by n, B is n by nrhs, column-major with leading dimension n.
        // Xgetrf returns sizes in bytes and uses 64-bit pivot indices.
        unsafe {
            cusolverDnXgetrf_bufferSize(
                handle,
                params,
                dim,
                dim,
                ty,
                a_ptr as _,
                dim,
                ty,
                &mut device_bytes,
                &mut host_bytes,
            )
        }
        .result()
        .map_err(gpu)?;
        let mut host = vec![0u8; host_bytes];
        // SAFETY: cuSOLVER only uses this as opaque scratch space.
        let mut work = unsafe { s.alloc::<u8>(device_bytes.max(1)) }.map_err(gpu)?;
        {
            let (work_ptr, _work) = work.device_ptr_mut(s);
            let (status, _status) = info.device_ptr_mut(s);
            unsafe {
                cusolverDnXgetrf(
                    handle,
                    params,
                    dim,
                    dim,
                    ty,
                    a_ptr as _,
                    dim,
                    p_ptr as _,
                    ty,
                    work_ptr as _,
                    device_bytes,
                    if host.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        host.as_mut_ptr().cast()
                    },
                    host_bytes,
                    status as _,
                )
            }
            .result()
            .map_err(gpu)?;
        }
        check_info(s.clone_dtoh(&info).map_err(gpu)?[0], "getrf")?;
        timings.lu_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        {
            let (status, _status) = info.device_ptr_mut(s);
            // SAFETY: A and pivots came from the successful factorization
            // above. B contains one complete column for every drive.
            unsafe {
                cusolverDnXgetrs(
                    handle,
                    params,
                    cublasOperation_t::CUBLAS_OP_N,
                    dim,
                    qs.len() as i64,
                    ty,
                    a_ptr as _,
                    dim,
                    p_ptr as _,
                    ty,
                    b_ptr as _,
                    dim,
                    status as _,
                )
            }
            .result()
            .map_err(gpu)?;
        }
        drop(_b);
        check_info(s.clone_dtoh(&info).map_err(gpu)?[0], "getrs")?;
        let result = s.clone_dtoh(&b).map_err(gpu)?;
        let ps = result
            .chunks_exact(n)
            .map(|p| p.iter().copied().map(T::decode).collect())
            .collect();
        let elapsed = t.elapsed().as_secs_f64() / qs.len() as f64;
        for entry in &mut per {
            entry.1 = elapsed;
        }
        Ok((ps, per))
    }
}

fn check_info(code: i32, phase: &str) -> Result<(), BemError> {
    match code {
        0 => Ok(()),
        i if i > 0 => Err(BemError::Cuda(format!("{phase}: singular pivot {i}"))),
        i => Err(BemError::Cuda(format!("{phase}: invalid argument {}", -i))),
    }
}

#[cfg(test)]
#[path = "cuda_tests.rs"]
mod tests;
