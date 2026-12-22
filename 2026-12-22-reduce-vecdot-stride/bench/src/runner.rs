//! Measurement loop, CSV writers and the dtype-specialized benchmark runners.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use rstsr::prelude::*;

use crate::spec::*;

#[cfg(feature = "cuda")]
pub type Dev = rt::cuda::DeviceCuda;
#[cfg(not(feature = "cuda"))]
pub type Dev = rt::hip::DeviceHip;

#[cfg(feature = "cuda")]
pub const BACKEND: &str = "cuda";
#[cfg(not(feature = "cuda"))]
pub const BACKEND: &str = "hip";

pub fn is_available() -> bool {
    #[cfg(feature = "cuda")]
    {
        rt::cuda::is_available()
    }
    #[cfg(not(feature = "cuda"))]
    {
        rt::hip::is_available()
    }
}

pub const CSV_HEADER: &str =
    "trial,lib,case,op,dtype,shape/layout,impl,median_us,min_us,ideal_bytes,actual_bytes,err";

#[derive(Clone, Debug)]
pub struct Cfg {
    pub time: f64,
    pub repeat: usize,
    pub trials: usize,
    pub warmup: usize,
    pub max_iter: usize,
    pub dtypes: Vec<DType>,
    pub device: usize,
    pub cases_dir: PathBuf,
    pub filter: String,
    pub preflight_min: f64,
    pub checksum_only: bool,
}

impl Cfg {
    fn timing(time: f64, repeat: usize, warmup: usize) -> Cfg {
        Cfg {
            time,
            repeat,
            trials: 1,
            warmup,
            max_iter: 2000,
            dtypes: vec![DType::F64],
            device: 0,
            cases_dir: PathBuf::from("cases"),
            filter: String::new(),
            preflight_min: 0.0,
            checksum_only: false,
        }
    }
}

pub fn selected(cfg: &Cfg, case_id: &str) -> bool {
    if cfg.filter.is_empty() {
        return true;
    }
    cfg.filter
        .split(',')
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .any(|p| p == case_id || case_id.contains(p))
}

// ---------------------------------------------------------------------------
// Timing protocol (identical to bench_py/common.py)
// ---------------------------------------------------------------------------

pub fn measure<F>(dev: &Dev, cfg: &Cfg, mut f: F) -> Result<(f64, f64), String>
where
    F: FnMut() -> Result<(), String>,
{
    for _ in 0..cfg.warmup {
        f()?;
    }
    dev.synchronize();
    let t0 = Instant::now();
    f()?;
    dev.synchronize();
    let one = t0.elapsed().as_secs_f64().max(1e-7);
    let n_iter = ((cfg.time / one) as usize).clamp(1, cfg.max_iter);
    let mut samples = Vec::with_capacity(cfg.repeat);
    for _ in 0..cfg.repeat {
        let t0 = Instant::now();
        for _ in 0..n_iter {
            f()?;
        }
        dev.synchronize();
        samples.push(t0.elapsed().as_secs_f64() / n_iter as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let med = if samples.len() % 2 == 1 {
        samples[samples.len() / 2]
    } else {
        0.5 * (samples[samples.len() / 2 - 1] + samples[samples.len() / 2])
    };
    Ok((med * 1e6, samples[0] * 1e6))
}

pub fn preflight(dev: &Dev, min_gbps: f64) -> Result<f64, String> {
    let n = 256 * 1024 * 1024 / 8;
    let x: Tensor<f64, Dev, IxD> = rt::full((vec![n], 0.5f64, dev));
    let mut y: Tensor<f64, Dev, IxD> = rt::full((vec![n], 0.25f64, dev));
    // sustained ~1 s warm-up so memory/graphics clocks are boosted before scoring
    let burn = Cfg::timing(0.25, 4, 8);
    measure(dev, &burn, || {
        y.assign(&x);
        Ok(())
    })?;
    let cfg = Cfg::timing(0.03, 3, 4);
    let mut last = 0.0;
    for attempt in 0..4 {
        let (us, _) = measure(dev, &cfg, || {
            y.assign(&x);
            Ok(())
        })?;
        let gbps = 2.0 * n as f64 * 8.0 / (us * 1e-6) / 1e9;
        last = gbps;
        eprintln!("# preflight rstsr assign 256MiB/array: {gbps:.0} GB/s (attempt {})", attempt + 1);
        if gbps >= min_gbps {
            // Keep the 2x256 MiB preflight buffers allocated for the process. Releasing
            // them before the measured sections lets the pool hand their blocks out
            // while late preflight writes can still land, corrupting checksum readbacks
            // (reproduced on baseline d5968d02 too). The memory is small relative to
            // device capacity and the timing rows are unaffected.
            std::mem::forget(x);
            std::mem::forget(y);
            return Ok(gbps);
        }
        std::thread::sleep(std::time::Duration::from_secs(3));
    }
    Err(format!("preflight bandwidth {last:.0} GB/s < {min_gbps:.0} GB/s; GPU looks contended"))
}

// ---------------------------------------------------------------------------
// CSV writers
// ---------------------------------------------------------------------------

pub fn sanitize_err(text: &str, limit: usize) -> String {
    let t = text.replace('\n', " ").replace('\r', " ").replace(',', ";").replace('"', "'");
    let t = t.split_whitespace().collect::<Vec<_>>().join(" ");
    if t.chars().count() > limit {
        t.chars().take(limit).collect()
    } else {
        t
    }
}

fn csv_field(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

#[allow(clippy::too_many_arguments)]
pub fn format_row(
    trial: usize,
    lib: &str,
    case: &str,
    op: &str,
    dtype: &str,
    shape_layout: &str,
    imp: &str,
    median_us: Option<f64>,
    min_us: Option<f64>,
    ideal_bytes: u64,
    actual_bytes: u64,
    err: &str,
) -> String {
    let med = match median_us {
        Some(v) => format!("{v:.3}"),
        None => "NaN".to_string(),
    };
    let mn = match min_us {
        Some(v) => format!("{v:.3}"),
        None => "NaN".to_string(),
    };
    let e = sanitize_err(err, 400);
    let fields = [
        trial.to_string(),
        lib.to_string(),
        case.to_string(),
        op.to_string(),
        dtype.to_string(),
        shape_layout.to_string(),
        imp.to_string(),
        med,
        mn,
        ideal_bytes.to_string(),
        actual_bytes.to_string(),
        e,
    ];
    fields.iter().map(|f| csv_field(f)).collect::<Vec<_>>().join(",")
}

pub struct Writer {
    inner: Box<dyn Write>,
}

impl Writer {
    pub fn new(path: &str) -> Result<Writer, String> {
        let inner: Box<dyn Write> = if path == "-" {
            Box::new(std::io::stdout())
        } else {
            Box::new(BufWriter::new(File::create(path).map_err(|e| format!("create {path}: {e}"))?))
        };
        let mut w = Writer { inner };
        w.line(CSV_HEADER)?;
        Ok(w)
    }

    fn line(&mut self, s: &str) -> Result<(), String> {
        writeln!(self.inner, "{s}").map_err(|e| format!("write: {e}"))?;
        self.inner.flush().map_err(|e| format!("flush: {e}"))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn row(
        &mut self,
        trial: usize,
        lib: &str,
        case: &str,
        op: &str,
        dtype: &str,
        shape_layout: &str,
        imp: &str,
        median_us: Option<f64>,
        min_us: Option<f64>,
        ideal_bytes: u64,
        actual_bytes: u64,
        err: &str,
    ) -> Result<(), String> {
        let line = format_row(
            trial,
            lib,
            case,
            op,
            dtype,
            shape_layout,
            imp,
            median_us,
            min_us,
            ideal_bytes,
            actual_bytes,
            err,
        );
        self.line(&line)
    }
}

pub struct CkWriter {
    inner: BufWriter<File>,
}

impl CkWriter {
    pub const HEADER: &'static str = "case,op,dtype,impl,out_shape,checksum,scale,status";

    pub fn new(path: &str) -> Result<CkWriter, String> {
        let f = File::create(path).map_err(|e| format!("create {path}: {e}"))?;
        let mut inner = BufWriter::new(f);
        writeln!(inner, "{}", Self::HEADER).map_err(|e| format!("write: {e}"))?;
        inner.flush().map_err(|e| format!("flush: {e}"))?;
        Ok(CkWriter { inner })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn row_ck(
        &mut self,
        case: &str,
        op: &str,
        dtype: &str,
        imp: &str,
        out_shape: &[usize],
        s: f64,
        scale: f64,
        status: &str,
    ) -> Result<(), String> {
        let sh = out_shape_str(out_shape);
        let st = if status.is_empty() { "ok".to_string() } else { sanitize_err(status, 400) };
        writeln!(self.inner, "{case},{op},{dtype},{imp},{sh},{s:.15e},{scale:.15e},{st}")
            .map_err(|e| format!("write: {e}"))?;
        self.inner.flush().map_err(|e| format!("flush: {e}"))
    }
}

// ---------------------------------------------------------------------------
// Dtype-specialized runners
// ---------------------------------------------------------------------------

macro_rules! dtype_mod {
    ($modname:ident, $ty:ty, $dtype:expr, $itemsize:expr) => {
        pub mod $modname {
            use rstsr::prelude::*;

            use crate::spec::{checksum, data_f64, ReductionCase, RoofCase, VecdotCase, ViewLayout};
            use super::{measure, selected, Cfg, CkWriter, Dev, Writer};

            const ITEMSIZE: usize = $itemsize;

            fn err_str<E: std::fmt::Display>(e: E) -> String {
                format!("{e}")
            }

            fn make_operand(dev: &Dev, shape: &[usize], layout: &ViewLayout) -> Tensor<$ty, Dev, IxD> {
                let bs = layout.base_shape(shape);
                let n: usize = bs.iter().product();
                let data: Vec<$ty> = data_f64(n).into_iter().map(|x| x as $ty).collect();
                let t: Tensor<$ty, Dev, IxD> = rt::asarray((data, dev)).into_shape(bs);
                match layout {
                    ViewLayout::C => t,
                    ViewLayout::F => {
                        let perm: Vec<isize> = (0..shape.len()).rev().map(|x| x as isize).collect();
                        t.into_permute_dims(perm)
                    }
                    ViewLayout::Perm(p) => {
                        let perm: Vec<isize> = p.iter().map(|&x| x as isize).collect();
                        t.into_permute_dims(perm)
                    }
                    ViewLayout::Expand(_) => t.into_broadcast(shape.to_vec()),
                    ViewLayout::Step(ax) => {
                        let ndim = shape.len();
                        let mut idx: Vec<rt::SliceI> = vec![rt::SliceI::new(None, None, None); ndim];
                        idx[*ax] = rt::SliceI::new(None, None, Some(2isize));
                        t.into_slice(idx)
                    }
                }
            }

            fn tensor_to_f64(t: Tensor<$ty, Dev, IxD>) -> Result<Vec<f64>, String> {
                let n = t.layout().size();
                let flat: Tensor<$ty, Dev, IxD> = t.into_shape(vec![n]);
                let v: Vec<$ty> = flat.into_vec_f().map_err(err_str)?;
                Ok(v.into_iter().map(|x| x as f64).collect())
            }

            fn usize_tensor_to_f64(t: Tensor<usize, Dev, IxD>) -> Result<Vec<f64>, String> {
                let n = t.layout().size();
                let flat: Tensor<usize, Dev, IxD> = t.into_shape(vec![n]);
                let v: Vec<usize> = flat.into_vec_f().map_err(err_str)?;
                Ok(v.into_iter().map(|x| x as f64).collect())
            }

            // ------------------------------------------------------------------
            // vecdot
            // ------------------------------------------------------------------

            pub fn run_vecdot(
                dev: &Dev,
                cfg: &Cfg,
                cases: &[VecdotCase],
                w: &mut Writer,
                ck: &mut Option<CkWriter>,
            ) -> Result<(), String> {
                for case in cases {
                    if !selected(cfg, &case.id) {
                        continue;
                    }
                    let a = make_operand(dev, &case.a_shape, &case.a_layout);
                    let b = make_operand(dev, &case.b_shape, &case.b_layout);
                    let axes_a: Vec<isize> = case.a_axes.iter().map(|&x| x as isize).collect();
                    let axes_b: Vec<isize> = case.b_axes.iter().map(|&x| x as isize).collect();
                    let ideal = case.ideal_bytes(ITEMSIZE);
                    let sl = case.shape_layout();

                    let mut base_err = String::new();
                    match rt::vecdot_f(&a, &b, (axes_a.clone(), axes_b.clone())) {
                        Ok(r) => {
                            if r.shape() != case.out_shape.as_slice() {
                                base_err =
                                    format!("shape {:?} != expected {:?}", r.shape(), case.out_shape);
                            }
                        }
                        Err(e) => base_err = err_str(e),
                    }

                    if !cfg.checksum_only {
                        for trial in 0..cfg.trials {
                            let (med, mn, err) = if base_err.is_empty() {
                                let mut f = || -> Result<(), String> {
                                    let r = rt::vecdot_f(&a, &b, (axes_a.clone(), axes_b.clone()))
                                        .map_err(err_str)?;
                                    std::hint::black_box(&r);
                                    Ok(())
                                };
                                match measure(dev, cfg, &mut f) {
                                    Ok((m, n)) => (Some(m), Some(n), String::new()),
                                    Err(e) => (None, None, e),
                                }
                            } else {
                                (None, None, base_err.clone())
                            };
                            w.row(
                                trial, "rstsr", &case.id, "vecdot", $dtype, &sl, "rstsr", med,
                                mn, ideal, ideal, &err,
                            )?;
                        }
                    }

                    if let Some(ckw) = ck.as_mut() {
                        let mut status = base_err.clone();
                        let mut vals: Vec<f64> = Vec::new();
                        let mut shape: Vec<usize> = Vec::new();
                        if status.is_empty() {
                            match rt::vecdot_f(&a, &b, (axes_a.clone(), axes_b.clone())) {
                                Ok(r) => {
                                    shape = r.shape().to_vec();
                                    match tensor_to_f64(r) {
                                        Ok(v) => vals = v,
                                        Err(e) => status = e,
                                    }
                                }
                                Err(e) => status = err_str(e),
                            }
                        }
                        let (s, scale) = checksum(&vals);
                        ckw.row_ck(&case.id, "vecdot", $dtype, "rstsr", &shape, s, scale, &status)?;
                    }
                    drop(a);
                    drop(b);
                }
                Ok(())
            }

            // ------------------------------------------------------------------
            // reductions
            // ------------------------------------------------------------------

            fn reduce_timed(
                op: &str,
                a: &Tensor<$ty, Dev, IxD>,
                axes: &Option<Vec<isize>>,
            ) -> Result<(), String> {
                match op {
                    "sum" => match axes {
                        Some(v) => {
                            let r = rt::sum_axes_f(a, v.clone()).map_err(err_str)?;
                            std::hint::black_box(&r);
                        }
                        None => {
                            let r = rt::sum_all_f(a).map_err(err_str)?;
                            std::hint::black_box(r);
                        }
                    },
                    "mean" => match axes {
                        Some(v) => {
                            let r = rt::mean_axes_f(a, v.clone()).map_err(err_str)?;
                            std::hint::black_box(&r);
                        }
                        None => {
                            let r = rt::mean_all_f(a).map_err(err_str)?;
                            std::hint::black_box(r);
                        }
                    },
                    "var" => match axes {
                        Some(v) => {
                            let r = rt::var_axes_f(a, v.clone()).map_err(err_str)?;
                            std::hint::black_box(&r);
                        }
                        None => {
                            let r = rt::var_all_f(a).map_err(err_str)?;
                            std::hint::black_box(r);
                        }
                    },
                    "max" => match axes {
                        Some(v) => {
                            let r = rt::max_axes_f(a, v.clone()).map_err(err_str)?;
                            std::hint::black_box(&r);
                        }
                        None => {
                            let r = rt::max_all_f(a).map_err(err_str)?;
                            std::hint::black_box(r);
                        }
                    },
                    "argmax" => match axes {
                        Some(v) => {
                            let r = rt::argmax_axes_f(a, v.clone()).map_err(err_str)?;
                            std::hint::black_box(&r);
                        }
                        None => {
                            let r = rt::argmax_all_f(a).map_err(err_str)?;
                            std::hint::black_box(r);
                        }
                    },
                    "count_nonzero" => match axes {
                        Some(v) => {
                            let r = rt::count_nonzero_axes_f(a, v.clone()).map_err(err_str)?;
                            std::hint::black_box(&r);
                        }
                        None => {
                            let r = rt::count_nonzero_all_f(a).map_err(err_str)?;
                            std::hint::black_box(r);
                        }
                    },
                    other => return Err(format!("unknown op {other}")),
                }
                Ok(())
            }

            fn reduce_checksum(
                op: &str,
                a: &Tensor<$ty, Dev, IxD>,
                axes: &Option<Vec<isize>>,
                expected: &[usize],
            ) -> Result<(Vec<usize>, f64, f64, String), String> {
                if axes.is_none() {
                    let val: f64 = match op {
                        "sum" => rt::sum_all_f(a).map_err(err_str)? as f64,
                        "mean" => rt::mean_all_f(a).map_err(err_str)? as f64,
                        "var" => rt::var_all_f(a).map_err(err_str)? as f64,
                        "max" => rt::max_all_f(a).map_err(err_str)? as f64,
                        "argmax" => rt::argmax_all_f(a).map_err(err_str)? as f64,
                        "count_nonzero" => rt::count_nonzero_all_f(a).map_err(err_str)? as f64,
                        other => return Err(format!("unknown op {other}")),
                    };
                    let (s, scale) = checksum(&[val]);
                    return Ok((vec![], s, scale, String::new()));
                }
                let v = axes.as_ref().unwrap();
                let (shape, vals): (Vec<usize>, Vec<f64>) = match op {
                    "sum" | "mean" | "var" | "max" => {
                        let t: Tensor<$ty, Dev, IxD> = match op {
                            "sum" => rt::sum_axes_f(a, v.clone()),
                            "mean" => rt::mean_axes_f(a, v.clone()),
                            "var" => rt::var_axes_f(a, v.clone()),
                            "max" => rt::max_axes_f(a, v.clone()),
                            _ => unreachable!(),
                        }
                        .map_err(err_str)?;
                        (t.shape().to_vec(), tensor_to_f64(t)?)
                    }
                    "argmax" | "count_nonzero" => {
                        let t: Tensor<usize, Dev, IxD> = match op {
                            "argmax" => rt::argmax_axes_f(a, v.clone()),
                            "count_nonzero" => rt::count_nonzero_axes_f(a, v.clone()),
                            _ => unreachable!(),
                        }
                        .map_err(err_str)?;
                        (t.shape().to_vec(), usize_tensor_to_f64(t)?)
                    }
                    other => return Err(format!("unknown op {other}")),
                };
                let status = if shape == expected {
                    String::new()
                } else {
                    format!("shape {:?} != expected {:?}", shape, expected)
                };
                let (s, scale) = checksum(&vals);
                Ok((shape, s, scale, status))
            }

            pub fn run_reduction(
                dev: &Dev,
                cfg: &Cfg,
                layouts: &[ReductionCase],
                ops: &[String],
                w: &mut Writer,
                ck: &mut Option<CkWriter>,
            ) -> Result<(), String> {
                for layout in layouts {
                    if !ops.iter().any(|op| selected(cfg, &format!("{op}_{}", layout.id))) {
                        continue;
                    }
                    let a = make_operand(dev, &layout.shape, &layout.layout);
                    let sl = layout.shape_layout();
                    let expected = layout.out_shape();
                    for op in ops {
                        let cid = format!("{op}_{}", layout.id);
                        if !selected(cfg, &cid) {
                            continue;
                        }
                        let ideal = layout.ideal_bytes(ITEMSIZE, op);
                        let axes: Option<Vec<isize>> =
                            layout.axes.as_ref().map(|v| v.iter().map(|&x| x as isize).collect());

                        let mut base_err = String::new();
                        if let Err(e) = reduce_timed(op, &a, &axes) {
                            base_err = e;
                        }

                        if !cfg.checksum_only {
                            for trial in 0..cfg.trials {
                                let (med, mn, err) = if base_err.is_empty() {
                                    let mut f = || reduce_timed(op, &a, &axes);
                                    match measure(dev, cfg, &mut f) {
                                        Ok((m, n)) => (Some(m), Some(n), String::new()),
                                        Err(e) => (None, None, e),
                                    }
                                } else {
                                    (None, None, base_err.clone())
                                };
                                w.row(
                                    trial, "rstsr", &cid, op, $dtype, &sl, "rstsr", med, mn,
                                    ideal, ideal, &err,
                                )?;
                            }
                        }

                        if let Some(ckw) = ck.as_mut() {
                            let mut status = base_err.clone();
                            let mut shape: Vec<usize> = Vec::new();
                            let mut s = 0.0;
                            let mut scale = 0.0;
                            if status.is_empty() {
                                match reduce_checksum(op, &a, &axes, &expected) {
                                    Ok((sh, ss, sc, st)) => {
                                        shape = sh;
                                        s = ss;
                                        scale = sc;
                                        status = st;
                                    }
                                    Err(e) => status = e,
                                }
                            }
                            ckw.row_ck(&cid, op, $dtype, "rstsr", &shape, s, scale, &status)?;
                        }
                    }
                    drop(a);
                }
                Ok(())
            }

            // ------------------------------------------------------------------
            // roofs
            // ------------------------------------------------------------------

            pub fn run_roofs(
                dev: &Dev,
                cfg: &Cfg,
                cases: &[RoofCase],
                w: &mut Writer,
            ) -> Result<(), String> {
                for case in cases {
                    if !selected(cfg, &case.id) {
                        continue;
                    }
                    let shape = case.shape(ITEMSIZE);
                    let nbytes = case.bytes(ITEMSIZE);
                    let sl = case.shape_layout($dtype);
                    let xs: Tensor<$ty, Dev, IxD> = rt::full((shape.clone(), 0.5 as $ty, dev));
                    let mut ys: Option<Tensor<$ty, Dev, IxD>> = None;
                    let mut zs: Option<Tensor<$ty, Dev, IxD>> = None;
                    if matches!(case.op.as_str(), "copy_inplace" | "add_inplace" | "add_alloc") {
                        ys = Some(rt::full((shape.clone(), 0.25 as $ty, dev)));
                    }
                    if matches!(case.op.as_str(), "copy_inplace" | "add_inplace" | "fill") {
                        zs = Some(rt::full((shape.clone(), 0.0 as $ty, dev)));
                    }
                    for trial in 0..cfg.trials {
                        let res: Result<(f64, f64), String> = match case.op.as_str() {
                            "copy_inplace" => {
                                let y = ys.as_mut().unwrap();
                                measure(dev, cfg, || {
                                    y.assign(&xs);
                                    Ok(())
                                })
                            }
                            "clone" => measure(dev, cfg, || {
                                let r = xs.clone();
                                std::hint::black_box(&r);
                                Ok(())
                            }),
                            "add_inplace" => {
                                let z = zs.as_mut().unwrap();
                                let y = ys.as_ref().unwrap();
                                measure(dev, cfg, || {
                                    rt::add_assign(&mut *z, y);
                                    Ok(())
                                })
                            }
                            "add_alloc" => {
                                let y = ys.as_ref().unwrap();
                                measure(dev, cfg, || {
                                    let r = &xs + y;
                                    std::hint::black_box(&r);
                                    Ok(())
                                })
                            }
                            "fill" => {
                                let z = zs.as_mut().unwrap();
                                measure(dev, cfg, || {
                                    z.fill(0.25 as $ty);
                                    Ok(())
                                })
                            }
                            "read_sum" => measure(dev, cfg, || {
                                let r = rt::sum_axes_f(&xs, vec![1isize]).map_err(err_str)?;
                                std::hint::black_box(&r);
                                Ok(())
                            }),
                            other => Err(format!("unknown roof op {other}")),
                        };
                        match res {
                            Ok((med, mn)) => w.row(
                                trial, "rstsr", &case.id, &case.op, $dtype, &sl, "rstsr", Some(med),
                                Some(mn), nbytes, nbytes, "",
                            )?,
                            Err(e) => w.row(
                                trial, "rstsr", &case.id, &case.op, $dtype, &sl, "rstsr", None, None,
                                nbytes, nbytes, &e,
                            )?,
                        }
                    }
                    drop(xs);
                    drop(ys);
                    drop(zs);
                }
                Ok(())
            }
        }
    };
}

dtype_mod!(d_f64, f64, "f64", 8);
dtype_mod!(d_f32, f32, "f32", 4);
