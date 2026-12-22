//! Case specification, layout recipes, byte accounting and shared data.
//!
//! This is the Rust half of the contract with `bench_py/common.py`; the case
//! files in `cases/` are parsed by both harnesses and must produce identical
//! case ids, `shape/layout` strings and byte counts.

use std::fs;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F64,
    F32,
}

impl DType {
    #[allow(dead_code)]
    pub fn parse(s: &str) -> Option<DType> {
        match s.trim() {
            "f64" => Some(DType::F64),
            "f32" => Some(DType::F32),
            _ => None,
        }
    }
    #[allow(dead_code)]
    pub fn name(self) -> &'static str {
        match self {
            DType::F64 => "f64",
            DType::F32 => "f32",
        }
    }
    #[allow(dead_code)]
    pub fn itemsize(self) -> usize {
        match self {
            DType::F64 => 8,
            DType::F32 => 4,
        }
    }
}

fn prod(xs: &[usize]) -> usize {
    xs.iter().product()
}

fn shape_str(shape: &[usize]) -> String {
    shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("x")
}

pub fn out_shape_str(shape: &[usize]) -> String {
    if shape.is_empty() {
        "()".to_string()
    } else {
        shape_str(shape)
    }
}

// ---------------------------------------------------------------------------
// ViewLayout recipes
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum ViewLayout {
    C,
    F,
    Perm(Vec<usize>),
    Expand(usize),
    Step(usize),
}

impl ViewLayout {
    pub fn parse(text: &str) -> Result<ViewLayout, String> {
        let t = text.trim();
        if t == "C" {
            return Ok(ViewLayout::C);
        }
        if t == "F" {
            return Ok(ViewLayout::F);
        }
        if let Some(rest) = t.strip_prefix("perm:") {
            let p = rest
                .split(',')
                .map(|x| x.trim().parse::<usize>().map_err(|e| format!("bad perm {t:?}: {e}")))
                .collect::<Result<Vec<_>, _>>()?;
            return Ok(ViewLayout::Perm(p));
        }
        if let Some(rest) = t.strip_prefix("expand:") {
            return Ok(ViewLayout::Expand(
                rest.trim().parse::<usize>().map_err(|e| format!("bad expand {t:?}: {e}"))?,
            ));
        }
        if let Some(rest) = t.strip_prefix("step:") {
            return Ok(ViewLayout::Step(
                rest.trim().parse::<usize>().map_err(|e| format!("bad step {t:?}: {e}"))?,
            ));
        }
        Err(format!("unknown layout recipe {text:?}"))
    }

    pub fn raw(&self) -> String {
        match self {
            ViewLayout::C => "C".to_string(),
            ViewLayout::F => "F".to_string(),
            ViewLayout::Perm(p) => format!("perm:{}", p.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")),
            ViewLayout::Expand(ax) => format!("expand:{ax}"),
            ViewLayout::Step(ax) => format!("step:{ax}"),
        }
    }

    /// Shape of the C-order base storage that backs a logical view.
    pub fn base_shape(&self, shape: &[usize]) -> Vec<usize> {
        let ndim = shape.len();
        match self {
            ViewLayout::C => shape.to_vec(),
            ViewLayout::F => shape.iter().rev().copied().collect(),
            ViewLayout::Perm(p) => {
                let mut base = vec![0usize; ndim];
                for (k, &ax) in p.iter().enumerate() {
                    base[ax] = shape[k];
                }
                base
            }
            ViewLayout::Expand(ax) => {
                let mut base = shape.to_vec();
                base[*ax] = 1;
                base
            }
            ViewLayout::Step(ax) => {
                let mut base = shape.to_vec();
                base[*ax] *= 2;
                base
            }
        }
    }

    /// Unique base-storage bytes touched by the referenced elements.
    ///
    /// A step-2 view on the fastest axis touches every 32-byte sector of its
    /// base; a step-2 view on any other axis selects whole dense rows that are
    /// disjoint in memory, so only logical elements are touched.
    pub fn unique_bytes(&self, shape: &[usize], itemsize: usize) -> u64 {
        match self {
            ViewLayout::Step(ax) if *ax != shape.len() - 1 => prod(shape) as u64 * itemsize as u64,
            _ => prod(&self.base_shape(shape)) as u64 * itemsize as u64,
        }
    }
}

// ---------------------------------------------------------------------------
// Cases
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct VecdotCase {
    pub id: String,
    pub expr: String,
    pub a_shape: Vec<usize>,
    pub a_layout: ViewLayout,
    pub b_shape: Vec<usize>,
    pub b_layout: ViewLayout,
    pub a_axes: Vec<usize>,
    pub b_axes: Vec<usize>,
    pub out_shape: Vec<usize>,
    pub contract_shape: Vec<usize>,
}

impl VecdotCase {
    fn finalize(mut self) -> Result<VecdotCase, String> {
        let free_a: Vec<usize> = (0..self.a_shape.len()).filter(|i| !self.a_axes.contains(i)).collect();
        let free_b: Vec<usize> = (0..self.b_shape.len()).filter(|i| !self.b_axes.contains(i)).collect();
        if self.a_axes.len() != self.b_axes.len() || self.a_axes.is_empty() {
            return Err(format!("{}: bad contracted axes", self.id));
        }
        for (xa, xb) in self.a_axes.iter().zip(self.b_axes.iter()) {
            if self.a_shape[*xa] != self.b_shape[*xb] {
                return Err(format!("{}: contracted dims {xa} vs {xb} differ", self.id));
            }
        }
        self.contract_shape = self.a_axes.iter().map(|&i| self.a_shape[i]).collect();
        let la = free_a.len();
        let lb = free_b.len();
        let ln = la.max(lb);
        let mut sa = vec![1usize; ln - la];
        sa.extend(free_a.iter().map(|&i| self.a_shape[i]));
        let mut sb = vec![1usize; ln - lb];
        sb.extend(free_b.iter().map(|&i| self.b_shape[i]));
        let mut out = Vec::with_capacity(ln);
        for (x, y) in sa.iter().zip(sb.iter()) {
            if !(*x == *y || *x == 1 || *y == 1) {
                return Err(format!("{}: not broadcastable {sa:?} vs {sb:?}", self.id));
            }
            out.push((*x).max(*y));
        }
        self.out_shape = out;
        Ok(self)
    }

    pub fn out_elems(&self) -> usize {
        prod(&self.out_shape)
    }

    pub fn contract_elems(&self) -> usize {
        prod(&self.contract_shape)
    }

    pub fn prod_elems(&self) -> usize {
        self.out_elems() * self.contract_elems()
    }

    pub fn shape_layout(&self) -> String {
        let ax = format!(
            "{}|{}",
            self.a_axes.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","),
            self.b_axes.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
        );
        format!(
            "a={} {}; b={} {}; ax={}",
            shape_str(&self.a_shape),
            self.a_layout.raw(),
            shape_str(&self.b_shape),
            self.b_layout.raw(),
            ax
        )
    }

    pub fn ideal_bytes(&self, itemsize: usize) -> u64 {
        self.a_layout.unique_bytes(&self.a_shape, itemsize)
            + self.b_layout.unique_bytes(&self.b_shape, itemsize)
            + (self.out_elems() * itemsize) as u64
    }

    pub fn actual_bytes(&self, itemsize: usize, lib: &str) -> u64 {
        let ideal = self.ideal_bytes(itemsize);
        if lib == "torch" {
            ideal + (2 * self.prod_elems() * itemsize) as u64
        } else {
            ideal
        }
    }
}

#[derive(Clone, Debug)]
pub struct ReductionCase {
    pub id: String,
    pub shape: Vec<usize>,
    pub layout: ViewLayout,
    pub axes: Option<Vec<usize>>,
}

impl ReductionCase {
    pub fn is_full(&self) -> bool {
        self.axes.is_none()
    }

    pub fn out_shape(&self) -> Vec<usize> {
        match &self.axes {
            None => vec![],
            Some(ax) => self
                .shape
                .iter()
                .enumerate()
                .filter(|(i, _)| !ax.contains(i))
                .map(|(_, d)| *d)
                .collect(),
        }
    }

    pub fn out_elems(&self) -> usize {
        prod(&self.out_shape())
    }

    pub fn logical_elems(&self) -> usize {
        prod(&self.shape)
    }

    pub fn shape_layout(&self) -> String {
        let ax = match &self.axes {
            None => "all".to_string(),
            Some(v) => v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","),
        };
        format!("in={} {}; ax={}", shape_str(&self.shape), self.layout.raw(), ax)
    }

    pub fn ideal_bytes(&self, itemsize: usize, op: &str) -> u64 {
        let out_item = if op == "argmax" || op == "count_nonzero" { 8 } else { itemsize };
        self.layout.unique_bytes(&self.shape, itemsize) + (self.out_elems() * out_item) as u64
    }

    pub fn actual_bytes(&self, itemsize: usize, op: &str, lib: &str) -> u64 {
        let ideal = self.ideal_bytes(itemsize, op);
        if lib == "torch" && op == "count_nonzero" {
            // ne (bool out) + copy_ (int64 out) + sum (int64 in)
            ideal + 18 * self.logical_elems() as u64
        } else {
            ideal
        }
    }
}

#[derive(Clone, Debug)]
pub struct RoofCase {
    pub id: String,
    pub op: String,
    pub size_mb: usize,
    #[allow(dead_code)]
    pub residency: String,
    pub rows: usize,
}

impl RoofCase {
    pub fn elems(&self, itemsize: usize) -> usize {
        self.size_mb * 1024 * 1024 / itemsize
    }

    pub fn shape(&self, itemsize: usize) -> Vec<usize> {
        let n = self.elems(itemsize);
        if self.op == "read_sum" {
            vec![self.rows, n / self.rows]
        } else {
            vec![n]
        }
    }

    pub fn shape_layout(&self, dtype: &str) -> String {
        format!("n={}MiB {}", self.size_mb, dtype)
    }

    pub fn bytes(&self, itemsize: usize) -> u64 {
        let n = self.elems(itemsize);
        let per = (n * itemsize) as u64;
        match self.op.as_str() {
            "copy_inplace" | "clone" => 2 * per,
            "add_inplace" | "add_alloc" => 3 * per,
            "fill" => per,
            "read_sum" => per + (self.rows * itemsize) as u64,
            other => panic!("unknown roof op {other}"),
        }
    }
}

// ---------------------------------------------------------------------------
// Parsers
// ---------------------------------------------------------------------------

fn lines(path: &Path) -> Result<Vec<String>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(text
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| l.to_string())
        .collect())
}

fn fields(line: &str) -> Vec<&str> {
    line.split('|').map(|x| x.trim()).collect()
}

pub fn parse_vecdot(path: &Path) -> Result<Vec<VecdotCase>, String> {
    let mut cases = Vec::new();
    for ln in lines(path)? {
        let f = fields(&ln);
        if f.len() != 8 {
            return Err(format!("bad vecdot line: {ln}"));
        }
        let case = VecdotCase {
            id: f[0].to_string(),
            expr: f[1].to_string(),
            a_shape: f[2].split(',').map(|x| x.trim().parse::<usize>().unwrap()).collect(),
            a_layout: ViewLayout::parse(f[3])?,
            b_shape: f[4].split(',').map(|x| x.trim().parse::<usize>().unwrap()).collect(),
            b_layout: ViewLayout::parse(f[5])?,
            a_axes: f[6].split(',').map(|x| x.trim().parse::<usize>().unwrap()).collect(),
            b_axes: f[7].split(',').map(|x| x.trim().parse::<usize>().unwrap()).collect(),
            out_shape: vec![],
            contract_shape: vec![],
        };
        cases.push(case.finalize()?);
    }
    Ok(cases)
}

pub fn parse_reduction(path: &Path, ops_path: &Path) -> Result<(Vec<ReductionCase>, Vec<String>), String> {
    let mut cases = Vec::new();
    for ln in lines(path)? {
        let f = fields(&ln);
        if f.len() != 4 {
            return Err(format!("bad reduction layout line: {ln}"));
        }
        let axes = if f[3] == "all" {
            None
        } else {
            Some(f[3].split(',').map(|x| x.trim().parse::<usize>().unwrap()).collect())
        };
        cases.push(ReductionCase {
            id: f[0].to_string(),
            shape: f[1].split(',').map(|x| x.trim().parse::<usize>().unwrap()).collect(),
            layout: ViewLayout::parse(f[2])?,
            axes,
        });
    }
    Ok((cases, lines(ops_path)?))
}

pub fn parse_roofs(path: &Path) -> Result<Vec<RoofCase>, String> {
    let mut cases = Vec::new();
    for ln in lines(path)? {
        let f = fields(&ln);
        if f.len() != 4 {
            return Err(format!("bad roof line: {ln}"));
        }
        cases.push(RoofCase {
            id: f[0].to_string(),
            op: f[1].to_string(),
            size_mb: f[2].parse::<usize>().map_err(|e| format!("bad size: {e}"))?,
            residency: f[3].to_string(),
            rows: 1024,
        });
    }
    Ok(cases)
}

// ---------------------------------------------------------------------------
// Deterministic shared data / checksums (same bits as bench_py/common.py)
// ---------------------------------------------------------------------------

const DATA_MUL: u64 = 2654435761;
const DATA_MOD: u64 = 2147483647; // 2^31 - 1

/// v_i = ((i * 2654435761) mod (2^31-1)) / 2^30 - 1.
pub fn data_f64(n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let h = (i as u64).wrapping_mul(DATA_MUL) % DATA_MOD;
        out.push(h as f64 / (1u64 << 30) as f64 - 1.0);
    }
    out
}

/// Weighted checksum: (sum(v*w), sum(|v|*w)) with w_j = 1 + ((j*M) mod 1000)/1000.
pub fn checksum(vals: &[f64]) -> (f64, f64) {
    let mut s = 0.0f64;
    let mut scale = 0.0f64;
    for (j, v) in vals.iter().enumerate() {
        let w = 1.0 + ((j as u64).wrapping_mul(DATA_MUL) % 1000) as f64 / 1000.0;
        s += *v * w;
        scale += v.abs() * w;
    }
    (s, scale)
}
