use engine_core::Aabb;

use super::super::{Entry, ResourceKey};
use super::{Error, sum_bytes};

pub(super) const AUTHORED_FLAG: u32 = 1;
pub(super) const MARK_BYTES: usize = 5;

pub(super) type Triangle<'a> = [&'a [u8]; 3];
type Float = fn(&[u8]) -> f32;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Mark {
    pub(super) chart: u8,
    pub(super) fan: bool,
    pub(super) error: f32,
}

impl Mark {
    pub(super) fn read(bytes: &[u8]) -> Result<Self, Error> {
        let flags = bytes[0];
        let error = little_float(&bytes[1..]);
        let chart = flags & 3;
        if chart == 3 || flags & !7 != 0 || !error.is_finite() || error < 0.0 {
            return Err(Error::Invalid("geometry triangle proof marks"));
        }
        Ok(Self::from_validated(bytes))
    }

    fn from_validated(bytes: &[u8]) -> Self {
        let flags = bytes[0];
        Self {
            chart: flags & 3,
            fan: flags & 4 != 0,
            error: little_float(&bytes[1..]),
        }
    }

    pub(super) fn encode(self) -> [u8; MARK_BYTES] {
        let [a, b, c, d] = self.error.to_le_bytes();
        [self.chart | (u8::from(self.fan) << 2), a, b, c, d]
    }

    pub(super) fn children(self) -> usize {
        if self.fan { 3 } else { 1 }
    }
}

/// Owned correspondence for one authenticated page. Proof bytes never reach the GPU.
#[derive(Debug, Default)]
pub(crate) struct GeometryWitness {
    pub(super) data: Option<WitnessData>,
}

#[derive(Debug)]
pub(super) struct WitnessData {
    pub(super) key: ResourceKey,
    pub(super) entry: Entry,
    pub(super) bounds: Aabb,
    pub(super) error: f32,
    pub(super) stride: usize,
    pub(super) vertex_bytes: usize,
    pub(super) records: Vec<u8>,
    pub(super) marks: Vec<u8>,
}

impl GeometryWitness {
    pub(crate) fn retained_bytes(&self) -> u64 {
        self.data.as_ref().map_or(0, |data| {
            // Capacities were checked against the shape during decode.
            (data.records.capacity() as u64)
                .saturating_add(data.marks.capacity() as u64)
                .saturating_add(size_of::<GeometryWitness>() as u64)
        })
    }
}

pub(super) fn witness_memory(records: u64, marks: u64) -> Result<u64, Error> {
    sum_bytes([records, marks, size_of::<GeometryWitness>() as u64])
}

impl WitnessData {
    pub(super) fn triangles(&self) -> impl Iterator<Item = (Triangle<'_>, Mark)> {
        let (vertices, indices) = self.records.split_at(self.vertex_bytes);
        triangles(vertices, indices, self.stride).zip(
            self.marks
                .as_chunks::<MARK_BYTES>()
                .0
                .iter()
                .map(|bytes| Mark::from_validated(bytes)),
        )
    }
}

pub(super) fn triangles<'a>(
    vertices: &'a [u8],
    indices: &'a [u8],
    stride: usize,
) -> impl Iterator<Item = Triangle<'a>> {
    indices.as_chunks::<12>().0.iter().map(move |indices| {
        [0, 4, 8].map(|offset| {
            let word = &indices[offset..offset + 4];
            let index = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            &vertices[index as usize * stride..][..stride]
        })
    })
}

pub(super) fn little_float(word: &[u8]) -> f32 {
    f32::from_le_bytes([word[0], word[1], word[2], word[3]])
}

fn coordinates(record: &[u8], float: Float) -> [f64; 3] {
    [0, 4, 8].map(|offset| f64::from(float(&record[offset..offset + 4])))
}

fn axes(chart: u8) -> (usize, usize) {
    ((chart as usize + 1) % 3, (chart as usize + 2) % 3)
}

fn determinant(a: [f64; 3], b: [f64; 3], c: [f64; 3], chart: u8) -> (f64, f64) {
    let (x, y) = axes(chart);
    let left = (a[x] - c[x]) * (b[y] - c[y]);
    let right = (a[y] - c[y]) * (b[x] - c[x]);
    // Allow for rounding of both differences, products and the subtraction.
    // The inputs are finite f32 values so the products neither underflow nor
    // overflow f64, including at the extremes of the f32 exponent range.
    let margin = (left.abs() + right.abs()) * (8.0 * f64::EPSILON);
    (left - right, margin)
}

pub(super) fn root_chart(triangle: Triangle<'_>, float: Float) -> Result<u8, Error> {
    let [a, b, c] = triangle.map(|record| coordinates(record, float));
    let mut selected = 0;
    let mut best = determinant(a, b, c, selected);
    for chart in 1..3 {
        let candidate = determinant(a, b, c, chart);
        if candidate.0.abs() > best.0.abs() {
            selected = chart;
            best = candidate;
        }
    }
    if best.0.abs() <= best.1 {
        return Err(Error::Invalid("degenerate authored geometry chart"));
    }
    Ok(selected)
}

pub(super) fn check_chart(triangle: Triangle<'_>, chart: u8, float: Float) -> Result<(), Error> {
    let [a, b, c] = triangle.map(|record| coordinates(record, float));
    let (det, margin) = determinant(a, b, c, chart);
    if det.abs() <= margin {
        return Err(Error::Invalid("ill-conditioned authored geometry chart"));
    }
    Ok(())
}

fn oriented_edge<'a>(triangle: Triangle<'a>, a: &[u8], b: &[u8]) -> Option<&'a [u8]> {
    (0..3)
        .find(|&i| triangle[i] == a && triangle[(i + 1) % 3] == b)
        .map(|i| triangle[(i + 2) % 3])
}

pub(super) fn check_correspondence(
    parent: Triangle<'_>,
    chart: u8,
    children: &[Triangle<'_>],
    float: Float,
) -> Result<f64, Error> {
    let [a, b, c] = parent;
    let [a_xyz, b_xyz, c_xyz] = parent.map(|record| coordinates(record, float));
    let (parent_orientation, margin) = determinant(a_xyz, b_xyz, c_xyz, chart);
    if parent_orientation.abs() <= margin {
        return Err(Error::Invalid("ill-conditioned authored geometry chart"));
    }
    let sign = parent_orientation.signum();
    match children {
        [child] if oriented_edge(*child, a, b) == Some(c) => Ok(0.0),
        [ab, bc, ca] => {
            let p = oriented_edge(*ab, a, b).ok_or(Error::Invalid("authored fan edge AB"))?;
            if oriented_edge(*bc, b, c) != Some(p) || oriented_edge(*ca, c, a) != Some(p) {
                return Err(Error::Invalid("authored fan edge or interior vertex"));
            }
            let p_xyz = coordinates(p, float);
            for (start, end) in [(a_xyz, b_xyz), (b_xyz, c_xyz), (c_xyz, a_xyz)] {
                let (orientation, error) = determinant(start, end, p_xyz, chart);
                if orientation * sign <= error {
                    return Err(Error::Invalid("authored fan interior or winding"));
                }
            }
            // The corresponding point shares both chart coordinates with P.
            // Its remaining coordinate is a convex combination of A, B and C.
            let axis = chart as usize;
            let bound = [a_xyz, b_xyz, c_xyz]
                .into_iter()
                .map(|corner| (p_xyz[axis] - corner[axis]).abs())
                .fold(0.0, f64::max);
            Ok(if bound == 0.0 { 0.0 } else { bound.next_up() })
        }
        _ => Err(Error::Invalid("authored triangle correspondence")),
    }
}

pub(super) fn inherited_error(local: f64, descendant: f32) -> Result<f32, Error> {
    if local == 0.0 {
        return Ok(descendant);
    }
    let sum = (local + f64::from(descendant)).next_up();
    let rounded = sum as f32;
    let bound = if f64::from(rounded) < sum {
        rounded.next_up()
    } else {
        rounded
    };
    if !bound.is_finite() {
        return Err(Error::Limit("authored geometry error"));
    }
    Ok(bound)
}
