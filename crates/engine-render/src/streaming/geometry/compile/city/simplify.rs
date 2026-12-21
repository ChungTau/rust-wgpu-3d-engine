//! Exact planar vertex removal. Admission uses bounded integer determinants.

const MAX_RING: usize = 24;
const MAX_SPAN: usize = 128;
const WORDS: usize = 16;
type Record = [i128; WORDS];
type Point = [i128; 2];

pub(super) fn append_proxy(
    records: &[u8],
    stride: usize,
    mut triangles: Vec<[u32; 3]>,
    output: &mut Vec<u32>,
) {
    for _ in 0..4 {
        let Some(reduced) = simplify(records, stride, &triangles) else {
            break;
        };
        triangles = reduced;
    }
    output.extend(triangles.into_iter().flatten());
}

fn simplify(records: &[u8], stride: usize, triangles: &[[u32; 3]]) -> Option<Vec<[u32; 3]>> {
    // A deterministic fixed dyadic grid makes every determinant below exact.
    // A coordinate or attribute outside this grid keeps its existing triangles.
    let read = |id: u32| -> Option<Record> {
        let mut row = [0; WORDS];
        for (value, word) in row
            .iter_mut()
            .zip(records[id as usize * stride..][..stride].as_chunks::<4>().0)
        {
            let scaled = f64::from(f32::from_ne_bytes(*word)) * 4096.0;
            if scaled.abs() > f64::from(1 << 28) || scaled.fract() != 0.0 {
                return None;
            }
            *value = scaled as i128;
        }
        Some(row)
    };

    // Use source triangle order to choose candidate centers, with no dependence
    // on map iteration, and retain the relative order of unaffected triangles.
    let mut adjacent = std::collections::HashMap::<u32, Vec<usize>>::new();
    let mut centers = Vec::new();
    for (face, tri) in triangles.iter().enumerate() {
        for &vertex in tri {
            let uses = adjacent.entry(vertex).or_insert_with(|| {
                centers.push(vertex);
                Vec::new()
            });
            if uses.len() <= MAX_RING {
                uses.push(face);
            }
        }
    }
    let mut consumed = vec![false; triangles.len()];
    let mut replacements = std::collections::HashMap::new();
    for center in centers {
        let faces = &adjacent[&center];
        if !(4..=MAX_RING).contains(&faces.len())
            || faces[faces.len() - 1] - faces[0] > MAX_SPAN
            || faces.iter().any(|&face| consumed[face])
        {
            continue;
        }
        let Some(ring) = ring(center, faces, triangles) else {
            continue;
        };
        let Some(values) = ring.iter().copied().map(read).collect::<Option<Vec<_>>>() else {
            continue;
        };
        let Some(center_value) = read(center) else {
            continue;
        };
        let Some(chart) = Chart::new(&values, center_value) else {
            continue;
        };
        let points: Vec<_> = values.iter().map(|&row| chart.point(row)).collect();
        // Every edge must bound the same convex interior and point in the
        // original winding. Collinear boundary vertices are retained.
        if points.iter().enumerate().any(|(i, &a)| {
            let b = points[(i + 1) % points.len()];
            chart.side(a, b, chart.point(center_value)) <= 0
                || points.iter().any(|&p| chart.side(a, b, p) < 0)
        }) {
            continue;
        }
        let lo = faces[0];
        let hi = faces[faces.len() - 1];
        if (lo..=hi).any(|face| {
            faces.binary_search(&face).is_err() && !disjoint(&chart, &points, triangles[face], read)
        }) {
            continue;
        }
        let Some(proxy) = triangulate(&ring, &points, &chart) else {
            continue;
        };
        for &face in faces {
            consumed[face] = true;
        }
        replacements.insert(lo, proxy);
    }
    if replacements.is_empty() {
        return None;
    }
    let mut output = Vec::with_capacity(triangles.len() - 2 * replacements.len());
    for (face, tri) in triangles.iter().enumerate() {
        if let Some(tris) = replacements.remove(&face) {
            output.extend(tris.as_chunks::<3>().0.iter().copied());
        } else if !consumed[face] {
            output.push(*tri);
        }
    }
    Some(output)
}

fn ring(center: u32, faces: &[usize], triangles: &[[u32; 3]]) -> Option<Vec<u32>> {
    let edges: Vec<_> = faces
        .iter()
        .map(|&face| {
            let tri = triangles[face];
            let slot = tri.iter().position(|&i| i == center)?;
            let a = tri[(slot + 1) % 3];
            let b = tri[(slot + 2) % 3];
            (a != b && a != center && b != center).then_some((a, b))
        })
        .collect::<Option<_>>()?;
    let start = edges.iter().map(|&(a, _)| a).min()?;
    let mut ring = Vec::with_capacity(edges.len());
    let mut current = start;
    for _ in 0..edges.len() {
        if ring.contains(&current) {
            return None;
        }
        ring.push(current);
        let mut outgoing = edges.iter().filter(|&&(a, _)| a == current);
        let next = outgoing.next()?.1;
        if outgoing.next().is_some() {
            return None;
        }
        current = next;
    }
    (current == start).then_some(ring)
}

struct Chart {
    axes: [usize; 2],
    sign: i128,
}

impl Chart {
    fn new(ring: &[Record], p: Record) -> Option<Self> {
        let a = ring[0];
        let b = ring[1];
        for axes in [[0, 1], [1, 2], [2, 0]] {
            let point = |row: Record| axes.map(|i| row[i]);
            let det = orient(point(a), point(b), point(p));
            if det == 0 {
                continue;
            }
            // Barycentric affine equality in every stored component includes
            // the third position component, so this also proves coplanarity.
            if ring.iter().all(|&row| {
                let u = orient(point(row), point(b), point(p));
                let v = orient(point(a), point(row), point(p));
                let w = orient(point(a), point(b), point(row));
                (0..WORDS).all(|i| row[i] * det == a[i] * u + b[i] * v + p[i] * w)
            }) {
                return Some(Self {
                    axes,
                    sign: det.signum(),
                });
            }
        }
        None
    }

    fn point(&self, row: Record) -> Point {
        self.axes.map(|i| row[i])
    }

    fn side(&self, a: Point, b: Point, p: Point) -> i128 {
        self.sign * orient(a, b, p)
    }
}

fn orient(a: Point, b: Point, p: Point) -> i128 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

fn disjoint(
    chart: &Chart,
    ring: &[Point],
    tri: [u32; 3],
    read: impl Fn(u32) -> Option<Record>,
) -> bool {
    let [Some(a), Some(b), Some(c)] = tri.map(read) else {
        return false;
    };
    let tri = [a, b, c].map(|row| chart.point(row));
    (0..ring.len()).any(|i| {
        tri.iter()
            .all(|&p| chart.side(ring[i], ring[(i + 1) % ring.len()], p) <= 0)
    }) || (0..3).any(|i| {
        let a = tri[i];
        let b = tri[(i + 1) % 3];
        let sign = orient(a, b, tri[(i + 2) % 3]).signum();
        sign != 0 && ring.iter().all(|&p| sign * orient(a, b, p) <= 0)
    })
}

fn triangulate(ids: &[u32], points: &[Point], chart: &Chart) -> Option<Vec<u32>> {
    let mut ring: Vec<_> = (0..ids.len()).collect();
    let mut faces = Vec::with_capacity((ids.len() - 2) * 3);
    while ring.len() > 3 {
        // A strict convex ear whose diagonal avoids the other boundary
        // vertices keeps every original boundary edge, including collinear runs.
        let ear = (0..ring.len()).find(|&i| {
            let a = ring[(i + ring.len() - 1) % ring.len()];
            let b = ring[i];
            let c = ring[(i + 1) % ring.len()];
            chart.side(points[a], points[b], points[c]) > 0
                && ring.iter().all(|&p| {
                    p == a || p == b || p == c || chart.side(points[a], points[c], points[p]) > 0
                })
        })?;
        faces.extend([
            ids[ring[(ear + ring.len() - 1) % ring.len()]],
            ids[ring[ear]],
            ids[ring[(ear + 1) % ring.len()]],
        ]);
        ring.remove(ear);
    }
    let [a, b, c] = [ring[0], ring[1], ring[2]];
    if chart.side(points[a], points[b], points[c]) <= 0 {
        return None;
    }
    faces.extend([ids[a], ids[b], ids[c]]);
    Some(faces)
}
