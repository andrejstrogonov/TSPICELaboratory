pub type Vec3 = [f64; 3];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    pub origin_m: Vec3,
    pub direction: Vec3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Triangle {
    pub vertices: [usize; 3],
}

#[derive(Debug, Clone)]
pub struct TriangleMesh {
    pub vertices_m: Vec<Vec3>,
    pub triangles: Vec<Triangle>,
}

impl TriangleMesh {
    pub fn new(vertices_m: Vec<Vec3>, triangles: Vec<Triangle>) -> Result<Self, String> {
        if vertices_m.is_empty()
            || triangles.is_empty()
            || vertices_m.iter().flatten().any(|value| !value.is_finite())
            || triangles.iter().any(|triangle| {
                triangle
                    .vertices
                    .iter()
                    .any(|index| *index >= vertices_m.len())
                    || triangle.vertices[0] == triangle.vertices[1]
                    || triangle.vertices[1] == triangle.vertices[2]
                    || triangle.vertices[0] == triangle.vertices[2]
            })
        {
            return Err("Некорректная треугольная поверхность для BVH".into());
        }
        for triangle in &triangles {
            let [a, b, c] = triangle.vertices.map(|index| vertices_m[index]);
            if norm(cross(sub(b, a), sub(c, a))) <= f64::MIN_POSITIVE {
                return Err("Сетка содержит вырожденный треугольник".into());
            }
        }
        Ok(Self {
            vertices_m,
            triangles,
        })
    }

    fn triangle_bounds(&self, index: usize) -> Bounds {
        let triangle = self.triangles[index];
        let points = triangle.vertices.map(|vertex| self.vertices_m[vertex]);
        Bounds::from_points(&points)
    }

    fn triangle_centroid(&self, index: usize) -> Vec3 {
        let triangle = self.triangles[index];
        let points = triangle.vertices.map(|vertex| self.vertices_m[vertex]);
        scale(add(add(points[0], points[1]), points[2]), 1.0 / 3.0)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceFlux {
    pub hit_counts: Vec<u64>,
    pub absorbed_counts: Vec<u64>,
    pub escaped_rays: u64,
}

#[derive(Debug, Clone)]
pub struct BvhRayTracer {
    mesh: TriangleMesh,
    nodes: Vec<BvhNode>,
}

#[derive(Debug, Clone)]
struct BvhNode {
    bounds: Bounds,
    kind: NodeKind,
}

#[derive(Debug, Clone)]
enum NodeKind {
    Leaf(Vec<usize>),
    Branch(usize, usize),
}

#[derive(Debug, Clone, Copy)]
struct Bounds {
    min: Vec3,
    max: Vec3,
}

impl Bounds {
    fn from_points(points: &[Vec3]) -> Self {
        let mut bounds = Self {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
        };
        for point in points {
            for axis in 0..3 {
                bounds.min[axis] = bounds.min[axis].min(point[axis]);
                bounds.max[axis] = bounds.max[axis].max(point[axis]);
            }
        }
        bounds
    }

    fn union(self, other: Self) -> Self {
        Self {
            min: std::array::from_fn(|axis| self.min[axis].min(other.min[axis])),
            max: std::array::from_fn(|axis| self.max[axis].max(other.max[axis])),
        }
    }

    fn intersects(self, ray: Ray, maximum_distance: f64) -> bool {
        let mut near = 0.0f64;
        let mut far = maximum_distance;
        for axis in 0..3 {
            if ray.direction[axis].abs() <= f64::EPSILON {
                if ray.origin_m[axis] < self.min[axis] || ray.origin_m[axis] > self.max[axis] {
                    return false;
                }
                continue;
            }
            let inverse = 1.0 / ray.direction[axis];
            let mut first = (self.min[axis] - ray.origin_m[axis]) * inverse;
            let mut second = (self.max[axis] - ray.origin_m[axis]) * inverse;
            if first > second {
                std::mem::swap(&mut first, &mut second);
            }
            near = near.max(first);
            far = far.min(second);
            if near > far {
                return false;
            }
        }
        far >= 0.0
    }
}

impl BvhRayTracer {
    pub fn new(mesh: TriangleMesh) -> Self {
        let mut tracer = Self {
            mesh,
            nodes: Vec::new(),
        };
        let triangles = (0..tracer.mesh.triangles.len()).collect();
        tracer.build_node(triangles);
        tracer
    }

    pub fn trace_rays(
        &self,
        rays: &[Ray],
        sticking_coefficient: f64,
        max_reflections: usize,
        seed: u64,
    ) -> Result<SurfaceFlux, String> {
        if !sticking_coefficient.is_finite()
            || !(0.0..=1.0).contains(&sticking_coefficient)
            || rays.iter().any(|ray| {
                ray.origin_m.iter().any(|value| !value.is_finite())
                    || ray.direction.iter().any(|value| !value.is_finite())
                    || norm(ray.direction) <= f64::MIN_POSITIVE
            })
        {
            return Err("Некорректные лучи или коэффициент прилипания".into());
        }
        let mut random = RandomState(seed.max(1));
        let mut hit_counts = vec![0u64; self.mesh.triangles.len()];
        let mut absorbed_counts = vec![0u64; self.mesh.triangles.len()];
        let mut escaped_rays = 0u64;
        for ray in rays {
            let mut current = Ray {
                origin_m: ray.origin_m,
                direction: normalize(ray.direction),
            };
            let mut absorbed = false;
            for _ in 0..=max_reflections {
                let Some((triangle_index, distance)) = self.closest_hit(current) else {
                    break;
                };
                hit_counts[triangle_index] += 1;
                if random.unit() < sticking_coefficient {
                    absorbed_counts[triangle_index] += 1;
                    absorbed = true;
                    break;
                }
                let triangle = self.mesh.triangles[triangle_index];
                let [a, b, c] = triangle.vertices.map(|index| self.mesh.vertices_m[index]);
                let mut normal = normalize(cross(sub(b, a), sub(c, a)));
                if dot(normal, current.direction) > 0.0 {
                    normal = scale(normal, -1.0);
                }
                let point = add(current.origin_m, scale(current.direction, distance));
                current = Ray {
                    origin_m: add(point, scale(normal, self.ray_epsilon(point))),
                    direction: random.cosine_hemisphere(normal),
                };
            }
            if !absorbed {
                escaped_rays += 1;
            }
        }
        Ok(SurfaceFlux {
            hit_counts,
            absorbed_counts,
            escaped_rays,
        })
    }

    fn build_node(&mut self, mut triangles: Vec<usize>) -> usize {
        let bounds = triangles
            .iter()
            .map(|index| self.mesh.triangle_bounds(*index))
            .reduce(Bounds::union)
            .expect("BVH nodes are only built from non-empty triangle sets");
        let node_index = self.nodes.len();
        self.nodes.push(BvhNode {
            bounds,
            kind: NodeKind::Leaf(Vec::new()),
        });
        if triangles.len() <= 4 {
            self.nodes[node_index].kind = NodeKind::Leaf(triangles);
            return node_index;
        }
        let centroid_bounds = Bounds::from_points(
            &triangles
                .iter()
                .map(|index| self.mesh.triangle_centroid(*index))
                .collect::<Vec<_>>(),
        );
        let axis = (0..3)
            .max_by(|left, right| {
                (centroid_bounds.max[*left] - centroid_bounds.min[*left])
                    .total_cmp(&(centroid_bounds.max[*right] - centroid_bounds.min[*right]))
            })
            .unwrap_or(0);
        triangles.sort_by(|left, right| {
            self.mesh.triangle_centroid(*left)[axis]
                .total_cmp(&self.mesh.triangle_centroid(*right)[axis])
                .then_with(|| left.cmp(right))
        });
        let right_triangles = triangles.split_off(triangles.len() / 2);
        let left = self.build_node(triangles);
        let right = self.build_node(right_triangles);
        self.nodes[node_index].kind = NodeKind::Branch(left, right);
        node_index
    }

    fn closest_hit(&self, ray: Ray) -> Option<(usize, f64)> {
        let mut closest = None;
        let mut stack = vec![0usize];
        while let Some(node_index) = stack.pop() {
            let node = &self.nodes[node_index];
            if !node
                .bounds
                .intersects(ray, closest.map_or(f64::INFINITY, |(_, distance)| distance))
            {
                continue;
            }
            match &node.kind {
                NodeKind::Leaf(triangles) => {
                    for &triangle_index in triangles {
                        if let Some(distance) = intersect_triangle(&self.mesh, ray, triangle_index)
                        {
                            if closest.is_none_or(|(_, previous)| distance < previous) {
                                closest = Some((triangle_index, distance));
                            }
                        }
                    }
                }
                NodeKind::Branch(left, right) => {
                    stack.push(*left);
                    stack.push(*right);
                }
            }
        }
        closest
    }

    fn ray_epsilon(&self, point: Vec3) -> f64 {
        let bounds = self.mesh.vertices_m.iter().copied().fold(
            Bounds {
                min: [f64::INFINITY; 3],
                max: [f64::NEG_INFINITY; 3],
            },
            |bounds, vertex| bounds.union(Bounds::from_points(&[vertex])),
        );
        let extent = (0..3)
            .map(|axis| (bounds.max[axis] - bounds.min[axis]).max(f64::MIN_POSITIVE))
            .fold(0.0f64, f64::max);
        let coordinate_magnitude = point
            .iter()
            .fold(0.0f64, |scale, value| scale.max(value.abs()));
        (extent * 1e-10).max(16.0 * f64::EPSILON * coordinate_magnitude)
    }
}

fn intersect_triangle(mesh: &TriangleMesh, ray: Ray, triangle_index: usize) -> Option<f64> {
    let triangle = mesh.triangles[triangle_index];
    let [a, b, c] = triangle.vertices.map(|index| mesh.vertices_m[index]);
    let edge1 = sub(b, a);
    let edge2 = sub(c, a);
    let p = cross(ray.direction, edge2);
    let determinant = dot(edge1, p);
    if determinant.abs() <= 1e-12 * norm(edge1) * norm(edge2) {
        return None;
    }
    let inverse = 1.0 / determinant;
    let t = sub(ray.origin_m, a);
    let u = dot(t, p) * inverse;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross(t, edge1);
    let v = dot(ray.direction, q) * inverse;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let distance = dot(edge2, q) * inverse;
    (distance > 0.0).then_some(distance)
}

struct RandomState(u64);

impl RandomState {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn cosine_hemisphere(&mut self, normal: Vec3) -> Vec3 {
        let radial = self.unit().sqrt();
        let angle = std::f64::consts::TAU * self.unit();
        let local = [
            radial * angle.cos(),
            radial * angle.sin(),
            (1.0 - radial * radial).sqrt(),
        ];
        let helper = if normal[2].abs() < 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let tangent = normalize(cross(helper, normal));
        let bitangent = cross(normal, tangent);
        normalize(add(
            add(scale(tangent, local[0]), scale(bitangent, local[1])),
            scale(normal, local[2]),
        ))
    }
}

fn add(left: Vec3, right: Vec3) -> Vec3 {
    std::array::from_fn(|axis| left[axis] + right[axis])
}

fn sub(left: Vec3, right: Vec3) -> Vec3 {
    std::array::from_fn(|axis| left[axis] - right[axis])
}

fn scale(vector: Vec3, factor: f64) -> Vec3 {
    std::array::from_fn(|axis| vector[axis] * factor)
}

fn dot(left: Vec3, right: Vec3) -> f64 {
    (0..3).map(|axis| left[axis] * right[axis]).sum()
}

fn cross(left: Vec3, right: Vec3) -> Vec3 {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn norm(vector: Vec3) -> f64 {
    dot(vector, vector).sqrt()
}

fn normalize(vector: Vec3) -> Vec3 {
    scale(vector, 1.0 / norm(vector))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bvh_traces_shadowed_rays_and_respects_sticking_probability() {
        let mesh = TriangleMesh::new(
            vec![
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
                [-1.0, -1.0, 2.0],
                [1.0, -1.0, 2.0],
                [1.0, 1.0, 2.0],
                [-1.0, 1.0, 2.0],
                [-1.0, -1.0, 3.0],
                [1.0, -1.0, 3.0],
                [0.0, 1.0, 3.0],
            ],
            vec![
                Triangle {
                    vertices: [0, 1, 2],
                },
                Triangle {
                    vertices: [0, 2, 3],
                },
                Triangle {
                    vertices: [4, 5, 6],
                },
                Triangle {
                    vertices: [4, 6, 7],
                },
                Triangle {
                    vertices: [8, 9, 10],
                },
            ],
        )
        .unwrap();
        let tracer = BvhRayTracer::new(mesh);
        let rays = vec![
            Ray {
                origin_m: [0.0, 0.0, 0.0],
                direction: [0.0, 0.0, 1.0],
            };
            20
        ];
        let flux = tracer.trace_rays(&rays, 1.0, 2, 42).unwrap();
        assert_eq!(flux.absorbed_counts.iter().sum::<u64>(), 20);
        assert_eq!(flux.hit_counts[0] + flux.hit_counts[1], 20);
        assert_eq!(flux.hit_counts[2..].iter().sum::<u64>(), 0);
        assert_eq!(flux.escaped_rays, 0);
    }
}
