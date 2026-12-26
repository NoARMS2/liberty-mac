//! How much of what's drawn is hidden behind buildings? A measurement only: it changes nothing on
//! screen. LIBERTY_OCCLUSION_COUNT=<seconds> logs a line that often.
//!
//! The solid meshes the camera draws are rasterized on the CPU into a small depth image, and each
//! mesh drawn is then looked up in it twice: by its bounding box (what a culling pass could skip)
//! and by its own triangles (the most any could skip). It takes a good part of a second, so frame
//! times during a run with it on mean nothing.

use std::any::TypeId;

use bevy::pbr::CascadesVisibleEntities;
use bevy::prelude::*;
use bevy::render::mesh::{Indices, VertexAttributeValues};
use bevy::render::primitives::Aabb;
use bevy::render::view::{VisibilitySystems, VisibleEntities};

const W: usize = 640;
const H: usize = 360;
/// Corners nearer than this to the camera's plane aren't projected (metres).
const NEAR: f32 = 0.1;

/// The nearest solid surface at each pixel, as 1 / distance along the view (0: nothing).
struct Depth(Vec<f32>);

/// A clip-space point as pixel x, y and 1 / distance. None at or behind the camera's plane.
fn project(p: Vec4) -> Option<Vec3> {
    (p.w > NEAR).then(|| Vec3::new((p.x / p.w * 0.5 + 0.5) * W as f32, (0.5 - p.y / p.w * 0.5) * H as f32, 1.0 / p.w))
}

impl Depth {
    fn new() -> Depth {
        Depth(vec![0.0; W * H])
    }

    /// Every pixel centre inside a triangle, with 1 / distance there; `f` returns false to stop.
    fn pixels([a, b, c]: [Vec3; 3], mut f: impl FnMut(usize, f32) -> bool) {
        let area = (b - a).truncate().perp_dot((c - a).truncate());
        if area.abs() < 1e-6 {
            return;
        }
        let (lo, hi) = (a.min(b).min(c), a.max(b).max(c));
        if hi.x < 0.0 || hi.y < 0.0 || lo.x >= W as f32 || lo.y >= H as f32 {
            return;
        }
        let (x0, x1) = (lo.x.max(0.0) as usize, (hi.x as usize).min(W - 1));
        let (y0, y1) = (lo.y.max(0.0) as usize, (hi.y as usize).min(H - 1));
        for y in y0..=y1 {
            for x in x0..=x1 {
                let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let u = (b.truncate() - p).perp_dot(c.truncate() - p) / area;
                let v = (c.truncate() - p).perp_dot(a.truncate() - p) / area;
                let w = 1.0 - u - v;
                if u >= 0.0 && v >= 0.0 && w >= 0.0 && !f(y * W + x, a.z * u + b.z * v + c.z * w) {
                    return;
                }
            }
        }
    }

    fn draw(&mut self, tri: [Vec3; 3]) {
        Self::pixels(tri, |i, near| {
            self.0[i] = self.0[i].max(near);
            true
        });
    }

    /// Is a box (its corners in clip space) behind what's drawn, over every pixel it could touch?
    fn hides_box(&self, corners: [Vec4; 8]) -> bool {
        let (mut lo, mut hi, mut near) = (Vec2::INFINITY, Vec2::NEG_INFINITY, 0.0f32);
        for c in corners {
            let Some(p) = project(c) else { return false };
            (lo, hi, near) = (lo.min(p.truncate()), hi.max(p.truncate()), near.max(p.z));
        }
        // off the picture altogether: not hidden, just not seen (culled some other way)
        if hi.x < 0.0 || hi.y < 0.0 || lo.x >= W as f32 || lo.y >= H as f32 {
            return false;
        }
        let (x0, x1) = (lo.x.max(0.0) as usize, (hi.x as usize).min(W - 1));
        let (y0, y1) = (lo.y.max(0.0) as usize, (hi.y as usize).min(H - 1));
        (y0..=y1).all(|y| self.0[y * W + x0..=y * W + x1].iter().all(|&d| d > near))
    }

    /// Does any pixel of a triangle show? One hundredth of the distance is let through, so a
    /// surface isn't hidden by itself.
    fn shows(&self, tri: [Vec3; 3]) -> bool {
        let mut seen = false;
        Self::pixels(tri, |i, near| {
            seen = near * 1.01 >= self.0[i];
            !seen
        });
        seen
    }
}

/// A mesh's triangles on the picture. The bool: one reaches behind the camera's plane.
fn triangles(mesh: &Mesh, clip: Mat4) -> (Vec<[Vec3; 3]>, bool) {
    let Some(VertexAttributeValues::Float32x3(at)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else { return default() };
    let at: Vec<Option<Vec3>> = at.iter().map(|&p| project(clip * Vec3::from(p).extend(1.0))).collect();
    let corner = |i: usize| at.get(i).copied().flatten();
    let index: Vec<usize> = match mesh.indices() {
        Some(Indices::U16(v)) => v.iter().map(|&i| i as usize).collect(),
        Some(Indices::U32(v)) => v.iter().map(|&i| i as usize).collect(),
        None => (0..at.len()).collect(),
    };
    let mut out = Vec::with_capacity(index.len() / 3);
    let mut cut = false;
    for t in index.chunks_exact(3) {
        match (corner(t[0]), corner(t[1]), corner(t[2])) {
            (Some(a), Some(b), Some(c)) => out.push([a, b, c]),
            _ => cut = true,
        }
    }
    (out, cut)
}

fn count(
    time: Res<Time>,
    every: Res<Every>,
    mut next: Local<f32>,
    cam: Query<(&Camera, &GlobalTransform, &VisibleEntities), With<Camera3d>>,
    drawn: Query<(&Mesh3d, &MeshMaterial3d<StandardMaterial>, &GlobalTransform, &Aabb)>,
    lights: Query<&CascadesVisibleEntities>,
    meshes: Res<Assets<Mesh>>,
    materials: Res<Assets<StandardMaterial>>,
) {
    if time.elapsed_secs() < *next {
        return;
    }
    *next = time.elapsed_secs() + every.0;
    let Ok((camera, eye, visible)) = cam.single() else { return };
    let view = camera.clip_from_view() * eye.compute_matrix().inverse();
    let list: Vec<_> = visible
        .get(TypeId::of::<Mesh3d>())
        .iter()
        .filter_map(|&e| drawn.get(e).ok())
        .filter_map(|(mesh, mat, at, aabb)| {
            let solid = materials.get(mat).is_some_and(|m| matches!(m.alpha_mode, AlphaMode::Opaque));
            Some((meshes.get(mesh)?, solid, view * at.compute_matrix(), aabb))
        })
        .collect();

    let mut depth = Depth::new();
    for (mesh, solid, clip, _) in &list {
        if *solid {
            triangles(mesh, *clip).0.into_iter().for_each(|t| depth.draw(t));
        }
    }

    // [all, hidden by their box, hidden by their triangles]: meshes and their vertices
    let (mut n, mut verts) = ([0usize; 3], [0usize; 3]);
    for (mesh, _, clip, aabb) in &list {
        let (c, h) = (Vec3::from(aabb.center), Vec3::from(aabb.half_extents));
        let corners = std::array::from_fn(|i| {
            let side = |bit: usize| if i & bit == 0 { -1.0 } else { 1.0 };
            *clip * (c + h * Vec3::new(side(1), side(2), side(4))).extend(1.0)
        });
        let boxed = depth.hides_box(corners);
        let exact = boxed || {
            let (tris, cut) = triangles(mesh, *clip);
            !cut && !tris.into_iter().any(|t| depth.shows(t))
        };
        for (k, is) in [true, boxed, exact].into_iter().enumerate() {
            if is {
                n[k] += 1;
                verts[k] += mesh.count_vertices();
            }
        }
    }
    let share = |part: usize, all: usize| part as f32 / all.max(1) as f32 * 100.0;
    let p = eye.translation();
    info!(
        "occlusion at {:.0},{:.0},{:.0}: {} meshes drawn, {} vertices; hidden by box {} ({:.0} %), {} vertices ({:.0} %); hidden or too small to show {} ({:.0} %), {} vertices ({:.0} %)",
        p.x, -p.z, p.y, n[0], verts[0], n[1], share(n[1], n[0]), verts[1], share(verts[1], verts[0]), n[2], share(n[2], n[0]), verts[2], share(verts[2], verts[0]),
    );
    for light in &lights {
        for cascades in light.entities.values() {
            let each: Vec<usize> = cascades.iter().map(|c| c.entities.len()).collect();
            info!("shadow cascades: {each:?} meshes");
        }
    }
}

pub struct OcclusionPlugin;

impl Plugin for OcclusionPlugin {
    fn build(&self, app: &mut App) {
        let Some(every) = std::env::var("LIBERTY_OCCLUSION_COUNT").ok().and_then(|v| v.parse::<f32>().ok()) else { return };
        app.insert_resource(Every(every.max(1.0))).add_systems(PostUpdate, count.after(VisibilitySystems::CheckVisibility));
    }
}

#[derive(Resource)]
struct Every(f32);

#[cfg(test)]
mod tests {
    use super::*;

    fn view() -> Mat4 {
        Mat4::perspective_infinite_reverse_rh(std::f32::consts::FRAC_PI_4, W as f32 / H as f32, 0.1)
    }

    fn corners(at: Vec3, half: f32) -> [Vec4; 8] {
        std::array::from_fn(|i| {
            let side = |bit: usize| if i & bit == 0 { -half } else { half };
            view() * (at + Vec3::new(side(1), side(2), side(4))).extend(1.0)
        })
    }

    fn wall(depth: &mut Depth) {
        let mesh = Mesh::from(Rectangle::new(8.0, 8.0));
        let (tris, cut) = triangles(&mesh, view() * Mat4::from_translation(Vec3::new(0.0, 0.0, -20.0)));
        assert!(!cut && tris.len() == 2);
        tris.into_iter().for_each(|t| depth.draw(t));
    }

    #[test]
    fn a_wall_hides_only_what_is_behind_it() {
        let mut depth = Depth::new();
        assert!(!depth.hides_box(corners(Vec3::new(0.0, 0.0, -30.0), 1.0)), "nothing drawn yet");
        wall(&mut depth);
        assert!(depth.hides_box(corners(Vec3::new(0.0, 0.0, -30.0), 1.0)), "behind");
        assert!(!depth.hides_box(corners(Vec3::new(0.0, 0.0, -10.0), 1.0)), "in front");
        assert!(!depth.hides_box(corners(Vec3::new(6.0, 0.0, -30.0), 1.5)), "looking out past its edge");
        assert!(!depth.hides_box(corners(Vec3::new(0.0, 0.0, 0.0), 1.0)), "around the camera");
    }

    #[test]
    fn a_wall_does_not_hide_itself() {
        let mut depth = Depth::new();
        wall(&mut depth);
        let mesh = Mesh::from(Rectangle::new(8.0, 8.0));
        let at = |z: f32| triangles(&mesh, view() * Mat4::from_translation(Vec3::new(0.0, 0.0, z))).0;
        assert!(at(-20.0).into_iter().any(|t| depth.shows(t)));
        let small = Mesh::from(Rectangle::new(2.0, 2.0));
        assert!(!triangles(&small, view() * Mat4::from_translation(Vec3::new(0.0, 0.0, -30.0))).0.into_iter().any(|t| depth.shows(t)));
    }
}
