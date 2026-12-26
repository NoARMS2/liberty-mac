//! Runs the same made-up falling bodies through `phys` as it was at 4a9d7ac and as it is here, compares
//! every pose bit by bit, and times both. No game files needed: `cargo run --release` in this folder.

use glam::*;
use std::time::Instant;
macro_rules! sim {
    ($m:ident, $p:ident) => {
        mod $m {
            use super::*;
            use $p::artic::*;
            use $p::contact::*;
            pub fn cap(m: f64, r: f64, hl: f64) -> DMat3 {
                let l = 2.0 * hl + 2.0 * r;
                DMat3::from_diagonal(DVec3::new(
                    m * (3.0 * r * r + l * l) / 12.0,
                    m * (3.0 * r * r + l * l) / 12.0,
                    m * r * r / 2.0,
                ))
            }
            pub struct S {
                pub b: Body,
                c: Vec<Collider>,
                t: Vec<Tri>,
                pub contacts: usize,
                pub t_gen: f64,
                pub t_step: f64,
            }
            pub fn new(ntri_side: i32, seed: u64) -> S {
                // (parent, x,y,z anchor in world, half len, radius, mass, hinge)
                // Y up; capsule local Z mapped to world Y (down)
                let d: [(usize, [f64; 3], f64, f64, f64, bool); 17] = [
                    (0, [0.0, 1.0, 0.0], 0.06, 0.12, 15.0, false),
                    (0, [0.0, 1.1, 0.0], 0.05, 0.12, 8.0, false),
                    (1, [0.0, 1.22, 0.0], 0.05, 0.13, 8.0, false),
                    (2, [0.0, 1.35, 0.0], 0.05, 0.13, 8.0, false),
                    (3, [0.0, 1.5, 0.0], 0.02, 0.06, 1.5, false),
                    (4, [0.0, 1.6, 0.0], 0.03, 0.1, 5.0, false),
                    (3, [0.2, 1.45, 0.0], 0.1, 0.05, 2.5, false),
                    (6, [0.2, 1.17, 0.0], 0.09, 0.045, 1.5, true),
                    (7, [0.2, 0.92, 0.0], 0.04, 0.04, 0.6, false),
                    (3, [-0.2, 1.45, 0.0], 0.1, 0.05, 2.5, false),
                    (9, [-0.2, 1.17, 0.0], 0.09, 0.045, 1.5, true),
                    (10, [-0.2, 0.92, 0.0], 0.04, 0.04, 0.6, false),
                    (0, [0.1, 0.9, 0.0], 0.16, 0.08, 8.0, false),
                    (12, [0.1, 0.48, 0.0], 0.16, 0.06, 4.0, true),
                    (0, [-0.1, 0.9, 0.0], 0.16, 0.08, 8.0, false),
                    (14, [-0.1, 0.48, 0.0], 0.16, 0.06, 4.0, true),
                    (13, [0.1, 0.08, 0.0], 0.0, 0.05, 1.0, false),
                ];
                let mut links = vec![];
                let mut cols = vec![];
                let mut poses = vec![];
                for (i, &(p, a, hl, r, m, h)) in d.iter().enumerate() {
                    let up = matches!(i, 0..=5);
                    let len = hl + r * 0.5;
                    let at = DVec3::from(a);
                    let ce = if i == 0 {
                        at
                    } else if up {
                        at + DVec3::Y * len
                    } else {
                        at - DVec3::Y * len
                    };
                    let pose = Pose::new(ce, DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2));
                    let joint = if i == 0 {
                        None
                    } else {
                        let w = Pose::new(at, DQuat::IDENTITY);
                        let pp: Pose = poses[p];
                        Some(JointDef {
                            parent: p,
                            frame_parent: pp.inverse().mul(&w),
                            frame_child: pose.inverse().mul(&w),
                            kind: if h {
                                JointKind::Hinge(0)
                            } else {
                                JointKind::Ball
                            },
                            limits: if h {
                                [Some([-2.2, 0.05]), None, None]
                            } else {
                                [Some([-0.7, 0.7]), Some([-0.5, 0.5]), Some([-0.5, 0.5])]
                            },
                        })
                    };
                    links.push(LinkDef {
                        mass: m,
                        com: DVec3::ZERO,
                        inertia: cap(m, r, hl),
                        joint,
                    });
                    poses.push(pose);
                    let shape = if i == 16 || i == 8 || i == 11 {
                        Shape::Box {
                            half: DVec3::new(0.05, 0.12, 0.04),
                        }
                    } else {
                        Shape::Capsule {
                            radius: r,
                            half_len: hl,
                        }
                    };
                    cols.push(Collider {
                        link: i,
                        local: Pose::IDENTITY,
                        shape,
                        friction: 0.9,
                    });
                }
                let mut b = Body::new(links, DVec3::new(0.0, -9.81, 0.0));
                b.set_from_poses(
                    &poses,
                    DVec3::new(1.0 + (seed % 5) as f64 * 0.4, 0.0, 0.5 * (seed % 3) as f64),
                );
                for i in 1..17 {
                    b.drives[i] = Some(Drive {
                        target: [0.0; 3],
                        stiffness: 60.0,
                        damping: 10.0,
                    });
                }
                let mut t = vec![];
                let g = 28.0 / ntri_side as f64;
                let h = |x: i32, z: i32| 0.03 * ((x * 7 + z * 13) % 5) as f64 / 5.0;
                for x in 0..ntri_side {
                    for z in 0..ntri_side {
                        let p = |x: i32, z: i32| {
                            DVec3::new(-14.0 + x as f64 * g, h(x, z), -14.0 + z as f64 * g)
                        };
                        t.push(Tri::new(p(x, z), p(x, z + 1), p(x + 1, z)));
                        t.push(Tri::new(p(x + 1, z), p(x, z + 1), p(x + 1, z + 1)));
                    }
                }
                S {
                    b,
                    c: cols,
                    t,
                    contacts: 0,
                    t_gen: 0.0,
                    t_step: 0.0,
                }
            }
            impl S {
                pub fn step(&mut self) {
                    let a = Instant::now();
                    let to = generate(&self.b, &self.c, &self.t, &[], DVec3::Y);
                    self.t_gen += a.elapsed().as_secs_f64();
                    self.contacts += to.len();
                    let c: Vec<_> = to.iter().map(|t| t.contact).collect();
                    let a = Instant::now();
                    self.b.step(1.0 / 120.0, &c);
                    self.t_step += a.elapsed().as_secs_f64();
                }
                pub fn state(&self) -> Vec<f64> {
                    self.b
                        .pose
                        .iter()
                        .flat_map(|p| p.pos.to_array().into_iter().chain(p.rot.to_array()))
                        .collect()
                }
            }
        }
    };
}
sim!(old, phys_old);
sim!(new, phys);
fn main() {
    for side in [16, 32, 45] {
        let steps = 360;
        let (mut worst, mut same) = (0.0f64, true);
        let (mut a, mut b, mut c, mut d, mut n, mut nd) = (0.0, 0.0, 0.0, 0.0, 0, 0);
        for seed in 0..15 {
            let mut o = old::new(side, seed);
            let mut w = new::new(side, seed);
            for _ in 0..steps {
                o.step();
                w.step();
                let (x, y) = (o.state(), w.state());
                for (p, q) in x.iter().zip(&y) {
                    if p.to_bits() != q.to_bits() {
                        same = false;
                    }
                    worst = worst.max((p - q).abs());
                }
            }
            a += o.t_gen;
            b += o.t_step;
            c += w.t_gen;
            d += w.t_step;
            n += o.contacts;
            nd = o.b.ndof();
        }
        let k = 1e6 / (15 * steps) as f64;
        println!("{} tris, {nd} dof, {:.1} contacts: old gen {:.0} us + step {:.0} us | new gen {:.0} + step {:.0} | identical {same}, max diff {worst:.1e}",2*side*side,n as f64/(15*steps) as f64,a*k,b*k,c*k,d*k);
    }
}
