//! Small dense linear algebra for the joint-space system (n ≲ 80).

/// Row-major n×n matrix.
#[derive(Clone, Debug)]
pub struct Mat {
    pub n: usize,
    pub a: Vec<f64>,
}

impl Mat {
    pub fn zeros(n: usize) -> Mat {
        Mat { n, a: vec![0.0; n * n] }
    }
    #[inline]
    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.a[i * self.n + j]
    }
    #[inline]
    pub fn add(&mut self, i: usize, j: usize, v: f64) {
        self.a[i * self.n + j] += v;
    }
}

/// Cholesky factor L (lower) of a symmetric positive-definite matrix, in place of a copy.
#[derive(Clone, Debug)]
pub struct Chol {
    n: usize,
    l: Vec<f64>,
}

impl Chol {
    pub fn new(m: &Mat) -> Chol {
        // Column by column, each taken off everything to its right as soon as it's known: the same
        // sums in the same order as the textbook row version, but in loops the compiler can
        // vectorise. Only the lower triangle of `m` is read.
        let n = m.n;
        let mut l = vec![0.0; n * n];
        for i in 0..n {
            l[i * n..=i * n + i].copy_from_slice(&m.a[i * n..=i * n + i]);
        }
        let mut col = vec![0.0; n];
        for k in 0..n {
            let d = l[k * n + k].max(1e-12).sqrt();
            l[k * n + k] = d;
            for i in k + 1..n {
                col[i] = l[i * n + k] / d;
                l[i * n + k] = col[i];
            }
            for i in k + 1..n {
                let c = col[i];
                for (x, y) in l[i * n + k + 1..=i * n + i].iter_mut().zip(&col[k + 1..=i]) {
                    *x -= c * y;
                }
            }
        }
        Chol { n, l }
    }

    /// Solves A X = B for `m` right-hand sides at once, in place: `b[i * m + r]` is row i of the
    /// r-th. The same arithmetic as `solve` on each.
    pub fn solve_many(&self, b: &mut [f64], m: usize) {
        let n = self.n;
        if m == 0 {
            return;
        }
        for i in 0..n {
            let (done, rest) = b.split_at_mut(i * m);
            let row = &mut rest[..m];
            for (k, y) in done.chunks_exact(m).enumerate() {
                let c = self.l[i * n + k];
                for (x, y) in row.iter_mut().zip(y) {
                    *x -= c * y;
                }
            }
            let d = self.l[i * n + i];
            row.iter_mut().for_each(|x| *x /= d);
        }
        for i in (0..n).rev() {
            let (head, done) = b.split_at_mut((i + 1) * m);
            let row = &mut head[i * m..];
            for (k, y) in done.chunks_exact(m).enumerate() {
                let c = self.l[(i + 1 + k) * n + i];
                for (x, y) in row.iter_mut().zip(y) {
                    *x -= c * y;
                }
            }
            let d = self.l[i * n + i];
            row.iter_mut().for_each(|x| *x /= d);
        }
    }

    /// Solves A x = b.
    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut y = b.to_vec();
        for i in 0..n {
            let mut s = y[i];
            for k in 0..i {
                s -= self.l[i * n + k] * y[k];
            }
            y[i] = s / self.l[i * n + i];
        }
        for i in (0..n).rev() {
            let mut s = y[i];
            for k in i + 1..n {
                s -= self.l[k * n + i] * y[k];
            }
            y[i] = s / self.l[i * n + i];
        }
        y
    }
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
