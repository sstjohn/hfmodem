// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! Min-sum successive cancellation list decoder. Keep ancestry at each
//! split so a fork copies just this node's partial sums.

struct Paths {
    words: Vec<u8>,
    parent: Vec<usize>,
    cost: Vec<f64>,
}

pub fn decode(llr: &[f32], frozen: &[u8], limit: usize) -> Vec<u8> {
    let paths = visit(llr, frozen, vec![0.], limit);
    let mut order: Vec<_> = (0..paths.cost.len()).collect();
    order.sort_by(|&i, &j| paths.cost[i].total_cmp(&paths.cost[j]));
    let n = llr.len();
    let mut out = Vec::with_capacity(paths.words.len());
    for i in order {
        out.extend_from_slice(&paths.words[i * n..(i + 1) * n]);
    }
    out
}

fn visit(x: &[f32], frozen: &[u8], mut cost: Vec<f64>, limit: usize) -> Paths {
    let n = frozen.len();
    if !frozen.contains(&0) {
        for (c, row) in cost.iter_mut().zip(x.chunks_exact(n)) {
            *c += row.iter().map(|&v| (-v).max(0.) as f64).sum::<f64>();
        }
        return Paths {
            words: vec![0; x.len()],
            parent: (0..cost.len()).collect(),
            cost,
        };
    }
    if limit == 1 && frozen.iter().all(|&v| v == 0) {
        return Paths {
            words: x.iter().map(|&v| (v < 0.) as u8).collect(),
            parent: vec![0],
            cost,
        };
    }
    if n == 1 {
        let mut branches = [(0., 0, 0); 64];
        let m = cost.len();
        for i in 0..m {
            branches[i] = (cost[i] + (-x[i]).max(0.) as f64, i, 0);
            branches[m + i] = (cost[i] + x[i].max(0.) as f64, i, 1);
        }
        let keep = (2 * m).min(limit);
        branches[..2 * m].sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut parent = Vec::with_capacity(keep);
        let mut words = Vec::with_capacity(keep);
        cost.clear();
        for &(c, i, bit) in &branches[..keep] {
            cost.push(c);
            parent.push(i);
            words.push(bit);
        }
        return Paths {
            words,
            parent,
            cost,
        };
    }
    let h = n / 2;
    let mut child = Vec::with_capacity(x.len() / 2);
    for row in x.chunks_exact(n) {
        let (a, b) = row.split_at(h);
        child.extend(
            a.iter()
                .zip(b)
                .map(|(&l, &r)| l.abs().min(r.abs()).copysign(l * r)),
        );
    }
    let left = visit(&child, &frozen[..h], cost, limit);
    child.clear();
    for (&i, u) in left.parent.iter().zip(left.words.chunks_exact(h)) {
        let (a, b) = x[i * n..(i + 1) * n].split_at(h);
        child.extend((0..h).map(|j| b[j] + if u[j] == 0 { a[j] } else { -a[j] }));
    }
    let mut right = visit(&child, &frozen[h..], left.cost, limit);
    let mut words = Vec::with_capacity(n * right.cost.len());
    for (i, v) in right.parent.iter_mut().zip(right.words.chunks_exact(h)) {
        let u = &left.words[*i * h..(*i + 1) * h];
        words.extend(u.iter().zip(v).map(|(a, b)| a ^ b));
        words.extend_from_slice(v);
        *i = left.parent[*i];
    }
    Paths { words, ..right }
}
