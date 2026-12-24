//! Labelled-graph isomorphism, used to map a coordinate file's atoms onto a
//! reference topology (FlexiSol XYZ onto the SMILES molecule, FreeSolv SDF
//! against its SMILES).
//!
//! Colour refinement (1-dimensional Weisfeiler-Lehman, run jointly on both
//! graphs so colours are comparable) partitions the atoms; a backtracking
//! search over the refined classes, in breadth-first order, then finds one
//! isomorphism. Any isomorphism is acceptable: automorphic images are
//! chemically equivalent atoms.

use std::collections::HashMap;

/// A simple undirected graph with one integer label per vertex.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LabeledGraph {
    labels: Vec<u32>,
    adjacency: Vec<Vec<usize>>,
}

impl LabeledGraph {
    /// Builds a graph from vertex labels and edges; repeated edges and
    /// self-loops are dropped, and edges naming missing vertices are ignored.
    pub(crate) fn new(labels: Vec<u32>, edges: impl IntoIterator<Item = (usize, usize)>) -> Self {
        let n = labels.len();
        let mut adjacency = vec![Vec::new(); n];
        for (a, b) in edges {
            if a == b || a >= n || b >= n {
                continue;
            }
            adjacency[a].push(b);
            adjacency[b].push(a);
        }
        for neighbours in &mut adjacency {
            neighbours.sort_unstable();
            neighbours.dedup();
        }
        Self { labels, adjacency }
    }

    /// Number of vertices.
    pub(crate) fn len(&self) -> usize {
        self.labels.len()
    }

    /// Number of edges.
    pub(crate) fn edge_count(&self) -> usize {
        self.adjacency.iter().map(Vec::len).sum::<usize>() / 2
    }

    fn adjacent(&self, a: usize, b: usize) -> bool {
        self.adjacency[a].binary_search(&b).is_ok()
    }
}

/// Why no isomorphism was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MatchFailure {
    /// Different vertex counts.
    AtomCount,
    /// Different label multisets.
    Labels,
    /// Different edge counts.
    BondCount,
    /// Same counts, but the graphs are not isomorphic.
    Connectivity,
    /// The search exceeded its step budget.
    Budget,
}

impl MatchFailure {
    /// A short reason for reports.
    pub(crate) fn reason(self) -> &'static str {
        match self {
            MatchFailure::AtomCount => "atom count differs",
            MatchFailure::Labels => "elements differ",
            MatchFailure::BondCount => "bond count differs",
            MatchFailure::Connectivity => "connectivity differs",
            MatchFailure::Budget => "match search budget exceeded",
        }
    }
}

/// Number of candidate assignments the search may try.
const BUDGET: usize = 2_000_000;

/// Finds an isomorphism from `pattern` onto `target` that preserves labels
/// and adjacency. Returns `mapping` with `mapping[p] = t`.
pub(crate) fn isomorphism(
    pattern: &LabeledGraph,
    target: &LabeledGraph,
) -> Result<Vec<usize>, MatchFailure> {
    let n = pattern.len();
    if target.len() != n {
        return Err(MatchFailure::AtomCount);
    }
    let mut a = pattern.labels.clone();
    let mut b = target.labels.clone();
    a.sort_unstable();
    b.sort_unstable();
    if a != b {
        return Err(MatchFailure::Labels);
    }
    if pattern.edge_count() != target.edge_count() {
        return Err(MatchFailure::BondCount);
    }
    let (pattern_colors, target_colors) = refine(pattern, target);
    let mut a = pattern_colors.clone();
    let mut b = target_colors.clone();
    a.sort_unstable();
    b.sort_unstable();
    if a != b {
        return Err(MatchFailure::Connectivity);
    }
    let mut class_size: HashMap<u32, usize> = HashMap::new();
    for &c in &pattern_colors {
        *class_size.entry(c).or_default() += 1;
    }
    let order = search_order(pattern, &pattern_colors, &class_size);
    let mut by_color: HashMap<u32, Vec<usize>> = HashMap::new();
    for (t, &c) in target_colors.iter().enumerate() {
        by_color.entry(c).or_default().push(t);
    }
    let mut search = Search {
        pattern,
        target,
        pattern_colors: &pattern_colors,
        target_colors: &target_colors,
        by_color: &by_color,
        order: &order,
        mapping: vec![usize::MAX; n],
        used: vec![false; n],
        steps: 0,
    };
    match search.extend(0) {
        Some(true) => Ok(search.mapping),
        Some(false) => Err(MatchFailure::Connectivity),
        None => Err(MatchFailure::Budget),
    }
}

/// Joint colour refinement of two graphs; returns stable colours.
fn refine(a: &LabeledGraph, b: &LabeledGraph) -> (Vec<u32>, Vec<u32>) {
    let initial = |g: &LabeledGraph, v: usize| (g.labels[v], g.adjacency[v].len() as u32);
    let mut palette: HashMap<(u32, u32), u32> = HashMap::new();
    let mut intern = |key: (u32, u32)| {
        let next = palette.len() as u32;
        *palette.entry(key).or_insert(next)
    };
    let mut ca: Vec<u32> = (0..a.len()).map(|v| intern(initial(a, v))).collect();
    let mut cb: Vec<u32> = (0..b.len()).map(|v| intern(initial(b, v))).collect();
    let mut classes = count_distinct(&ca, &cb);
    for _ in 0..a.len().max(1) {
        let mut palette: HashMap<(u32, Vec<u32>), u32> = HashMap::new();
        let mut step = |g: &LabeledGraph, colors: &[u32]| -> Vec<u32> {
            (0..g.len())
                .map(|v| {
                    let mut neighbours: Vec<u32> =
                        g.adjacency[v].iter().map(|&w| colors[w]).collect();
                    neighbours.sort_unstable();
                    let next = palette.len() as u32;
                    *palette.entry((colors[v], neighbours)).or_insert(next)
                })
                .collect()
        };
        let na = step(a, &ca);
        let nb = step(b, &cb);
        let refined = count_distinct(&na, &nb);
        ca = na;
        cb = nb;
        if refined == classes {
            break;
        }
        classes = refined;
    }
    (ca, cb)
}

fn count_distinct(a: &[u32], b: &[u32]) -> usize {
    let mut all: Vec<u32> = a.iter().chain(b).copied().collect();
    all.sort_unstable();
    all.dedup();
    all.len()
}

/// Breadth-first order over the pattern, each component started at its
/// vertex of the rarest colour.
fn search_order(g: &LabeledGraph, colors: &[u32], class_size: &HashMap<u32, usize>) -> Vec<usize> {
    let n = g.len();
    let mut seen = vec![false; n];
    let mut order = Vec::with_capacity(n);
    while order.len() < n {
        let start = (0..n)
            .filter(|&v| !seen[v])
            .min_by_key(|&v| (class_size[&colors[v]], v))
            .expect("an unvisited vertex remains");
        seen[start] = true;
        let mut queue = std::collections::VecDeque::from([start]);
        while let Some(v) = queue.pop_front() {
            order.push(v);
            let mut next: Vec<usize> = g.adjacency[v]
                .iter()
                .copied()
                .filter(|&w| !seen[w])
                .collect();
            next.sort_by_key(|&w| (class_size[&colors[w]], w));
            for w in next {
                seen[w] = true;
                queue.push_back(w);
            }
        }
    }
    order
}

struct Search<'a> {
    pattern: &'a LabeledGraph,
    target: &'a LabeledGraph,
    pattern_colors: &'a [u32],
    target_colors: &'a [u32],
    by_color: &'a HashMap<u32, Vec<usize>>,
    order: &'a [usize],
    mapping: Vec<usize>,
    used: Vec<bool>,
    steps: usize,
}

impl Search<'_> {
    /// `Some(true)` when the mapping is complete, `Some(false)` when this
    /// branch has no completion, `None` when the budget ran out.
    fn extend(&mut self, depth: usize) -> Option<bool> {
        if depth == self.order.len() {
            return Some(true);
        }
        let p = self.order[depth];
        let color = self.pattern_colors[p];
        let mapped_neighbour = self.pattern.adjacency[p]
            .iter()
            .copied()
            .find(|&q| self.mapping[q] != usize::MAX);
        let candidates: Vec<usize> = match mapped_neighbour {
            Some(q) => self.target.adjacency[self.mapping[q]]
                .iter()
                .copied()
                .filter(|&t| !self.used[t] && self.target_colors[t] == color)
                .collect(),
            None => self.by_color[&color]
                .iter()
                .copied()
                .filter(|&t| !self.used[t])
                .collect(),
        };
        for t in candidates {
            self.steps += 1;
            if self.steps > BUDGET {
                return None;
            }
            if !self.consistent(p, t) {
                continue;
            }
            self.mapping[p] = t;
            self.used[t] = true;
            match self.extend(depth + 1) {
                Some(true) => return Some(true),
                Some(false) => {}
                None => return None,
            }
            self.mapping[p] = usize::MAX;
            self.used[t] = false;
        }
        Some(false)
    }

    /// Mapped neighbours of `p` map onto neighbours of `t`, and `t` has no
    /// other mapped neighbours.
    fn consistent(&self, p: usize, t: usize) -> bool {
        let mut mapped = 0;
        for &q in &self.pattern.adjacency[p] {
            let image = self.mapping[q];
            if image != usize::MAX {
                if !self.target.adjacent(t, image) {
                    return false;
                }
                mapped += 1;
            }
        }
        let target_mapped = self.target.adjacency[t]
            .iter()
            .filter(|&&u| self.used[u])
            .count();
        mapped == target_mapped
    }
}
