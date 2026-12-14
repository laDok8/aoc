use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Default)]
struct Node {
    id: usize,
    connect: HashSet<usize>,
    cords: (usize, usize),
}

#[derive(Debug, Default)]
struct Grid {
    grid: HashMap<usize, Node>,
}

impl Grid {
    fn get_or_insert(&mut self, id: usize) -> &mut Node {
        self.grid.entry(id).or_insert_with(|| Node {
            id,
            ..Default::default()
        })
    }

    fn get(&self, id: &usize) -> &Node {
        self.grid.get(id).unwrap()
    }
}

fn part1(grid: &Grid) {
    let grid_size = grid.grid.len().isqrt();

    let center = grid
        .grid
        .values()
        .filter(|x| x.cords == (grid_size / 2 + 1, grid_size / 2 + 1))
        .next()
        .expect("Center cord should exist");
    println!("Part 1: {}", center.id);
}

pub fn inward_ring_coords(grid_size: usize) -> Vec<(usize, usize)> {
    let mut coords = Vec::with_capacity(grid_size * grid_size);

    for layer in 0..(grid_size / 2) {
        let min = layer;
        let max = grid_size - 1 - layer;

        // Top: left -> right
        coords.extend((min..=max).map(|x| (x, min)));
        // Right: top + 1 -> bottom
        coords.extend(((min + 1)..=max).map(|y| (max, y)));
        // Bottom: right - 1 -> left
        coords.extend((min..max).rev().map(|x| (x, max)));
        // Left: bottom - 1 -> top + 1
        coords.extend(((min + 1)..max).rev().map(|y| (min, y)));
    }

    // Center cell for odd grid sizes
    if grid_size % 2 == 1 {
        let mid = grid_size / 2;
        coords.push((mid, mid));
    }
    coords
}

fn get_matching(
    grid: &Grid,
    candidates: &Vec<usize>,
    (target_x, target_y): (usize, usize),
) -> usize {
    // assume I assigned -- are all constraints matching?
    for assigned in candidates {
        let neighs = grid.get(assigned).connect.clone();
        let mut violates = false;
        for neigh in neighs {
            let neigh_edge = grid.get(&neigh);
            let (x, y) = neigh_edge.cords;
            if (x, y) == (0, 0) || x.abs_diff(target_x) <= 1 && y.abs_diff(target_y) <= 1 {
                continue;
            }
            violates = true;
        }

        if !violates {
            return *assigned;
        }
    }

    panic!("shouldn't be here");
}

fn get_smallest_neigh(grid: &Grid, cur_edge: usize) -> Vec<usize> {
    let cur_edge_neighs = grid.get(&cur_edge).connect.clone();

    let mut dof_map: Vec<(usize, usize)> = vec![]; // edge - DOF
    for candidate in cur_edge_neighs {
        if grid.get(&candidate).cords != (0, 0) {
            continue; //already assigned
        }
        let candid_neighs_free = grid
            .get(&candidate)
            .connect
            .iter()
            .filter(|x| grid.get(*x).cords == (0, 0))
            .count();
        dof_map.push((candidate, candid_neighs_free));
    }

    dof_map.sort_by_key(|x| x.1);
    let min = dof_map[0].1;

    dof_map = dof_map.into_iter().filter(|x| x.1 == min).collect();
    dof_map.iter().map(|x| x.0).collect()
}

fn part2(grid: &Grid) {
    let p: Vec<(i64, i64)> = [1, 2, 3]
        .iter()
        .map(|k| {
            let (x, y) = grid.get(k).cords;
            (x as i64, y as i64)
        })
        .collect();
    let pp = [(47, 30), (29, 59), (56, 35)];

    let (x0, y0) = p[0];
    let (x1, y1) = p[1];
    let (x2, y2) = p[2];

    let det = (x0 - x2) * (y1 - y2) - (x1 - x2) * (y0 - y2);

    let a_num = (pp[0].0 - pp[2].0) * (y1 - y2) - (pp[1].0 - pp[2].0) * (y0 - y2);
    let b_num = (x0 - x2) * (pp[1].0 - pp[2].0) - (x1 - x2) * (pp[0].0 - pp[2].0);
    let tx_num = pp[0].0 * det - a_num * x0 - b_num * y0;

    let c_num = (pp[0].1 - pp[2].1) * (y1 - y2) - (pp[1].1 - pp[2].1) * (y0 - y2);
    let d_num = (x0 - x2) * (pp[1].1 - pp[2].1) - (x1 - x2) * (pp[0].1 - pp[2].1);
    let ty_num = pp[0].1 * det - c_num * x0 - d_num * y0;

    let src2026 = grid.get(&2026).cords;
    let (sx, sy) = (src2026.0 as i64, src2026.1 as i64);

    let cord2026 = (
        (a_num * sx + b_num * sy + tx_num) / det,
        (c_num * sx + d_num * sy + ty_num) / det,
    );

    println!("Part 2: {},{}", cord2026.0, cord2026.1);
}

pub fn day6() {
    let input = include_str!("../inputs/day6.txt").trim();

    let mut grid = Grid::default();

    for line in input.lines() {
        let (id, r) = line.split_once('-').expect("line should have -");
        let connect: Vec<usize> = r
            .split(',')
            .into_iter()
            .map(|x| x.parse::<usize>().unwrap())
            .collect();
        let id = id.parse().unwrap();

        let src = grid.get_or_insert(id);
        src.connect.extend(connect);
    }

    // reconstruct missing
    loop {
        let mut changed = false;

        let modifications: Vec<(usize, usize)> = grid
            .grid
            .values()
            .flat_map(|node| {
                node.connect
                    .iter()
                    .map(move |&target_id| (node.id, target_id))
            })
            .collect();

        for (id, target_id) in modifications {
            if grid.get_or_insert(target_id).connect.insert(id) {
                changed = true;
            }
        }

        if !changed {
            break;
        }
    }

    //get the smallest degree of freedom and assign it corner
    let mut cur_smallest = grid
        .grid
        .values()
        .filter(|x| x.connect.len() == 2)
        .next()
        .expect("there should be edge")
        .id;
    grid.get_or_insert(cur_smallest).cords = (1, 1);

    let grid_size = grid.grid.len().isqrt();

    for (x, y) in inward_ring_coords(grid_size) {
        let target_cords = (x + 1, y + 1);
        if target_cords == (1, 1) {
            continue; // already done
        }
        let new_lowest = get_smallest_neigh(&grid, cur_smallest);

        let chosen = match new_lowest.as_slice() {
            [single] => *single,
            _ => get_matching(&grid, &new_lowest, target_cords),
        };

        grid.get_or_insert(chosen).cords = target_cords;
        cur_smallest = chosen;
    }

    part1(&grid);
    part2(&grid);
}
