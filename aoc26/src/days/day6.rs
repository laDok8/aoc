use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Eq, Default)]
struct Node {
    id: usize,
    connect: HashSet<usize>,
    cords: (usize, usize),
}

impl PartialEq for Node {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

#[derive(Debug, Clone, Default)]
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

fn part1(input: &str) {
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

    // now I have dense adjacency list let's assign coordinates

    //get the smallest degree of freedom and assign it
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
        let target_cords = (x+1,y+1);
        if target_cords == (1, 1) {
            continue; // already done
        }
        let new_lowest = get_smallest_neigh(&grid, cur_smallest);
        if new_lowest.len() == 1 {
            grid.get_or_insert(new_lowest[0]).cords = target_cords;
            cur_smallest = new_lowest[0];
        } else {
            // 2+ options must check constraints
            let constraint_matched = get_matching(&grid, &new_lowest, target_cords);

            grid.get_or_insert(constraint_matched).cords = target_cords;
            cur_smallest = constraint_matched;
        }
    }

    let center = grid
        .grid
        .values()
        .filter(|x| x.cords == (grid_size / 2 + 1, grid_size / 2 + 1))
        .next()
        .expect("Center cord should exist");
    println!("Part 1: {}", center.id);

    println!(
    "Anchors: \n1- {:?} \n2- {:?} \n3- {:?}",
    grid.get(&1).cords,
        grid.get(&2).cords,
        grid.get(&3).cords
    );

    // part 2 anchors: 1- (47,30); 2 - (29,59); 3 - (56,35)
    // matrix solved analytically on paper TODO: write here as it doesnt always work due to randomly assigning strating cords
    let src2026 = grid.get(&2026).cords;
    let cord2026 = (61 - src2026.0 , 67 - src2026.1);

    println!("Part 2: {:?}", cord2026);
}

fn inward_ring_coords(grid_size: usize) -> Vec<(usize, usize)> {
    // TODO: get rid of this and go seq
    let mut coords = Vec::with_capacity(grid_size * grid_size);
    if grid_size == 0 {
        return coords;
    }

    let layers = (grid_size + 1) / 2;
    for layer in 0..layers {
        let left = layer;
        let right = grid_size - 1 - layer;
        let top = layer;
        let bottom = grid_size - 1 - layer;

        // Top edge: left -> right
        for x in left..=right {
            coords.push((x, top));
        }

        // Right edge: top + 1 -> bottom
        if top < bottom {
            for y in (top + 1)..=bottom {
                coords.push((right, y));
            }
        }

        // Bottom edge: right - 1 -> left
        if top < bottom && left < right {
            for x in (left..right).rev() {
                coords.push((x, bottom));
            }
        }

        // Left edge: bottom - 1 -> top + 1
        if left < right && top + 1 < bottom {
            for y in ((top + 1)..bottom).rev() {
                coords.push((left, y));
            }
        }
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
            if (x, y) == (0, 0) {
                continue;
            }
            if (x, y) == (target_x - 1, target_y)
                || (x, y) == (target_x + 1, target_y)
                || (x, y) == (target_x, target_y - 1)
                || (x, y) == (target_x, target_y + 1)
            {
                continue;
            }
            violates = true;
        }

        if !violates {
            return *assigned;
        }
    }

    panic!("shouldnt be here");
}

fn get_smallest_neigh(grid: &Grid, cur_edge: usize) -> Vec<usize> {
    let cur_edge_neighs = grid.get(&cur_edge).connect.clone();

    let mut dof_map: Vec<(usize, usize)> = vec![]; // edge - DOF
    for candidate in cur_edge_neighs {
        if grid.get(&candidate).cords != (0, 0) {
            continue; //already assigned
        }
        let candid_neighs = grid.get(&candidate).connect.clone();
        let candid_neighs_free = candid_neighs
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

fn part2(_input: &str) {
    //todo!("Part 2 not implemented yet");
}

pub fn day6() {
    let input = include_str!("../inputs/day6.txt").trim();
    part1(input);
    part2(input);
}
