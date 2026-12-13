use std::collections::HashSet;
use std::hash::{Hash, Hasher};

#[derive(Debug, Clone)]
struct Edge {
    id: usize,
    connect: Vec<usize>,
}

impl PartialEq for Edge {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}
impl Eq for Edge {}

impl Hash for Edge {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

impl Edge {
    // return whatever change has occured or not
    fn add(&mut self, id: usize) -> bool {
        if self.connect.iter().find(|x| **x == id).is_some() {
            return false;
        }

        self.connect.push(id);
        return true;
    }

    // return whatever change has occured or not
    fn rm(&mut self, id: usize) {
        self.connect.retain(|&x| x != id);
    }
}

#[derive(Debug, Clone)]
struct Grid {
    _grid: HashSet<Edge>,
}

impl Grid {
    fn add(&mut self, edge: Edge) {
        self._grid.insert(edge);
    }

    fn add2(&mut self, src: usize, target: usize) -> bool {
        let src_edge = Edge {
            id: src,
            connect: vec![],
        };
        let mut src_elem = self
            ._grid
            .get(&src_edge)
            .expect("elem must exist 2")
            .clone();
        let chng = src_elem.add(target);

        if chng {
            self._grid.replace(src_elem);
        }
        chng
    }

    fn get_or_insert(&mut self, id: usize) -> &Edge {
        let edge = Edge {
            id,
            connect: vec![],
        };

        if self._grid.get(&edge) == None {
            self._grid.insert(edge.clone()); // must check first otherwise overwrite w/ empty
        }
        self._grid.get(&edge).expect("elem must exist")
    }

    fn len(&self) -> usize {
        return self._grid.len();
    }

    fn rm(&mut self, id: usize) {
        let edge = Edge {
            id,
            connect: vec![],
        };
       self._grid.remove(&edge);
    }

fn rm_ref(&mut self, id: usize, remove_id: usize) {
        let src_edge = Edge {
            id,
            connect: vec![],
        };
        if let Some(existing) = self._grid.get(&src_edge) {
            let mut src_elem = existing.clone();
            src_elem.rm(remove_id);
            self._grid.replace(src_elem);
        }
    }
}

fn part1(input: &str) {
    let mut grid = Grid {
        _grid: HashSet::new(),
    };

    let mut max = 0;
    for line in input.lines() {
        let (id, r) = line.split_once('-').expect("line should have -");
        let connect: Vec<usize> = r
            .split(',')
            .into_iter()
            .map(|x| x.parse::<usize>().unwrap())
            .collect();
        let id = id.parse().unwrap();
        if id > max {
            max = id;
        }

        let e = Edge { id, connect };
        grid.add(e);
    }

    // reconstruct missing
    loop {
        let mut changed = false;

        let connections: Vec<(usize, usize)> = grid
            ._grid
            .iter()
            .flat_map(|edge| {
                edge.connect
                    .iter()
                    .map(move |neighbor| (*neighbor, edge.id))
            })
            .collect();

        for (neighbor, edge_id) in connections {
            grid.get_or_insert(neighbor);
            let chng = grid.add2(neighbor, edge_id);
            //let chng = neigh.add(edge_id);
            if chng {
                changed = true;
            }
        }

        if !changed {
            break;
        }
    }

    // destroy edged w/ < 4 connections till champion remains
    while grid.len() > 1 {
        // phase 1 - mark
        let flaged: Vec<Edge> = grid
            ._grid
            .iter()
            .filter(|x| x.connect.len() < 4)
            .cloned()
            .collect();

        // phase 2 - destroy
        for edge in flaged {
            let conections = edge.connect.clone();
            for con in conections {
                grid.rm_ref(con, edge.id);
            }

            // destroy also grid
            grid.rm(edge.id);
        }
    }

    println!("Part 1: {:?}", grid);
}

fn part2(_input: &str) {
    todo!("Part 2 not implemented yet");
}

pub fn day6() {
    let input = include_str!("../inputs/day6.txt").trim();
    part1(input);
    part2(input);
}
