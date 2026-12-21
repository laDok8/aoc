use std::collections::{HashMap, HashSet};

const TILE_SPECS: &[(char, Dirs, usize)] = &[
    ('|', Dirs { n: true,  e: false, s: true,  w: false }, 2),
    ('-', Dirs { n: false, e: true,  s: false, w: true  }, 3),
    ('L', Dirs { n: true,  e: true,  s: false, w: false }, 11),
    ('J', Dirs { n: true,  e: false, s: false, w: true  }, 13),
    ('7', Dirs { n: false, e: false, s: true,  w: true  }, 7),
    ('F', Dirs { n: false, e: true,  s: true,  w: false }, 5),
];

pub fn day9() {
    let input = include_str!("../inputs/day9.txt").trim();
    let mut grid = Grid::parse(input);
    grid.init_sets();
    grid.reconstruct(false);
    println!("Part 1: {}", grid.cost());
    grid.reconstruct(true);
    println!("Part 2: {}",grid.cost());
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Dirs {
    n: bool,
    e: bool,
    s: bool,
    w: bool,
}

impl Dirs {
    const fn opposite(self, dir: Direction) -> bool {
        match dir {
            Direction::North => self.s,
            Direction::East => self.w,
            Direction::South => self.n,
            Direction::West => self.e,
        }
    }

    fn from_char(c: char) -> Self {
        TILE_SPECS.iter()
            .find(|(tile,_,_)| *tile == c)
            .map(move |(_,dir,_)| *dir)
            .expect("Invalid char {c}")
    }

}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Direction {
    North,
    East,
    South,
    West,
}

impl Direction {
    const ALL: [(Self, isize, isize); 4] = [
        (Self::North,  0, -1),
        (Self::East,   1,  0),
        (Self::South,  0,  1),
        (Self::West,  -1,  0),
    ];

    const fn connects(self, dirs: Dirs) -> bool {
        match self {
            Self::North => dirs.n,
            Self::East => dirs.e,
            Self::South => dirs.s,
            Self::West => dirs.w,
        }
    }
}

struct Grid {
    cells: Vec<Vec<char>>,
    rows: usize,
    cols: usize,
    sets: HashMap<usize,HashSet<(usize,usize)>>,
}

impl Grid {
    fn parse(input: &str) -> Self {
        let cells: Vec<Vec<char>> = input.lines().map(|line| line.chars().collect()).collect();
        let rows = cells.len();
        let cols = cells.len();
        Self { cells, rows, cols, sets: HashMap::new() }
    }

    fn reconstruct(&mut self, part2: bool) {
        loop {
            let mut changed = false;

            for y in 0..self.rows {
                for x in 0..self.cols {
                    if self.cells[y][x] != '.' {
                        continue;
                    }

                    let valid_chars = self.valid((x, y));
                    if valid_chars.len() == 1 {
                        let only = valid_chars[0];
                        self.assign_cell(x,y,only);
                        changed = true;
                    } else if valid_chars.len() == 2 && part2 {
                        if let Some(only) = self.lookahead_assign(x, y, valid_chars) {
                            self.assign_cell(x,y,only);
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn valid(&self, (x, y): (usize, usize)) -> Vec<char> {
        let valid: Vec<char> = TILE_SPECS.iter()
            .filter(|(_, dirs, _)| self.fits(x, y, *dirs))
            .map(|(tile, _, _)| *tile)
            .collect();
        valid
    }

    fn is_valid_cord(&self, x: usize,y: usize,dx: isize,dy: isize) -> Option<(usize,usize)> {
        let nx = x as isize + dx;
        let ny = y as isize + dy;

        if nx < 0 || ny < 0 || nx >= self.cols as isize || ny >= self.rows as isize {
            return None;
        }
        Some((nx as usize,ny as usize))
    }

    fn fits(&self, x: usize, y: usize, candidate: Dirs) -> bool {
        for (dir, dx, dy) in Direction::ALL {
            let needs_conn = dir.connects(candidate);
            let Some((nx, ny)) = self.is_valid_cord(x, y, dx, dy) else {
                if needs_conn {
                    return false;
                } else {
                    continue;
                }
            };

            match self.cells[ny][nx] {
                '.' => {}
                '#' => {
                    if needs_conn {
                        return false;
                    }
                }
                other => {
                    if let Some(neighbor_dirs) = dirs_of(other)
                        && needs_conn != neighbor_dirs.opposite(dir)
                    {
                        return false;
                    }
                }
            }
        }

        true
    }

    fn get_connected(&self, x: usize, y: usize, valid_d: Dirs) -> Vec<(usize, usize)> {
        // assuming run only on valid()
        let mut cons: Vec<(usize, usize)> = vec![];
        for (dir, dx, dy) in Direction::ALL {
            let needs_conn = dir.connects(valid_d);
            if !needs_conn {
                continue
            }
            let Some((nx, ny)) = self.is_valid_cord(x, y, dx, dy) else {
                continue;
            };

            match self.cells[ny][nx] {
                '.' => {}
                '#' => {}
                _ => {
                    cons.push((nx, ny));
                }
            }
        }
        cons
    }

    fn cost(&self) -> usize {
        let mut acc = 0;
        for (y, row) in self.cells.iter().enumerate() {
            for (x, &cell) in row.iter().enumerate() {
                let tile_cost =     TILE_SPECS
                    .iter()
                    .find(|(c, _, _)| *c == cell)
                    .map_or(0, |(_, _, cost)| *cost);
                acc += tile_cost * (1 + y + 1000 * x);
            }
        }
        acc
    }

    fn init_sets(&mut self) {
        for y in 0..self.rows {
            for x in 0..self.cols {
                self.traverse((x, y));
            }
        }
    }

    fn traverse(&mut self, (x, y): (usize, usize)) {
        if matches!(self.cells[y][x], '#' | '.') {
            return;
        }
        // is already assigned?
        for (_, set) in self.sets.iter() {
            if set.contains(&(x, y)) {
                return;
            }
        }

        let cur_set = self.sets.len() + 1;

        let mut visited: HashSet<(usize, usize)> = HashSet::with_capacity(self.cols * self.rows);
        let mut queue: Vec<(usize, usize)> = Vec::new();
        queue.push((x, y));
        while !queue.is_empty() {
            let (cx, cy) = queue.pop().unwrap();
            if matches!(self.cells[cy][cx], '#' | '.') {
                continue
            }

            if !visited.insert((cx, cy)) {
                continue
            }

            let c = self.cells[cy][cx];
            let dirs = dirs_of(c).unwrap_or_else(|| panic!("dirs_of None at {:?} for {c:?}", (cy, cx)));

            let opts: Vec<(isize, isize)> = Direction::ALL
                .into_iter()
                .filter(|(dir, _, _)| dir.connects(dirs))
                .map(|(_, dx, dy)| (dx, dy))
                .collect();

            for (dx, dy) in opts {
                let Some((nx, ny)) = self.is_valid_cord(cx, cy, dx, dy) else {
                    continue;
                };
                queue.push((nx,ny));
            }
        }

        self.sets.insert(cur_set, visited);
    }

    fn share_set(&self, cords_to_join: Vec<(usize, usize)>) -> bool {
        if cords_to_join.len() < 2 {
            return false;
        }
        assert_eq!(cords_to_join.len(), 2, "expected exactly 2 coordinates");

        let set1 = self
            .sets
            .values()
            .find(|v| v.contains(&cords_to_join[0]))
            .expect("Cord1 should be in a set");
        let set2 = self
            .sets
            .values()
            .find(|v| v.contains(&cords_to_join[1]))
            .expect("Cord2 should be in a set");

        std::ptr::eq(set1, set2)
    }

    fn join_sets(&mut self, cords_to_join: Vec<(usize, usize)>, junction: (usize, usize)) {
        match cords_to_join.len() {
            0 => {
                let new_set_idx = self.sets.keys().max().copied().unwrap_or(0) + 1;
                let mut new_set = HashSet::new();
                new_set.insert(junction);
                self.sets.insert(new_set_idx, new_set);
            }
            1 => {
                let k_set = self.sets
                    .values_mut()
                    .find(|v| v.contains(&cords_to_join[0]))
                    .expect("Cord should be in set to join");
                k_set.insert(junction);
            }
            2 => {
                let key1 = self.sets
                    .iter()
                    .find_map(|(k, v)| v.contains(&cords_to_join[0]).then_some(*k))
                    .expect("Cord1 should be in set to join");

                let key2 = self.sets
                    .iter()
                    .find_map(|(k, v)| v.contains(&cords_to_join[1]).then_some(*k))
                    .expect("Cord2 should be in set to join");

                if key1 == key2 {
                    return;
                }

                let other = self.sets.remove(&key2).expect("Cord2 set should exist");
                let target = self.sets.get_mut(&key1).expect("Cord1 set should exist");
                target.insert(junction);
                target.extend(other);
            }
            _ => {
                panic!("Too many cords to join");

            }
        }
    }

    fn lookahead_assign(&mut self, x: usize, y: usize, valid_chars: Vec<char>) -> Option<char> {
        let vc1 = valid_chars[0];
        let vc2 = valid_chars[1];
        let mut res: Option<char> = None;

        let mut potential_neighs: Vec<(usize, usize)> = vec![];
        for (_, dx, dy) in Direction::ALL {
            let Some((nx, ny)) = self.is_valid_cord(x, y, dx, dy) else {
                continue
            };

            if self.cells[ny][nx] == '.' {
                potential_neighs.push((nx, ny));
            }
        }

        for (vc, fallback) in [(vc1, vc2), (vc2, vc1)] {
            self.assign_cell(x,y,vc);
            for &(nx, ny) in &potential_neighs {
                let neigh_valid = self.valid((nx, ny));
                if neigh_valid.len() == 1 {
                    let only = neigh_valid[0];
                    self.cells[ny][nx] = only;
                    let valid_dir = Dirs::from_char(only);
                    let connections = self.get_connected(nx, ny, valid_dir);
                    if self.share_set(connections) {
                        res = Some(fallback);
                        self.cells[ny][nx] = '.';
                        break;
                    }
                    self.cells[ny][nx] = '.';
                }
            }

            self.cells[y][x] = '.';
            self.rm_from_set(&(x, y));

            if res.is_some() {
                return res;
            }
        }

        res
    }

    fn rm_from_set(&mut self, item: &(usize, usize)) -> bool {
        self.sets
            .values_mut()
            .find(|set| set.contains(item))
            .is_some_and(|set| set.remove(item))
    }

    fn assign_cell(&mut self, x: usize, y: usize, c: char) {
        self.cells[y][x] = c;
        let valid_dir = Dirs::from_char(c);
        let connections = self.get_connected(x, y, valid_dir);
        self.join_sets(connections, (x, y));
    }
}

fn dirs_of(ch: char) -> Option<Dirs> {
    TILE_SPECS
        .iter()
        .find(|(c, _, _)| *c == ch)
        .map(|(_, d, _)| *d)
}
