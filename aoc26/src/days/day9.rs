use std::collections::{HashSet};
use std::fmt;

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
    grid.reconstruct();
    //println!("Final:\n{grid}");
    println!("Part 1: {}", grid.cost());
    grid.reconstruct_scc();
    //println!("Final:\n{grid}");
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

    const fn opposite(self) -> Direction {
        match self {
            Direction::North => Direction::South,
            Direction::East => Direction::West,
            Direction::South => Direction::North,
            Direction::West => Direction::East,
        }
    }
}

struct Grid {
    cells: Vec<Vec<char>>,
    rows: usize,
    cols: usize,
    traces: usize,
}

impl Grid {
    fn parse(input: &str) -> Self {
        let cells: Vec<Vec<char>> = input.lines().map(|line| line.chars().collect()).collect();
        let rows = cells.len();
        let cols = cells.len();
        let traces = rows*cols - input.lines().map(|line| line.chars().filter(|c| *c == '#').count()).sum::<usize>();
        Self { cells, rows, cols, traces }
    }

    fn reconstruct(&mut self) {
        loop {
            let mut changed = false;

            for y in 0..self.rows {
                for x in 0..self.cols {
                    if self.cells[y][x] != '.' {
                        continue;
                    }

                    if let [only] = self.valid((x,y)).as_slice() {
                        self.cells[y][x] = *only;
                        changed = true;
                    }
                }
            }

            if !changed {
                break;
            }
        }
    }


    fn valid(&self, (x,y): (usize,usize)) -> Vec<char> {
        let valid: Vec<char> = TILE_SPECS.iter()
            .filter(|(_,dirs,_)| self.fits(x,y,*dirs))
            .map(|(tile,_,_)| *tile)
            .collect();
        valid
    }

    fn fits(&self, x: usize, y: usize, candidate: Dirs) -> bool {
        for (dir, dx, dy) in Direction::ALL {
            let needs_conn = dir.connects(candidate);
            let nx = x as isize + dx;
            let ny = y as isize + dy;

            if nx < 0 || ny < 0 || nx >= self.cols as isize || ny >= self.rows as isize {
                if needs_conn {
                    return false;
                }
                continue;
            }

            match self.cells[ny as usize][nx as usize] {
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

    fn cost(&self) -> usize {
        let mut acc = 0;
        for (y, row) in self.cells.iter().enumerate() {
            for (x, &cell) in row.iter().enumerate() {
                acc += tile_cost(cell) * (1 + y + 1000 * x);
            }
        }
        acc
    }

    fn reconstruct_scc(&mut self) {
        //get 1st blank
        let dot_cord = self.get_next_cell((0,0));
        if dot_cord == None && self.is_scc() {
            return;
        }
        let dot_cord = dot_cord.unwrap();
        for opt in self.valid(dot_cord) {
            self.try_assign(dot_cord,opt);
        }
    }

    fn is_scc(&self) -> bool {
        if self.get_next_cell((0, 0)).is_some() {
            return false;
        }

        let mut visited: HashSet<(usize,usize)> = HashSet::with_capacity(self.cols*self.rows);
        let mut cur_cord: (usize,usize) = (0,1); // (0,0) is #
        let mut from: Option<Direction> = None;

        loop {
            if visited.contains(&cur_cord) {
                break;
            }
            let c = self.cells[cur_cord.1][cur_cord.0];
            let dirs = dirs_of(c).unwrap_or_else(|| panic!("dirs_of None at {cur_cord:?} for {c:?}"));

            let (dir, dx, dy) = Direction::ALL
                .into_iter()
                .find(|(dir, _, _)| dir.connects(dirs) && Some(*dir) != from)
                .unwrap();

            let (Ok(col), Ok(row)) = (usize::try_from(cur_cord.0 as isize + dx), usize::try_from(cur_cord.1 as isize + dy)) else {
                return false;
            };
            if col >= self.cols || row >= self.rows {
                return false;
            }
            visited.insert(cur_cord);
            from = Some(dir.opposite());
            cur_cord = (col, row);
        }

        visited.len() == self.traces
    }

    // recursively try all
    // currently can't use deterministic self.reconstruct as clone would be needed
    fn try_assign(&mut self, (cur_x,cur_y): (usize, usize), cur_c : char) -> bool {
        self.cells[cur_y][cur_x] = cur_c;

        let new_cell = self.get_next_cell((cur_x,cur_y));

        if None == new_cell && self.is_scc() {
            return true; // done successfully
        } else if None == new_cell && !self.is_scc() {
            // fail
            self.cells[cur_y][cur_x] = '.';
            return false;
        }

        let unwrap_c = new_cell.unwrap();
        for opt in self.valid(unwrap_c) {
            if self.try_assign(unwrap_c,opt) {
                return true
            }
        }

        //fail
        self.cells[cur_y][cur_x] = '.';
        false
    }

    fn get_next_cell(&self, (x,y): (usize, usize)) -> Option<(usize, usize)> {
        // try to get neigh 1st
        let neighs: Vec<(isize,isize)> = Direction::ALL.iter()
            .map(|(_, dx, dy)|(*dx,*dy))
            .collect();
        for (dx,dy) in neighs {
            let (new_x,new_y) = (x as isize + dx,y as isize + dy);
            if new_x < 0 || new_y < 0 || new_x >= self.cols as isize || new_y >= self.rows as isize {
                continue
            }
            let (new_x,new_y) = (new_x as usize,new_y as usize);

            if self.cells[new_y][new_x] == '.' {
                return Some((new_x,new_y));
            }
        }

        //try rest
        for (y, row) in self.cells.iter().enumerate() {
            for (x, &cell) in row.iter().enumerate() {
                if cell == '.' {
                    return Some((x,y));
                }
            }
        }
        None
    }
}
impl fmt::Display for Grid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.cells.is_empty() {
            return Ok(());
        }

        let row_w = self.rows.saturating_sub(1).to_string().len();

        write!(f, "{:row_w$}  ", "")?;
        for c in 0..self.cols {
            write!(f, "{}", c % 10)?;
        }
        writeln!(f)?;

        write!(f, "{:row_w$} ╭", "")?;
        for _ in 0..self.cols {
            write!(f, "─")?;
        }
        writeln!(f, "╮")?;

        for (r, row) in self.cells.iter().enumerate() {
            write!(f, "{r:>row_w$} │")?;
            for &ch in row {
                write!(f, "{}", glyph(ch))?;
            }
            for _ in row.len()..self.cols {
                write!(f, " ")?;
            }
            writeln!(f, "│")?;
        }

        write!(f, "{:row_w$} ╰", "")?;
        for _ in 0..self.cols {
            write!(f, "─")?;
        }
        write!(f, "╯")
    }
}
const fn glyph(ch: char) -> char {
    match ch {
        '|' => '│',
        '-' => '─',
        'L' => '╰',
        'J' => '╯',
        '7' => '╮',
        'F' => '╭',
        '.' => '·',
        '#' => '▪',
        other => other,
    }
}

fn dirs_of(ch: char) -> Option<Dirs> {
    TILE_SPECS
        .iter()
        .find(|(c, _, _)| *c == ch)
        .map(|(_, d, _)| *d)
}

fn tile_cost(ch: char) -> usize {
    TILE_SPECS
        .iter()
        .find(|(c, _, _)| *c == ch)
        .map_or(0, |(_, _, cost)| *cost)
}