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
    println!("Final:\n{grid}");
    println!("Part 1: {}", grid.cost());
    //Finish construction s.t. it makes single connected circuit
    //grid.reconstruct_SCC()
    println!("Final:\n{grid}");
    println!("Part 2: TODO {}",grid.cost());
}

#[derive(Clone, Copy, PartialEq, Eq)]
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

#[derive(Clone, Copy)]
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
}

impl Grid {
    fn parse(input: &str) -> Self {
        let cells: Vec<Vec<char>> = input.lines().map(|line| line.chars().collect()).collect();
        let rows = cells.len();
        let cols = cells.iter().map(Vec::len).max().unwrap_or(0);
        Self { cells, rows, cols }
    }

    fn reconstruct(&mut self) {
        loop {
            let mut changed = false;

            for y in 0..self.rows {
                for x in 0..self.cols {
                    if self.cells[y][x] != '.' {
                        continue;
                    }

                    if let Some(tile) = self.unique_tile_at(x, y) {
                        self.cells[y][x] = tile;
                        changed = true;
                    }
                }
            }

            if !changed {
                break;
            }
        }
    }

    fn unique_tile_at(&self, x: usize, y: usize) -> Option<char> {
        let mut candidate = None;

        for &(tile, dirs, _) in TILE_SPECS {
            if self.fits(x, y, dirs) {
                if candidate.is_some() {
                    return None;
                }
                candidate = Some(tile);
            }
        }
        candidate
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