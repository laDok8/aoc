use std::collections::HashSet;

#[derive(Debug,PartialEq, Clone, Copy, Eq, Hash)]
struct Point(usize, usize); // x,y --starting top left.

#[derive(Debug)]
struct Grid {
    points: HashSet<Point>,
    size_xy: usize,
}

impl Grid {
    fn add(&mut self, p: Point) {
        self.points.insert(p);
    }
    fn contains(&self, p: Point) -> bool {
        return self.points.contains(&p);
    }

    // ret 0 or 1 if contains square
    fn hasSquare(&self,origin: &Point, step: usize) -> usize {
        let &Point(x,y) = origin;
        if self.contains(Point(x+step, y))
            && self.contains(Point(x, y+step))
            && self.contains(Point(x+step, y+step)) {
                return 1;
            }  
        return 0;
    }

    // ret 0 or X if contains squares (any rotation)
    fn hasSquare2(&self,origin: &Point, step: usize) -> usize {
        let &Point(x1,y1) = origin;
        let mut acc = 0;

        // test all x/y splits
        for k in 0 .. step {
            let (x_len,y_len) = (step-k,k);
            let p2 = Point(x1+x_len,y1+y_len);
            let Point(x2,y2) = p2;
            if !self.contains(p2) {
                continue; // just optimization
            }
            //println!("p2 found {:?}",p2);
            if let None = x1.checked_sub(y_len) {
                continue;
            }
            let p3 = Point(x1-y_len,y1+x_len);
            let Point(x3,y3) = p3;
            let p4 = Point(x3+x_len,y3+y_len);
            //println!("p34 found {:?} {:?}",p3,p4);
            if self.contains(p3) && self.contains(p4) {
                acc += 1;
            }
        }
        return acc;
    }
}

fn part1(input: &str) {
    let mut forest = Grid { points: HashSet::new(), size_xy: input.lines().count() };
    for (y, line) in input.lines().enumerate() {
        for (x, c) in line.chars().enumerate() {
            if c == '#' {
                forest.add(Point(x, y));
            }
        }
    }

    // check each grid size, looking into future only
    let mut count =0;
    for step in 1 .. forest.size_xy {
        for p in forest.points.iter() {
            count += forest.hasSquare(p,step);
        }
    }
    println!("Part 1: {count}");

}

fn part2(input: &str) {
        let mut forest = Grid { points: HashSet::new(), size_xy: input.lines().count() };
    for (y, line) in input.lines().enumerate() {
        for (x, c) in line.chars().enumerate() {
            if c == '#' {
                forest.add(Point(x, y));
            }
        }
    }

    // check each grid size, looking into future only
    let mut count =0;
    for step in 1 .. forest.size_xy {
        for p in forest.points.iter() {
            count += forest.hasSquare2(p,step);
            //break;
        }
    }
    println!("Part 2: {count}");
}

pub fn day3() {
    let input = include_str!("../inputs/day3.txt").trim();
    part1(input);
    part2(input);
}
