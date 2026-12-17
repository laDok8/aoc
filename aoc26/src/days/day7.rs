use std::collections::HashMap;
use z3::{Solver, ast::Real};

#[derive(Clone)]
struct Coord {
    x: Real,
    y: Real,
}

impl Coord {
    fn new_const(prefix: &str) -> Self {
        Self {
            x: Real::new_const(format!("{prefix}_x")),
            y: Real::new_const(format!("{prefix}_y")),
        }
    }

    fn get(tuple_str: &str) -> (i64, i64) {
        tuple_str
            .split_once(',')
            .map(|(a, b)| (a.trim().parse().unwrap(), b.trim().parse().unwrap()))
            .unwrap()
    }
}

fn get_solution(solver: &Solver, cord_map: &HashMap<&str, Coord>, var: &str) -> (u64, u64) {
    for solution in solver.solutions(
        [&cord_map.get(var).unwrap().x, &cord_map.get(var).unwrap().y],
        false,
    ) {
        let solution: Vec<u64> = solution
            .iter()
            .map(Real::as_rational)
            .map(Option::unwrap)
            .map(|x| x.0 as u64)
            .collect();
        return (solution[0], solution[1]);
    }
    panic!("no solution")
}

fn parse_input(input: &str) -> (HashMap<&str, Coord>, Solver) {
    let solver = Solver::new();
    let mut cord_map = HashMap::new();

    for line in input.lines() {
        let (var, constraint_str) = line.split_once(" is ").unwrap();
        let var_const = Coord::new_const(var);
        cord_map.entry(var).or_insert_with(|| Coord::new_const(var));

        if let Some((_, tuple_str)) = constraint_str.split_once("at ") {
            let (x, y) = Coord::get(tuple_str);
            solver.assert(var_const.x.eq(Real::from_rational(x, 1)));
            solver.assert(var_const.y.eq(Real::from_rational(y, 1)));
        } else if let Some((tuple_str, other_constraint)) = constraint_str.split_once(" from ") {
            let (x, y) = Coord::get(tuple_str);
            let other_cord = cord_map
                .entry(other_constraint)
                .or_insert(Coord::new_const(other_constraint));

            solver.assert((&other_cord.x + Real::from_rational(x, 1)).eq(&var_const.x));
            solver.assert((&other_cord.y + Real::from_rational(y, 1)).eq(&var_const.y));
        } else if let Some((_, p2)) = constraint_str.split_once("between ") {
            let (c1, c2) = p2.split_once(" and ").unwrap();
            let cord1 = cord_map
                .entry(c1)
                .or_insert_with(|| Coord::new_const(c1))
                .clone();
            let cord2 = cord_map
                .entry(c2)
                .or_insert_with(|| Coord::new_const(c2))
                .clone();

            solver.assert(((&cord1.x + &cord2.x).div(Real::from_rational(2, 1))).eq(&var_const.x));
            solver.assert(((&cord1.y + &cord2.y).div(Real::from_rational(2, 1))).eq(&var_const.y));
        } else {
            panic!("unexpected instruction: {constraint_str}")
        }
    }
    (cord_map, solver)
}

pub fn day7() {
    let input = include_str!("../inputs/day7.txt").trim();
    let (cord_map, solver) = parse_input(input);
    println!("Part 1: {:?}", get_solution(&solver, &cord_map, "SHOVEL"));
    println!("Part 2: {:?}", get_solution(&solver, &cord_map, "X"));
}
