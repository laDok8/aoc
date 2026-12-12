use std::collections::HashSet;

fn div(display: usize) -> usize {
    return display / 3;
}

fn digit(display: usize) -> usize {
    return display * 10 + 2;
}

fn digit3(display: usize) -> usize {
    return display * 10 + 3;
}

fn mult(display: usize) -> usize {
    return display * 5;
}

fn mult9(display: usize) -> usize {
    return display * 9;
}

fn repl(display: usize) -> usize {
    let str = display.to_string();
    let chng_str = str.replace("1", "9");
    return chng_str.parse().unwrap();
}

fn repl2(display: usize) -> usize {
    let str = display.to_string();
    let chng_str = str.replace("0", "9");
    return chng_str.parse().unwrap();
}

fn oct(display: usize) -> usize {
    let str = format!("{display:o}");
    return str.parse::<usize>().unwrap();
}

fn bksp(display: usize) -> usize {
    return display / 10;
}

// returns set of all possible solutions
fn press(depth: usize, display: usize, resolved: &mut HashSet<usize>, p2: bool) -> HashSet<usize> {
    let mut possibilities = HashSet::new();
    if depth == 3 && !p2 {
        return possibilities;
    }

    for fun in [div, digit, mult, repl, oct, bksp, digit3, mult9, repl2] {
        let new_display = fun(display);
        if new_display > 9999 || (resolved.contains(&new_display) && p2) {
            continue;
        }
        possibilities.insert(new_display);
        resolved.insert(new_display);
        let dfs_res = press(depth + 1, new_display, resolved, p2);
        possibilities.extend(dfs_res);
    }
    return possibilities;
}

fn part1(_input: &str) {
    let mut memo: HashSet<usize> = HashSet::new();
    let res: usize = press(0, 0, &mut memo, false).iter().sum();
    println!("Part 1: {res}");
}

fn part2(_input: &str) {
    let mut memo: HashSet<usize> = HashSet::new();
    let res: usize = press(0, 0, &mut memo, true).iter().sum();
    println!("Part 2: {res}");
}

pub fn day5() {
    let input = include_str!("../inputs/day5.txt").trim();
    part1(input);
    part2(input);
}
